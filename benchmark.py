# This Source Code Form is subject to the terms of the MIT
# License. If a copy of the same was not distributed with this
# file, You can obtain one at
# https://github.com/resci-org/sciscinet_v2_specter3/blob/main/LICENSE

"""Prepare a SciSciNet sample, benchmark Transformers or time a local SGLang server."""

import argparse
import gc
import hashlib
import json
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path

# set CPU concurrency and offline defaults before importing the model libraries
os.environ.setdefault("RAYON_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from specter3 import (
    COLUMNS,
    HTTP_TIMEOUT_SECONDS,
    LOG_FORMAT,
    MODELS,
    SOURCE,
    compute_specter_embeddings,
    estimated_mfu_pct,
    load_tokenizer,
    model_flops,
    paper_text,
    tokenize_papers,
)
from validate import DIMENSIONS, MAX_LENGTH, MIN_COSINE, check_vectors, validate_write

# enable logging
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# sampling and benchmark configuration
SEED = 20261218
SAMPLE_SIZE = 100_000
SAMPLE_WORKERS = 4
SWEEP_SIZE = 2048
SORT_WINDOW = 4096
TOKENIZER_BATCH_SIZE = 4096
REFERENCE_PAPERS = 48
WARMUP_TOKENS = 32768
BACKENDS = {"sdpa": "sdpa", "fa3": "flash_attention_3", "packed": "flash_attention_3"}

# HTTP replay and device telemetry
HTTP_TOKENIZER_BATCH_SIZE = 2048
HTTP_WARMUP_PAPERS = 512
GPU_SAMPLE_SECONDS = 0.025


def read_sample(source_path, job):
    """Read the sampled positions in one source group and keep eligible papers."""
    group, offset, indices = job
    with pq.ParquetFile(source_path, memory_map=True) as source:
        rows = source.read_row_group(group, columns=COLUMNS, use_threads=False).take(
            pa.array([i - offset for i in indices])
        )
    records = []
    for i, row in zip(indices, rows.to_pylist(), strict=True):
        text = paper_text(row["title"], row["abstract_inverted_index"])
        if text and row["paperid"]:
            records.append((i, row["paperid"], text))
    return records


def prepare_sample(source_path, output, size):
    """
    Draw a reproducible sample without replacement from eligible source rows.

    Parameters
    ----------
    source_path, output : Path
        Source Parquet file and destination for the formatted papers.
    size : int
        Required number of eligible papers.

    Returns
    -------
    None
        Writes the sample and a JSON summary with its seed and checksum.
    """
    start = time.monotonic()
    metadata = pq.read_metadata(source_path)

    # draw 10% extra candidates to allow for missing titles or abstracts
    candidates = min(metadata.num_rows, size + size // 10)
    draws = random.Random(SEED).sample(range(metadata.num_rows), candidates)
    if metadata.num_rows < size:
        raise ValueError("Sample larger than source")

    # group the reads by source position but retain the original random order
    cursor = iter(sorted(draws))
    i = next(cursor)
    jobs = []
    offset = 0
    for group in range(metadata.num_row_groups):
        end = offset + metadata.row_group(group).num_rows
        indices = []
        while i < end:
            indices.append(i)
            i = next(cursor, metadata.num_rows)
        if indices:
            jobs.append((group, offset, indices))
        offset = end

    valid = {}
    with ThreadPoolExecutor(max_workers=SAMPLE_WORKERS) as pool:
        for n, records in enumerate(pool.map(partial(read_sample, source_path), jobs), 1):
            valid.update({i: (pid, text) for i, pid, text in records})
            if n % 25 == 0:
                logger.info("Read %d/%d groups in %.1fs", n, len(jobs), time.monotonic() - start)

    # restore random priority before selecting the requested number of papers
    selected = [i for i in draws if i in valid][:size]
    if len(selected) != size:
        raise RuntimeError("Insufficient eligible rows in candidate pool")
    ids, texts = zip(*(valid[i] for i in selected))
    table = pa.table({"paperid": ids, "text": texts, "row_index": pa.array(selected, pa.int64())})
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    with tmp.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stats = {
        "seed": SEED,
        "source_rows": metadata.num_rows,
        "source_groups": metadata.num_row_groups,
        "candidates": len(draws),
        "eligible": len(valid),
        "rows": table.num_rows,
        "unique_ids": len(set(ids)),
        "sha256": digest,
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    tmp.replace(output)
    logger.info("Saved sample to %s | %s", output, stats)


def batches(tokens, budget, packed, window=SORT_WINDOW):
    """
    Group papers of similar length while respecting the prefill budget.

    Parameters
    ----------
    tokens : list
        Token sequences in original sample order.
    budget : int
        Maximum tokens processed in one forward pass.
    packed : bool
        Charge the sum of sequence lengths for packed inputs. Dense inputs
        pay for every row padded to the longest sequence in the batch.
    window : int
        Number of papers to sort together.

    Yields
    ------
    list of int
        Original positions for restoring output order after inference.
    """
    for start in range(0, len(tokens), window):
        order = range(start, min(start + window, len(tokens)))
        batch, cost = [], 0
        for i in sorted(order, key=lambda i: len(tokens[i])):
            length = len(tokens[i])
            if length > budget:
                raise ValueError("token budget must fit one paper")
            new_cost = cost + length if packed else (len(batch) + 1) * length
            if batch and new_cost > budget:
                yield batch
                batch, new_cost = [], length
            batch.append(i)
            cost = new_cost
        if batch:
            yield batch


def forward(model, rows, packed):
    """Pool at the true terminal token. Its ID can also be the padding ID."""
    lengths = np.array([len(row) for row in rows], dtype=np.int32)
    width = int(lengths.max())
    if packed:
        # reset positions and pass attention boundaries so papers cannot attend to one another
        offsets = np.concatenate(([0], lengths)).cumsum(dtype=np.int32)
        pos = np.arange(offsets[-1], dtype=np.int64) - np.repeat(offsets[:-1], lengths)
        cu = torch.from_numpy(offsets).cuda()
        ids = torch.from_numpy(np.concatenate(rows)).cuda()[None]
        hidden = model(
            input_ids=ids,
            use_cache=False,
            position_ids=torch.from_numpy(pos).cuda()[None],
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=width,
            max_length_k=width,
        ).last_hidden_state
        pooled = hidden[0, cu[1:] - 1]
    else:
        # Qwen3 is causal. Right padding follows every pooled token.
        data = np.full((len(rows), width), model.config.pad_token_id, dtype=np.int32)
        for i, row in enumerate(rows):
            data[i, : len(row)] = row
        ids = torch.from_numpy(data).cuda()
        hidden = model(input_ids=ids, use_cache=False).last_hidden_state
        pooled = hidden[
            torch.arange(len(rows), device="cuda"), torch.from_numpy(lengths).cuda() - 1
        ]
    return F.normalize(pooled.float(), dim=-1).half().cpu().numpy(), ids.numel()


def run(model, tokens, backend, budget, progress=False):
    """Measure transfers, batch construction, inference, pooling and reordering."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = np.empty((len(tokens), model.config.hidden_size), dtype=np.float16)
    processed = padded = steps = 0
    packed = backend == "packed"
    for indices in batches(tokens, budget, packed):
        output, size = forward(model, [tokens[i] for i in indices], packed)
        result[indices] = output
        padded += size
        processed += len(indices)
        steps += 1
        if progress and processed // 10000 != (processed - len(indices)) // 10000:
            logger.info(
                "%d / %d papers in %.2fs", processed, len(tokens), time.perf_counter() - start
            )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    useful = sum(map(len, tokens))
    stats = {
        "backend": backend,
        "budget": budget,
        "seconds": seconds,
        "papers": processed,
        "batches": steps,
        "papers_s": processed / seconds,
        "tokens": useful,
        "tokens_s": useful / seconds,
        "padding_fraction": 1 - useful / padded,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    return result, stats


def agreement(reference, actual):
    """Return minimum and mean cosine similarity across corresponding vectors."""
    scores = F.cosine_similarity(
        torch.from_numpy(reference).float(), torch.from_numpy(actual).float()
    )
    return {"min_cosine": float(scores.min()), "mean_cosine": float(scores.mean())}


def save_json(path, result):
    """Replace a report only after the new JSON has been written successfully."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def benchmark(args, name):
    """
    Select the fastest backend that meets the cosine checks and encode the sample.

    Parameters
    ----------
    args : argparse.Namespace
        Sample path, checkpoint root, output directory and sweep settings.
    name : str
        SPECTER3 model size.

    Returns
    -------
    None
        Writes the reference vectors and records timings and agreement in JSON.
    """
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModel, AutoTokenizer

    checkpoint = args.models / f"specter3-{name}"
    summary = args.out / f"{name}.json"
    output = args.out / f"{name}.parquet"
    logger.info("Starting %s", name)
    started = time.perf_counter()
    papers = pq.ParquetFile(args.sample).read(columns=["row_index", "paperid", "text"])
    ids = papers.select(["row_index", "paperid"])
    texts = papers["text"].to_pylist()
    read_s = time.perf_counter() - started
    if len(texts) < args.sweep or len(set(ids["row_index"].to_pylist())) != len(texts):
        raise ValueError("insufficient rows or repeated source row indices")

    # tokenize once so all candidate backends receive identical inputs
    tok = AutoTokenizer.from_pretrained(checkpoint)
    started = time.perf_counter()
    tokens = []
    for start in range(0, len(texts), TOKENIZER_BATCH_SIZE):
        inputs = tok(
            texts[start : start + TOKENIZER_BATCH_SIZE],
            max_length=MAX_LENGTH,
            truncation=True,
            padding=False,
            return_attention_mask=False,
        )
        tokens.extend(np.asarray(row, dtype=np.int32) for row in inputs["input_ids"])
    tokenize_s = time.perf_counter() - started
    logger.info(
        "Tokenized %d papers, %d tokens in %.2fs", len(tokens), sum(map(len, tokens)), tokenize_s
    )

    # compare short, typical and long examples against the published model stack
    ranks = np.linspace(0, len(tokens) - 1, REFERENCE_PAPERS, dtype=int)
    idx = np.argsort(list(map(len, tokens)))[ranks]
    reference = SentenceTransformer(
        str(checkpoint),
        device="cuda",
        model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    )
    reference.max_seq_length = MAX_LENGTH
    gold = (
        reference.encode(
            [texts[i] for i in idx], batch_size=4, convert_to_tensor=True, show_progress_bar=False
        )
        .float()
        .cpu()
        .numpy()
    )
    # release the reference model before loading the backbone on the same GPU
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    model = (
        AutoModel.from_pretrained(checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa")
        .eval()
        .cuda()
    )
    revision = checkpoint / ".cache/huggingface/download/model.safetensors.metadata"
    report = {
        "model": name,
        "revision": revision.read_text().splitlines()[0] if revision.exists() else None,
        "gpu": torch.cuda.get_device_name(),
        "dimension": model.config.hidden_size,
        "versions": {
            p: version(p)
            for p in ("torch", "transformers", "sentence-transformers", "flash-attn-3")
        },
        "max_length": MAX_LENGTH,
        "sample_sha256": hashlib.sha256(args.sample.read_bytes()).hexdigest(),
        "distinct_paperids": len(set(ids["paperid"].to_pylist())),
        "read_s": read_s,
        "tokenize_s": tokenize_s,
        "reference_papers": len(idx),
        "sweep": [],
    }

    # screen each backend on the length-stratified reference before timing it
    baseline = None
    for backend, implementation in BACKENDS.items():
        model.set_attn_implementation(implementation)
        check, _ = run(model, [tokens[i] for i in idx], backend, WARMUP_TOKENS)
        parity = agreement(gold, check)
        logger.info("%s vs reference %s", backend, parity)
        if not parity["min_cosine"] >= MIN_COSINE:
            logger.error("Excluding %s, reference check failed", backend)
            continue
        # warm up a full batch before the comparison
        warm = next(batches(tokens, WARMUP_TOKENS, backend == "packed"))
        forward(model, [tokens[i] for i in warm], backend == "packed")
        for budget in args.budgets:
            vec, stats = run(model, tokens[: args.sweep], backend, budget)
            if baseline is None:
                baseline = vec
            stats["vs_sdpa"] = agreement(baseline, vec)
            stats["vs_reference"] = parity
            stats["eligible"] = stats["vs_sdpa"]["min_cosine"] >= MIN_COSINE
            logger.info("Sweep %s", stats)
            report["sweep"].append(stats)
            save_json(summary, report)

    # run the fastest eligible configuration over the entire sample
    eligible = (trial for trial in report["sweep"] if trial["eligible"])
    best = max(eligible, key=lambda trial: trial["papers_s"])
    logger.info("Selected %s at %d tokens", best["backend"], best["budget"])
    model.set_attn_implementation(BACKENDS[best["backend"]])
    vectors, stats = run(model, tokens, best["backend"], best["budget"], progress=True)
    stats["vs_reference"] = agreement(gold, vectors[idx])
    if not stats["vs_reference"]["min_cosine"] >= MIN_COSINE:
        raise ValueError("full benchmark failed reference check")
    stats.update(validate_write(output, ids, vectors))
    stats["staged_papers_s"] = len(tokens) / (
        read_s + tokenize_s + stats["seconds"] + stats["write_s"]
    )
    report["phase1"] = stats
    save_json(summary, report)
    logger.info("Finished %s %s", name, stats)


def sample_device_memory(pynvml, device, stop, memory):
    """Collect device memory samples for one timed HTTP pass."""
    while not stop.is_set():
        memory.append(pynvml.nvmlDeviceGetMemoryInfo(device).used)
        stop.wait(GPU_SAMPLE_SECONDS)


def benchmark_http(args, name):
    """
    Time SGLang from prepared token IDs through validated FP16 vectors.

    Parameters
    ----------
    args : argparse.Namespace
        Sample and reference paths, server port, replay size and repeat count.
    name : str
        SPECTER3 model size served on the selected port.

    Returns
    -------
    None
        Writes per-pass throughput, estimated MFU, sampled peak VRAM and cosine agreement.
    """
    import pynvml

    # verify that both the sample bytes and the paper order match the reference
    report = json.loads((args.out / f"{name}.json").read_text())
    with args.sample.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["sample_sha256"]:
            raise ValueError("Sample differs from the reference benchmark")
    sample = pq.read_table(args.sample).slice(0, args.size)
    gold = pq.read_table(args.out / f"{name}.parquet").slice(0, args.size)
    if len(sample) != args.size or any(
        not gold[k].equals(sample[k]) for k in ("row_index", "paperid")
    ):
        raise ValueError("Sample size or reference IDs differ")
    dimension = DIMENSIONS[name]
    reference = gold["embedding"].combine_chunks().values.to_numpy().reshape(len(gold), dimension)
    check_vectors(reference, dimension)
    reference = reference.astype(np.float32)
    reference /= np.linalg.norm(reference, axis=1, keepdims=True)
    checkpoint = (args.models / f"specter3-{name}").resolve()

    # use the production tokenizer before starting the serving timer
    tokenizer = load_tokenizer(checkpoint)
    ids = []
    for batch in sample.to_batches(max_chunksize=HTTP_TOKENIZER_BATCH_SIZE):
        tokens, _ = tokenize_papers(tokenizer, batch.column("text").to_pylist())
        ids.extend(tokens)
    useful = sum(map(len, ids))
    flops = model_flops(name, map(len, ids))
    runs = []
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
        with httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}", timeout=HTTP_TIMEOUT_SECONDS, trust_env=False
        ) as client:
            compute_specter_embeddings(client, checkpoint, ids[:HTTP_WARMUP_PAPERS], dimension)
            for _ in range(args.repeats):
                stop = threading.Event()
                memory = []

                # sample device memory over the same request interval as the timer
                thread = threading.Thread(
                    target=sample_device_memory, args=(pynvml, device, stop, memory)
                )
                thread.start()
                start = time.perf_counter()
                try:
                    vectors = compute_specter_embeddings(client, checkpoint, ids, dimension)
                finally:
                    seconds = time.perf_counter() - start
                    stop.set()
                    thread.join()
                vectors = vectors.astype(np.float32)
                scores = (vectors * reference).sum(axis=1) / np.linalg.norm(vectors, axis=1)
                stats = {
                    "papers": len(ids),
                    "tokens": useful,
                    "seconds": seconds,
                    "papers_s": len(ids) / seconds,
                    "tokens_s": useful / seconds,
                    "mfu_pct": estimated_mfu_pct(flops, seconds),
                    "peak_gib": max(memory) / 2**30,
                    "min_cosine": float(scores.min()),
                    "below_threshold": int((scores < MIN_COSINE).sum()),
                }
                logger.info("SGLang %s %s", name, stats)
                runs.append(stats)
                save_json(args.out / f"{name}_http.json", runs)
    finally:
        pynvml.nvmlShutdown()


def main():
    """Select sampling, Transformers reference generation or an HTTP replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["sample", "reference", "http"], nargs="?", default="reference"
    )
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--model", nargs="+", choices=DIMENSIONS)
    parser.add_argument("--sweep", type=int, default=SWEEP_SIZE)
    parser.add_argument("--budgets", nargs="+", type=int, default=[32768, 65536])
    parser.add_argument("--size", type=int, default=SAMPLE_SIZE, help="Rows to sample or replay")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "30000")))
    args = parser.parse_args()
    args.sample = args.sample or args.out / "phase1.parquet"
    if min(args.size, args.repeats, args.sweep) < 1:
        parser.error("Sample size, repeats and sweep size must be positive")
    if args.action == "http" and len(args.model or []) != 1:
        parser.error("Specify one --model for the running server")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "sample":
        prepare_sample(args.source, args.sample, args.size)
    elif args.action == "http":
        benchmark_http(args, args.model[0])
    else:
        for name in args.model or DIMENSIONS:
            benchmark(args, name)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
