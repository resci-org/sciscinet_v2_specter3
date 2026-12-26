# This Source Code Form is subject to the terms of the MIT
# License. If a copy of the same was not distributed with this
# file, You can obtain one at
# https://github.com/resci-org/sciscinet_v2_specter3/blob/main/LICENSE

"""Serve SPECTER3 or embed SciSciNet-v2 into resumable Parquet shards."""

import argparse
import base64
import fcntl
import hashlib
import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import orjson
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from validate import (
    DIMENSIONS,
    MAX_LENGTH,
    check_vectors,
    digest,
    verify_run,
    verify_shard,
)

# enable logging when this file runs as a script
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"

# parquet input and model checkpoints
SOURCE = Path("../sciscinet_papertitleabstract.parquet")
MODELS = Path("/home/ubuntu/models")
OUTPUT = Path("outputs")
COLUMNS = ["paperid", "title", "abstract_inverted_index"]
PARQUET_BATCH_SIZE = 4096

# a paper can span thousands of tokens but counts as one item in an HTTP request
TERMINAL_TOKEN_ID = 151643
HTTP_BATCH_SIZE = 128
CONCURRENT_REQUESTS = 8
HTTP_TIMEOUT_SECONDS = 180

# inference metrics on a single H100 SXM
WANDB_PROJECT = "artemis"
H100_PEAK_TFLOPS = 989
# layers, hidden width, MLP width, query width, key/value width
MODEL_SHAPES = {
    "base": (28, 1024, 3072, 2048, 1024),
    "large": (36, 2560, 9728, 4096, 1024),
}


def model_flops(name, lengths):
    """
    Estimate the useful matrix operations for a batch of independent papers.

    Parameters
    ----------
    name : str
        SPECTER3 checkpoint size, either base or large.
    lengths : iterable of int
        Attended tokens per paper, including the terminal token after truncation.

    Returns
    -------
    int
        FLOPs across all decoder layers, counting a multiply and add separately.
    """
    layers, width, intermediate, q, kv = MODEL_SHAPES[name]

    # each token passes through three MLP projections and the Q, K, V and output maps
    linear = 6 * width * intermediate + 4 * width * (q + kv)

    # causal attention visits n(n+1)/2 pairs within each paper. Both QK and
    # attention times V cost two FLOPs per query component for each pair.
    # Exclude padding, elementwise operations, pooling and vocabulary logits.
    return sum(layers * n * (linear + 2 * (n + 1) * q) for n in lengths)


def estimated_mfu_pct(flops, seconds):
    """Compare useful FLOPs per serving second with the dense BF16 peak."""
    return 100 * flops / (seconds * (H100_PEAK_TFLOPS * 1e12))


def serve(model, models, port):
    """Use the same H100 configuration as a direct ./sglang.sh invocation."""
    launcher = Path(__file__).resolve().with_name("sglang.sh")
    env = dict(os.environ, MODELS_DIR=str(models.resolve()), PORT=str(port))
    os.execve(launcher, [str(launcher), model], env)


def reconstruct_abstract_from_inverted_index(inverted_index):
    """
    Reconstruct a SciSciNet abstract in reading order.

    Parameters
    ----------
    inverted_index : str or None
        JSON object mapping each word to its zero-based positions.

    Returns
    -------
    str
        Words joined with spaces, closing gaps as in the SPECTER2 release.
        An absent or unusable index yields an empty string.
    """
    if not inverted_index:
        return ""
    try:
        words = orjson.loads(inverted_index)
    except orjson.JSONDecodeError:
        return ""
    if not isinstance(words, dict) or not words:
        return ""

    # allocate by occurrence count. A single large position should never
    # dictate the size of the entire array. Sort only the sparse tail.
    try:
        text = [""] * sum(map(len, words.values()))
        overflow = {}
        for word, positions in words.items():
            if not isinstance(positions, list):
                return ""
            for pos in positions:
                if type(pos) is not int or pos < 0:
                    return ""
                if pos < len(text):
                    text[pos] = word
                else:
                    overflow[pos] = word
        text.extend(overflow[pos] for pos in sorted(overflow))
        return " ".join(filter(bool, text)).strip()
    except TypeError:
        return ""


def paper_text(title, inverted_index):
    """
    Format one paper for symmetric paper-to-paper similarity.

    Parameters
    ----------
    title : str or None
        Original title in the source language.
    inverted_index : str or None
        Abstract words and their positions encoded as JSON.

    Returns
    -------
    str or None
        Title and abstract separated by a blank line, or None if either is unusable.
    """
    if not title or not title.strip():
        return None
    abstract = reconstruct_abstract_from_inverted_index(inverted_index)
    if not abstract:
        return None
    return f"Title: {title.strip()}\n\nAbstract: {abstract}"


def load_tokenizer(checkpoint):
    """Load the checkpoint tokenizer and reserve space for its special tokens."""
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    return tokenizer


def tokenize_papers(tokenizer, texts):
    """
    Tokenize each title and abstract as an independent document.

    Parameters
    ----------
    tokenizer : Tokenizer
        Checkpoint tokenizer configured by load_tokenizer.
    texts : list of str
        Formatted documents in source order.

    Returns
    -------
    tuple
        Unpadded token IDs for each paper and the number of truncated papers.
    """
    # the pooled terminal token shares its ID with padding. Let the tokenizer
    # truncate the content before adding that token. Slicing IDs can drop it.
    encoded = tokenizer.encode_batch_fast(texts, add_special_tokens=True)
    ids = [item.ids for item in encoded]
    if any(not row or row[-1] != TERMINAL_TOKEN_ID or len(row) > MAX_LENGTH for row in ids):
        raise ValueError("Unexpected SPECTER3 terminal token or sequence length")
    return ids, sum(bool(item.overflowing) for item in encoded)


def embed_request(client, checkpoint, ids, dimension):
    """Send one request and return ordered FP16 vectors normalized in FP32."""
    payload = {"model": str(checkpoint), "input": ids, "encoding_format": "base64"}
    response = client.post(
        "/v1/embeddings",
        content=orjson.dumps(payload),
        headers={"Content-Type": "application/json"},
    )
    response.raise_for_status()
    result = orjson.loads(response.content)

    # reject a truncated or reordered response before pairing it with paper IDs
    if result["usage"]["prompt_tokens"] != sum(map(len, ids)):
        raise ValueError("SGLang prompt token count differs from client")
    if [item["index"] for item in result["data"]] != list(range(len(ids))):
        raise ValueError("Missing or reordered embeddings")

    # the server returns little-endian FP32 values with normalization disabled
    vectors = np.stack(
        [
            np.frombuffer(base64.b64decode(item["embedding"], validate=True), dtype="<f4")
            for item in result["data"]
        ]
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if vectors.shape[1] != dimension or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid vector or model dimension")
    return (vectors / norms).astype(np.float16)


def compute_specter_embeddings(
    client, checkpoint, ids, dimension, batch=HTTP_BATCH_SIZE, workers=CONCURRENT_REQUESTS
):
    """
    Embed a batch of papers through concurrent SGLang requests.

    Parameters
    ----------
    client : httpx.Client
        Shared connection pool for the local embedding server.
    checkpoint : Path
        Model path advertised by SGLang.
    ids : list of lists of int
        One unpadded token sequence per paper.
    dimension : int
        Expected embedding width.
    batch : int
        Maximum papers per HTTP request.
    workers : int
        Maximum requests in flight.

    Returns
    -------
    numpy.ndarray
        Validated FP16 vectors in input order, one row per paper.
    """
    vectors = np.empty((len(ids), dimension), dtype=np.float16)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # submit all slices before waiting so requests can overlap
        tasks = []
        for start in range(0, len(ids), batch):
            request_ids = ids[start : start + batch]
            future = pool.submit(embed_request, client, checkpoint, request_ids, dimension)
            tasks.append((start, future))

        # a slow request must not shift the rows belonging to another paper
        for start, future in tasks:
            vectors[start : start + batch] = future.result()

    check_vectors(vectors, dimension)
    return vectors


def prepare_papers(batch, offset, tokenizer):
    """
    Prepare a source batch while retaining the global position of every row.

    Parameters
    ----------
    batch : pyarrow.RecordBatch
        Paper ID, title and inverted abstract columns in COLUMNS order.
    offset : int
        Zero-based source position of the first row in the batch.
    tokenizer : Tokenizer
        Checkpoint tokenizer with the document length cap enabled.

    Returns
    -------
    tuple
        Source indices, paper IDs, token sequences, skip log bytes and truncation count.
    """
    # convert each column once before walking the rows
    source_ids, titles, inverted_indices = batch.columns
    rows = zip(source_ids.to_pylist(), titles.to_pylist(), inverted_indices.to_pylist())
    indices, paperids, texts = [], [], []
    skipped = bytearray()

    # record exactly one reason per rejected row, starting with missing IDs
    for i, (pid, title, inv) in enumerate(rows, offset):
        text = paper_text(title, inv)
        if not pid or not text:
            if not pid:
                reason = "paperid"
            elif not (title or "").strip():
                reason = "title"
            else:
                reason = "abstract"
            record = {"row_index": i, "paperid": pid, "reason": reason}
            skipped.extend(orjson.dumps(record) + b"\n")
            continue

        indices.append(i)
        paperids.append(pid)
        texts.append(text)

    # an entire batch may be skipped, including the final batch of a group
    ids, truncated = [], 0
    if texts:
        ids, truncated = tokenize_papers(tokenizer, texts)
    return indices, paperids, ids, skipped, truncated


def run_settings(source, checkpoint, model, parquet):
    """Bind a run to its source snapshot, local weights and preprocessing."""
    stat = source.stat()
    weights = sorted(checkpoint.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No model weights under {checkpoint}")
    artifacts = [checkpoint / "config.json", checkpoint / "tokenizer.json", *weights]
    return {
        "source": str(source.resolve()),
        "size": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "rows": parquet.metadata.num_rows,
        "groups": parquet.num_row_groups,
        "model": model,
        "checkpoint": str(checkpoint),
        "dimension": DIMENSIONS[model],
        "files": {path.name: digest(path) for path in artifacts},
        "max_length": MAX_LENGTH,
        "dtype": "float16",
        "format_version": 1,
    }


def save_manifest(directory, manifest, directory_fd):
    """Sync the manifest contents before replacement, then sync the directory entry."""
    temp = directory / "manifest.json.partial"
    with temp.open("w") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(directory / "manifest.json")
    os.fsync(directory_fd)


def sample_gpu(nv, gpu):
    """Read device-wide counters because the model runs in the SGLang process."""
    try:
        return {
            "gpu/utilization_pct": nv.nvmlDeviceGetUtilizationRates(gpu).gpu,
            "gpu/vram_gib": nv.nvmlDeviceGetMemoryInfo(gpu).used / 2**30,
            "gpu/power_w": nv.nvmlDeviceGetPowerUsage(gpu) / 1000,
            "gpu/temperature_c": nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
        }
    except nv.NVMLError as exc:
        logger.warning("GPU sample unavailable: %s", exc)
        return {}


class Progress:
    """Keep the manifest authoritative across restarts, even when logging is off."""

    def __init__(self, manifest, args, directory, fd):
        """Restore committed counters and reconnect to the same optional W&B run."""
        self.settings = manifest["settings"]
        self.total = self.settings["rows"]
        parts = manifest["parts"]
        self.embedded = sum(p["rows"] for p in parts)
        self.skipped = sum(p["skipped"] for p in parts)
        self.tokens = sum(p["tokens"] for p in parts)
        self.truncated = sum(p["truncated"] for p in parts)
        self.initial = self.embedded + self.skipped
        self.run = None
        self.gpu = None
        self.nvml = None
        if args.wandb:
            import wandb

            if "wandb_id" not in manifest:
                manifest["wandb_id"] = uuid.uuid4().hex
                save_manifest(directory, manifest, fd)
            fields = ("model", "dimension", "rows", "groups", "max_length")
            config = {key: self.settings[key] for key in fields}
            config.update(
                http_batch=HTTP_BATCH_SIZE,
                concurrent_requests=CONCURRENT_REQUESTS,
                peak_bf16_tflops=H100_PEAK_TFLOPS,
            )
            self.run = wandb.init(
                project=WANDB_PROJECT,
                name=f"sciscinet-v2-specter3-{args.model}",
                id=manifest["wandb_id"],
                resume="allow",
                dir=str(args.output.resolve()),
                config=config,
                settings=wandb.Settings(
                    console="off", disable_git=True, disable_code=True, save_code=False
                ),
            )
            logger.info("W&B run %s", self.run.url or self.run.id)

            # GPU sampling is optional, even when W&B is enabled
            try:
                import pynvml
            except ImportError as exc:
                logger.warning("GPU samples unavailable: %s", exc)
            else:
                try:
                    pynvml.nvmlInit()
                    self.nvml = pynvml
                    self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
                except pynvml.NVMLError as exc:
                    logger.warning("GPU samples unavailable: %s", exc)
            self.commit(self.initial, len(parts))
        self.started = time.monotonic()

    def batch(self, lengths, skipped, truncated, seconds):
        """Count every processed row and log serving rates for nonempty requests."""
        self.embedded += len(lengths)
        self.skipped += skipped
        self.tokens += sum(lengths)
        self.truncated += truncated
        if self.run is None:
            return
        processed = self.embedded + self.skipped
        # only the current session contributes elapsed time after a restart
        elapsed = time.monotonic() - self.started
        rate = (processed - self.initial) / elapsed
        metrics = {
            "progress/processed_pct": 100 * processed / self.total,
            "progress/eta_hours": (self.total - processed) / rate / 3600,
            "progress/papers_embedded": self.embedded,
            "progress/tokens": self.tokens,
            "throughput/source_rows_s": rate,
            "quality/skipped_rows": self.skipped,
            "quality/truncated_papers": self.truncated,
        }
        if seconds:
            flops = model_flops(self.settings["model"], lengths)
            metrics.update(
                {
                    "throughput/papers_s": len(lengths) / seconds,
                    "throughput/tokens_s": sum(lengths) / seconds,
                    "gpu/estimated_mfu_pct": estimated_mfu_pct(flops, seconds),
                    "input/mean_tokens": sum(lengths) / len(lengths),
                }
            )
        if self.gpu is not None:
            metrics.update(sample_gpu(self.nvml, self.gpu))
        self.run.log(metrics)

    def commit(self, offset, groups):
        """Report durable progress only after the manifest has been replaced."""
        if self.run is not None:
            self.run.log(
                {
                    "progress/committed_groups": groups,
                    "progress/committed_pct": 100 * offset / self.total,
                }
            )

    def finish(self, code):
        """Finish the W&B run and release any initialized NVML session."""
        if self.run is not None:
            self.run.finish(exit_code=code)
        if self.nvml is not None:
            self.nvml.nvmlShutdown()


def write_batch(writer, schema, prepared, client, checkpoint, progress, skipped):
    """Append accepted vectors to the shard and count rejected rows separately."""
    dimension = progress.settings["dimension"]
    indices, paperids, ids, rejected, truncated = prepared
    skipped.extend(rejected)
    if not ids:
        progress.batch([], rejected.count(b"\n"), 0, 0)
        return
    # time the same serving interval as the HTTP benchmark, excluding Parquet I/O
    started = time.monotonic()
    vectors = compute_specter_embeddings(client, checkpoint, ids, dimension)
    elapsed = time.monotonic() - started
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), dimension)
    writer.write_batch(
        pa.RecordBatch.from_arrays(
            [pa.array(indices, type=pa.int64()), pa.array(paperids, type=pa.string()), embedding],
            schema=schema,
        )
    )
    progress.batch(list(map(len, ids)), rejected.count(b"\n"), truncated, elapsed)


def process_row_group(parquet, group, offset, directory, tokenizer, client, checkpoint, progress):
    """
    Write and verify one source row group, including an all-skipped group.

    Parameters
    ----------
    parquet : pyarrow.parquet.ParquetFile
        Open source file.
    group, offset : int
        Zero-based row group and its first global row index.
    directory : Path
        Output directory for the selected checkpoint.
    tokenizer, client, checkpoint
        Tokenizer, HTTP connection pool and matching server model path.
    progress : Progress
        Counters for this run, including prior committed groups.

    Returns
    -------
    dict
        The shard counts and checksums that run_groups adds to the manifest.
    """
    dimension = progress.settings["dimension"]
    name = f"part-{group:05d}.parquet"
    temp = directory / (name + ".partial")
    schema = pa.schema(
        [
            ("row_index", pa.int64()),
            ("paperid", pa.string()),
            ("embedding", pa.list_(pa.float16(), dimension)),
        ]
    )
    skipped = bytearray()
    start = offset
    before_tokens, before_cut = progress.tokens, progress.truncated
    with (
        pq.ParquetWriter(
            temp, schema, compression="zstd", compression_level=1, use_dictionary=False
        ) as writer,
        ThreadPoolExecutor(1) as cpu,
    ):
        # queue the next CPU batch before sending the previous one to the GPU.
        # Advance the source offset even when some of those rows will be skipped.
        batches = parquet.iter_batches(
            batch_size=PARQUET_BATCH_SIZE, row_groups=[group], columns=COLUMNS
        )
        pending = None
        for batch in batches:
            current = cpu.submit(prepare_papers, batch, offset, tokenizer)
            offset += len(batch)
            if pending is not None:
                write_batch(writer, schema, pending.result(), client, checkpoint, progress, skipped)
            pending = current

        # flush the final prepared batch, which has no successor
        if pending is not None:
            write_batch(writer, schema, pending.result(), client, checkpoint, progress, skipped)

    # verify source coverage and vector norms before exposing the final filename
    expected = parquet.read_row_group(group, columns=["paperid"])["paperid"]
    rows = verify_shard(temp, dimension, start, expected, skipped)
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    entry = {
        "file": name,
        "rows": rows,
        "skipped": len(expected) - rows,
        "sha256": digest(temp),
        "tokens": progress.tokens - before_tokens,
        "truncated": progress.truncated - before_cut,
        "skip_bytes": len(skipped),
        "skip_sha256": hashlib.sha256(skipped).hexdigest(),
    }

    # sync both the shard and its skip log before committing the manifest.
    # If interrupted here, resume replays the group and trims the uncommitted log.
    temp.replace(directory / name)
    with (directory / "skipped.jsonl").open("ab") as log:
        log.write(skipped)
        log.flush()
        os.fsync(log.fileno())
    return entry


def run_groups(args, checkpoint, directory, fd, parquet):
    """
    Resume at the first uncommitted row group and advance in source order.

    Parameters
    ----------
    args : argparse.Namespace
        Input path, model, server port, tracking preference and optional group limit.
    checkpoint, directory : Path
        Local model checkpoint and the locked output directory.
    fd : int
        Directory descriptor used to sync each manifest replacement.
    parquet : pyarrow.parquet.ParquetFile
        Open source file whose row groups determine the shard boundaries.

    Returns
    -------
    None
        Commits one manifest entry per verified group. Errors stop the run.
    """
    settings = run_settings(args.source, checkpoint, args.model, parquet)
    logger.info(
        "Source %s | %d row groups | output %s", args.source, parquet.num_row_groups, directory
    )

    # initialize a new run only if there are no unrecognized outputs
    path = directory / "manifest.json"
    log = directory / "skipped.jsonl"
    if not path.exists():
        existing = {p.name for p in directory.iterdir()} - {
            "manifest.json.partial",
            "skipped.jsonl",
        }
        if existing or (log.exists() and log.stat().st_size):
            raise FileExistsError(f"Unrecognized existing output in {directory}")
        log.touch()
        save_manifest(directory, {"settings": settings, "parts": []}, fd)

    manifest = json.loads(path.read_text())
    if manifest["settings"] != settings:
        raise ValueError("Source, checkpoint or settings changed. Choose a new output root.")

    # trust the committed prefix only after its files and skip records pass verification
    offset, committed = verify_run(directory, manifest, parquet, resume=True)
    first = len(manifest["parts"])
    if first == parquet.num_row_groups:
        logger.info("All %d groups already complete", first)
        return

    # discard only the uncommitted tail from an interrupted append
    with log.open("r+b") as stream:
        stream.truncate(committed)
    stop = min(parquet.num_row_groups, first + (args.max_groups or parquet.num_row_groups))
    tokenizer = load_tokenizer(checkpoint)
    logger.info(
        "Loaded tokenizer from %s | processing groups %d through %d", checkpoint, first + 1, stop
    )
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", timeout=HTTP_TIMEOUT_SECONDS, trust_env=False
    ) as client:
        models = client.get("/v1/models").raise_for_status().json()["data"]
        if str(checkpoint) not in {model["id"] for model in models}:
            raise ValueError("Server checkpoint differs from requested model")
        progress = Progress(manifest, args, directory, fd)
        try:
            for group in range(first, stop):
                entry = process_row_group(
                    parquet, group, offset, directory, tokenizer, client, checkpoint, progress
                )
                # commit in sequence. A failed group must never advance the source offset.
                manifest["parts"].append(entry)
                save_manifest(directory, manifest, fd)
                offset += entry["rows"] + entry["skipped"]
                logger.info(
                    "Group %d/%d | %d embedded | %d skipped",
                    group + 1,
                    parquet.num_row_groups,
                    entry["rows"],
                    entry["skipped"],
                )
                progress.commit(offset, group + 1)
        except BaseException:
            progress.finish(1)
            raise
        progress.finish(0)
        logger.info(
            "Finished %d/%d groups | %d embedded | %d skipped",
            stop,
            parquet.num_row_groups,
            progress.embedded,
            progress.skipped,
        )


def embed(args, checkpoint):
    """Hold the model directory lock for the lifetime of the writer."""
    directory = args.output / f"specter3-{args.model}"
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pq.ParquetFile(args.source) as parquet:
            run_groups(args, checkpoint, directory, fd, parquet)
    finally:
        os.close(fd)


def main():
    """Launch the local server or run the resumable embedding writer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["serve", "embed"])
    parser.add_argument("--model", choices=DIMENSIONS, default="base")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "30000")))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--wandb", action="store_true", help="Log aggregate metrics to artemis")
    parser.add_argument("--max-groups", type=int, help="Limit the number of new groups in this run")
    args = parser.parse_args()
    if args.max_groups is not None and args.max_groups < 1:
        parser.error("--max-groups must be positive")
    if args.action == "serve" and args.wandb:
        parser.error("Use --wandb on the embed command")
    if args.action == "serve":
        serve(args.model, args.models, args.port)
    else:
        embed(args, (args.models / f"specter3-{args.model}").resolve())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    main()
