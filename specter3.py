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

from validate import DIMENSIONS, MAX_LENGTH, check_vectors, digest, verify_run, verify_shard

SOURCE = Path("../sciscinet_papertitleabstract.parquet")
MODELS = Path("/home/ubuntu/models")
COLUMNS = ["paperid", "title", "abstract_inverted_index"]
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)


def model_flops(name, lengths):
    """Useful linear maps and lower-triangular attention products, excluding padding."""
    layers, width, intermediate, q, kv = {
        "base": (28, 1024, 3072, 2048, 1024),
        "large": (36, 2560, 9728, 4096, 1024),
    }[name]
    linear = 6 * width * intermediate + 4 * width * (q + kv)
    return sum(layers * n * (linear + 2 * (n + 1) * q) for n in lengths)


def serve(model, models, port):
    """Use the same H100 configuration as a direct ./sglang.sh invocation."""
    launcher = Path(__file__).resolve().with_name("sglang.sh")
    env = dict(os.environ, MODELS_DIR=str(models.resolve()), PORT=str(port))
    os.execve(launcher, [str(launcher), model], env)


def reconstruct_abstract_from_inverted_index(inverted_index):
    """Restore word order, closing position gaps as in the SPECTER2 release."""
    if not inverted_index:
        return ""
    try:
        words = orjson.loads(inverted_index)
    except orjson.JSONDecodeError:
        return ""
    if not isinstance(words, dict) or not words:
        return ""

    # Size by actual occurrences so a stray position cannot exhaust memory.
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
    """Return one unprompted document, or None for an unusable title or abstract."""
    if not title or not title.strip():
        return None
    abstract = reconstruct_abstract_from_inverted_index(inverted_index)
    if not abstract:
        return None
    return f"Title: {title.strip()}\n\nAbstract: {abstract}"


def load_tokenizer(checkpoint):
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    return tokenizer


def tokenize_papers(tokenizer, texts):
    """Let the tokenizer reserve the final attended token before truncation."""
    encoded = tokenizer.encode_batch_fast(texts, add_special_tokens=True)
    ids = [item.ids for item in encoded]
    if any(not row or row[-1] != 151643 or len(row) > MAX_LENGTH for row in ids):
        raise ValueError("Unexpected SPECTER3 terminal token or sequence length")
    return ids, sum(bool(item.overflowing) for item in encoded)


def embed_request(client, checkpoint, ids, dimension):
    payload = dict(model=str(checkpoint), input=ids, encoding_format="base64")
    response = client.post("/v1/embeddings", content=orjson.dumps(payload),
                           headers={"Content-Type": "application/json"})
    response.raise_for_status()
    result = orjson.loads(response.content)
    if result["usage"]["prompt_tokens"] != sum(map(len, ids)):
        raise ValueError("SGLang prompt token count differs from client")
    if [item["index"] for item in result["data"]] != list(range(len(ids))):
        raise ValueError("Missing or reordered embeddings")
    vectors = np.stack([
        np.frombuffer(base64.b64decode(item["embedding"], validate=True), dtype="<f4")
        for item in result["data"]
    ])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if vectors.shape[1] != dimension or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid vector or model dimension")
    return (vectors / norms).astype(np.float16)


def compute_specter_embeddings(client, checkpoint, ids, dimension, batch=128, workers=8):
    """Collect concurrent responses in the original paper order."""
    vectors = np.empty((len(ids), dimension), dtype=np.float16)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [(i, pool.submit(embed_request, client, checkpoint, ids[i:i + batch], dimension))
                 for i in range(0, len(ids), batch)]
        for i, future in tasks:
            vectors[i:i + batch] = future.result()
    check_vectors(vectors, dimension)
    return vectors


def prepare_papers(batch, offset, tokenizer):
    indices, paperids, texts = [], [], []
    skipped = bytearray()
    for i, (pid, title, inv) in enumerate(zip(*(col.to_pylist() for col in batch.columns)), offset):
        text = paper_text(title, inv)
        if not pid or not text:
            reason = "paperid" if not pid else "title" if not (title or "").strip() else "abstract"
            skipped.extend(orjson.dumps(dict(row_index=i, paperid=pid, reason=reason)) + b"\n")
            continue
        indices.append(i)
        paperids.append(pid)
        texts.append(text)
    ids, truncated = tokenize_papers(tokenizer, texts) if texts else ([], 0)
    return indices, paperids, ids, skipped, truncated


def run_settings(source, checkpoint, model, parquet):
    """Bind a run to its source snapshot, local weights and preprocessing."""
    stat = source.stat()
    weights = sorted(checkpoint.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No model weights under {checkpoint}")
    artifacts = [checkpoint / "config.json", checkpoint / "tokenizer.json", *weights]
    return dict(source=str(source.resolve()), size=stat.st_size, modified_ns=stat.st_mtime_ns,
                rows=parquet.metadata.num_rows, groups=parquet.num_row_groups,
                model=model, checkpoint=str(checkpoint), dimension=DIMENSIONS[model],
                files={path.name: digest(path) for path in artifacts},
                max_length=MAX_LENGTH, dtype="float16", format_version=1)


def save_manifest(directory, manifest, directory_fd):
    temp = directory / "manifest.json.partial"
    with temp.open("w") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(directory / "manifest.json")
    os.fsync(directory_fd)


class Progress:
    """Keep the manifest authoritative across restarts, even when logging is off."""

    def __init__(self, manifest, args, directory, fd):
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
        if args.wandb:
            import wandb

            if "wandb_id" not in manifest:
                manifest["wandb_id"] = uuid.uuid4().hex
                save_manifest(directory, manifest, fd)
            config = {k: self.settings[k] for k in ("model", "dimension", "rows", "groups", "max_length")}
            config.update(http_batch=128, concurrent_requests=8, peak_bf16_tflops=989)
            self.run = wandb.init(
                project="artemis", name=f"sciscinet-v2-specter3-{args.model}",
                id=manifest["wandb_id"], resume="allow", dir=str(args.output.resolve()),
                config=config, settings=wandb.Settings(console="off", disable_git=True,
                                                       disable_code=True, save_code=False),
            )
            logger.info("W&B run %s", self.run.url or self.run.id)
            # SGLang runs in a different process. Read the entire dedicated GPU.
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
        self.embedded += len(lengths)
        self.skipped += skipped
        self.tokens += sum(lengths)
        self.truncated += truncated
        if self.run is None:
            return
        processed = self.embedded + self.skipped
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
            metrics.update({
                "throughput/papers_s": len(lengths) / seconds,
                "throughput/tokens_s": sum(lengths) / seconds,
                "gpu/estimated_mfu_pct": 100 * flops / (seconds * 989e12),
                "input/mean_tokens": sum(lengths) / len(lengths),
            })
        if self.gpu is not None:
            nv = self.nvml
            try:
                metrics.update({
                    "gpu/utilization_pct": nv.nvmlDeviceGetUtilizationRates(self.gpu).gpu,
                    "gpu/vram_gib": nv.nvmlDeviceGetMemoryInfo(self.gpu).used / 2**30,
                    "gpu/power_w": nv.nvmlDeviceGetPowerUsage(self.gpu) / 1000,
                    "gpu/temperature_c": nv.nvmlDeviceGetTemperature(self.gpu, nv.NVML_TEMPERATURE_GPU),
                })
            except nv.NVMLError as exc:
                logger.warning("GPU sample unavailable: %s", exc)
        self.run.log(metrics)

    def commit(self, offset, groups):
        if self.run is not None:
            self.run.log({"progress/committed_groups": groups,
                          "progress/committed_pct": 100 * offset / self.total})

    def finish(self, code):
        if self.run is not None:
            self.run.finish(exit_code=code)
        if hasattr(self, "nvml"):
            self.nvml.nvmlShutdown()


def process_row_group(parquet, group, offset, directory, tokenizer, client, checkpoint, progress):
    """Write a bounded batch at a time, including a valid empty shard for all-skipped groups."""
    dimension = progress.settings["dimension"]
    name = f"part-{group:05d}.parquet"
    temp = directory / (name + ".partial")
    schema = pa.schema([
        ("row_index", pa.int64()), ("paperid", pa.string()),
        ("embedding", pa.list_(pa.float16(), dimension)),
    ])
    skipped = bytearray()
    start = offset
    before_tokens, before_cut = progress.tokens, progress.truncated
    with pq.ParquetWriter(temp, schema, compression="zstd", compression_level=1,
                          use_dictionary=False) as writer, ThreadPoolExecutor(1) as cpu:
        # Prepare the next batch while the H100 processes the previous one.
        batches = parquet.iter_batches(batch_size=4096, row_groups=[group], columns=COLUMNS)
        pending = None
        for batch in batches:
            current = cpu.submit(prepare_papers, batch, offset, tokenizer)
            offset += len(batch)
            if pending is not None:
                write_batch(writer, schema, pending.result(), client, checkpoint, progress, skipped)
            pending = current
        if pending is not None:
            write_batch(writer, schema, pending.result(), client, checkpoint, progress, skipped)

    expected = parquet.read_row_group(group, columns=["paperid"])["paperid"]
    rows = verify_shard(temp, dimension, start, expected, skipped)
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    entry = dict(file=name, rows=rows, skipped=len(expected) - rows, sha256=digest(temp),
                 tokens=progress.tokens - before_tokens, truncated=progress.truncated - before_cut,
                 skip_bytes=len(skipped), skip_sha256=hashlib.sha256(skipped).hexdigest())
    temp.replace(directory / name)
    with (directory / "skipped.jsonl").open("ab") as log:
        log.write(skipped)
        log.flush()
        os.fsync(log.fileno())
    return entry


def write_batch(writer, schema, prepared, client, checkpoint, progress, skipped):
    dimension = progress.settings["dimension"]
    indices, paperids, ids, rejected, truncated = prepared
    skipped.extend(rejected)
    if not ids:
        progress.batch([], rejected.count(b"\n"), 0, 0)
        return
    started = time.monotonic()
    vectors = compute_specter_embeddings(client, checkpoint, ids, dimension)
    elapsed = time.monotonic() - started
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), dimension)
    writer.write_batch(pa.RecordBatch.from_arrays(
        [pa.array(indices, type=pa.int64()), pa.array(paperids, type=pa.string()), embedding],
        schema=schema,
    ))
    progress.batch(list(map(len, ids)), rejected.count(b"\n"), truncated, elapsed)


def embed(args, checkpoint):
    directory = args.output / f"specter3-{args.model}"
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pq.ParquetFile(args.source) as parquet:
            run_groups(args, checkpoint, directory, fd, parquet)
    finally:
        os.close(fd)


def run_groups(args, checkpoint, directory, fd, parquet):
    settings = run_settings(args.source, checkpoint, args.model, parquet)
    path = directory / "manifest.json"
    log = directory / "skipped.jsonl"
    if not path.exists():
        existing = {p.name for p in directory.iterdir()} - {"manifest.json.partial", "skipped.jsonl"}
        if existing or (log.exists() and log.stat().st_size):
            raise FileExistsError(f"Unrecognized existing output in {directory}")
        log.touch()
        save_manifest(directory, dict(settings=settings, parts=[]), fd)

    manifest = json.loads(path.read_text())
    if manifest["settings"] != settings:
        raise ValueError("Source, checkpoint or settings changed. Choose a new output root.")
    # A crash can leave one renamed shard or a partial log append beyond the last commit.
    offset, committed = verify_run(directory, manifest, parquet, resume=True)
    first = len(manifest["parts"])
    if first == parquet.num_row_groups:
        logger.info("All %d groups already complete", first)
        return
    with log.open("r+b") as stream:
        stream.truncate(committed)
    stop = min(parquet.num_row_groups, first + (args.max_groups or parquet.num_row_groups))
    tokenizer = load_tokenizer(checkpoint)
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=180, trust_env=False) as client:
        models = client.get("/v1/models").raise_for_status().json()["data"]
        if str(checkpoint) not in {model["id"] for model in models}:
            raise ValueError("Server checkpoint differs from requested model")
        progress = Progress(manifest, args, directory, fd)
        try:
            for group in range(first, stop):
                entry = process_row_group(parquet, group, offset, directory, tokenizer, client,
                                          checkpoint, progress)
                manifest["parts"].append(entry)
                save_manifest(directory, manifest, fd)
                offset += entry["rows"] + entry["skipped"]
                logger.info("Group %d/%d | %d embedded | %d skipped", group + 1,
                            parquet.num_row_groups, entry["rows"], entry["skipped"])
                progress.commit(offset, group + 1)
        except BaseException:
            progress.finish(1)
            raise
        progress.finish(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["serve", "embed"])
    parser.add_argument("--model", choices=DIMENSIONS, default="base")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "30000")))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
