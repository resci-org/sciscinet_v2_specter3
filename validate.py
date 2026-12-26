# This Source Code Form is subject to the terms of the MIT
# License. If a copy of the same was not distributed with this
# file, You can obtain one at
# https://github.com/resci-org/sciscinet_v2_specter3/blob/main/LICENSE

"""Check SPECTER3 embeddings, Parquet files and benchmark neighbor agreement."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# document and embedding dimensions shared by both inference paths
DIMENSIONS = {"base": 1024, "large": 2560}
MAX_LENGTH = 4096

# validation reads rows in chunks, independent of the document token limit
VALIDATION_BATCH_SIZE = 4096
NORM_TOLERANCE = 0.001
MIN_COSINE = 0.995
REFERENCE_ROW_GROUP_SIZE = 8192
NEIGHBOR_SEED = 20261219
NEIGHBOR_QUERIES = 128


def check_vectors(vectors, dimension):
    """Check every embedding after FP16 storage, using FP32 for the norms."""
    if vectors.ndim != 2 or vectors.shape[1] != dimension or vectors.dtype != np.float16:
        raise ValueError(f"Expected FP16 vectors of width {dimension}")
    max_error = 0.0
    for start in range(0, len(vectors), VALIDATION_BATCH_SIZE):
        norms = np.linalg.norm(
            vectors[start : start + VALIDATION_BATCH_SIZE].astype(np.float32), axis=1
        )
        if not np.isfinite(norms).all() or np.max(abs(norms - 1)) > NORM_TOLERANCE:
            raise ValueError(f"Invalid embedding near row {start}")
        max_error = max(max_error, float(np.max(abs(norms - 1))))
    return max_error


def validate_write(path, ids, vectors):
    """
    Write benchmark vectors and verify the exact FP16 round trip.

    Parameters
    ----------
    path : Path
        Destination for the reference Parquet file.
    ids : pyarrow.Table
        Source indices and paper IDs in sample order.
    vectors : numpy.ndarray
        One normalized FP16 embedding per row of ids.

    Returns
    -------
    dict
        Norm error, file size, write time and round-trip status.
    """
    max_error = check_vectors(vectors, vectors.shape[1])
    table = ids.append_column(
        "embedding", pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), vectors.shape[1])
    )
    tmp = path.with_suffix(".partial")
    start = time.perf_counter()
    pq.write_table(
        table,
        tmp,
        compression="zstd",
        compression_level=1,
        use_dictionary=False,
        row_group_size=REFERENCE_ROW_GROUP_SIZE,
    )
    written = time.perf_counter() - start

    # keep readback validation outside the timed Parquet write
    readback = pq.ParquetFile(tmp).read()
    if not readback.equals(table):
        raise ValueError("ID or embedding mismatch after writing")
    tmp.replace(path)
    return {
        "max_norm_error": max_error,
        "bytes": path.stat().st_size,
        "write_s": written,
        "roundtrip_exact": True,
    }


def neighbor_check(root, results, source, indices, name):
    """
    Measure the effect of re-encoding queries on their nearest neighbors.

    Parameters
    ----------
    root, results, source : Path
        Model directory, benchmark output directory and input sample file.
    indices : list of int
        Query positions in the sample.
    name : str
        SPECTER3 model size.

    Returns
    -------
    dict
        Cosine agreement and neighbor overlap against a fixed candidate matrix.
        These checks measure reproducibility. They do not measure retrieval relevance.
    """
    import torch
    from sentence_transformers import SentenceTransformer
    from torch.nn import functional as F

    torch.set_float32_matmul_precision("highest")

    # check the sample identity and row order before using positional indices
    sample = pq.ParquetFile(source).read(columns=["paperid", "row_index", "text"])
    stats = json.loads((results / f"{name}.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != stats["sample_sha256"]:
        raise ValueError("Sample does not match this benchmark")
    output = pq.ParquetFile(results / f"{name}.parquet").read()
    for col in ("paperid", "row_index"):
        if not output[col].equals(sample[col]):
            raise ValueError(f"Mismatched {col} values or row ordering")

    # hold the candidate vectors fixed and re-encode only the queries
    vectors = output["embedding"].combine_chunks()
    data = vectors.values.to_numpy().reshape(len(vectors), vectors.type.list_size)
    database = F.normalize(torch.tensor(data, device="cuda", dtype=torch.float32), dim=1)
    rows = torch.tensor(indices, device="cuda")
    stored = database[rows]
    model = SentenceTransformer(
        str(root / f"specter3-{name}"),
        device="cuda",
        model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    )
    model.max_seq_length = MAX_LENGTH
    texts = [sample["text"][i].as_py() for i in indices]
    reference = model.encode(texts, batch_size=8, show_progress_bar=False, convert_to_tensor=True)
    reference = F.normalize(reference.float(), dim=1)
    cos = (stored * reference).sum(dim=1)

    # remove the query itself from both rankings after counting self matches
    stored_scores = stored @ database.T
    reference_scores = reference @ database.T
    query_rows = torch.arange(len(rows), device="cuda")
    self_top1 = (reference_scores.argmax(dim=1) == rows).sum().item()
    stored_scores[query_rows, rows] = -torch.inf
    reference_scores[query_rows, rows] = -torch.inf
    first = stored_scores.topk(10).indices
    second = reference_scores.topk(10).indices
    shared = (first[:, :, None] == second[:, None, :]).any(dim=-1).sum(dim=1)
    if not cos.min().item() >= MIN_COSINE:
        raise ValueError("Query reference agreement below tolerance")
    return {
        "model": name,
        "queries": len(indices),
        "candidates": len(vectors) - 1,
        "seed": NEIGHBOR_SEED,
        "sample_sha256": stats["sample_sha256"],
        "exact_ids": True,
        "min_cosine": cos.min().item(),
        "median_cosine": float(np.median(cos.cpu().numpy())),
        "mean_cosine": cos.mean().item(),
        "self_top1_count": self_top1,
        "top1_neighbor_agreement_count": (first[:, 0] == second[:, 0]).sum().item(),
        "mean_overlap_at_10": shared.sum().item() / (10 * len(rows)),
        "min_shared_neighbors_at_10": shared.min().item(),
        "count_by_shared_neighbors_at_10": shared.bincount(minlength=11).tolist(),
    }


def digest(path):
    """Compute a SHA-256 checksum without loading the entire file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_shard(path, dimension, start, expected, skipped):
    """
    Reconcile a shard and its skip log with one source group.

    Parameters
    ----------
    path : Path
        Temporary or committed Parquet shard.
    dimension : int
        Embedding width for the selected model.
    start : int
        Global source index of the first row in this group.
    expected : pyarrow.ChunkedArray
        All source paper IDs in order, including skipped rows.
    skipped : bytes or bytearray
        The portion of the JSONL skip log belonging to this group.

    Returns
    -------
    int
        Number of vectors verified against the source.
    """
    # translate global skip indices to group positions and reject duplicates
    included = np.ones(len(expected), dtype=bool)
    for line in skipped.splitlines():
        record = json.loads(line)
        i = record["row_index"] - start
        if (
            not 0 <= i < len(expected)
            or not included[i]
            or expected[i].as_py() != record["paperid"]
            or not record["reason"]
        ):
            raise ValueError(f"Invalid skipped row for {path}")
        included[i] = False

    # every remaining position must have a vector in the original source order
    indices = np.flatnonzero(included)
    written = 0
    with pq.ParquetFile(path) as shard:
        schema = shard.schema_arrow
        if (
            schema.names != ["row_index", "paperid", "embedding"]
            or schema.field("row_index").type != pa.int64()
            or schema.field("paperid").type != pa.string()
            or schema.field("embedding").type != pa.list_(pa.float16(), dimension)
        ):
            raise ValueError(f"Unexpected schema in {path}")
        for batch in shard.iter_batches(batch_size=VALIDATION_BATCH_SIZE):
            rows, ids, vectors = batch.columns
            if any(col.null_count for col in batch.columns) or vectors.values.null_count:
                raise ValueError(f"Unexpected nulls in {path}")
            positions = indices[written : written + len(batch)]
            if (
                not np.array_equal(rows.to_numpy(), positions + start)
                or ids.to_pylist() != expected.take(positions).to_pylist()
            ):
                raise ValueError(f"Source alignment mismatch in {path}")
            check_vectors(vectors.flatten().to_numpy().reshape(len(batch), dimension), dimension)
            written += len(batch)
    if written != len(indices):
        raise ValueError(f"Incomplete coverage in {path}")
    return written


def verify_run(directory, manifest, parquet, *, resume=False, partial=False):
    """
    Verify the contiguous sequence of shards recorded in the manifest.

    Parameters
    ----------
    directory, manifest, parquet
        Model output directory, saved run metadata and open source file.
    resume : bool
        Check hashes and permit one pending shard and an uncommitted skip-log tail.
    partial : bool
        Audit all committed vectors even if some groups have yet to run.

    Returns
    -------
    tuple of int
        Next global row offset and byte position after the last committed skip.
    """
    settings, parts = manifest["settings"], manifest["parts"]
    groups = parquet.num_row_groups
    if groups != settings["groups"] or parquet.metadata.num_rows != settings["rows"]:
        raise ValueError("Source footer differs from manifest")
    if len(parts) > groups or (len(parts) < groups and not (resume or partial)):
        raise ValueError(f"Found {len(parts)} of {groups} committed groups")

    # a crash between the shard rename and manifest update can leave one extra file
    expected = {f"part-{i:05d}.parquet" for i in range(len(parts))}
    extras = {p.name for p in directory.glob("part-*.parquet")} - expected
    pending = f"part-{len(parts):05d}.parquet"
    if extras and not (resume and len(parts) < groups and extras == {pending}):
        raise ValueError(f"Uncommitted shards in {directory}")

    # each manifest entry records the exact bytes appended for its source group
    offset = 0
    with (directory / "skipped.jsonl").open("rb") as log:
        for group, entry in enumerate(parts):
            path = directory / f"part-{group:05d}.parquet"
            if entry["file"] != path.name or digest(path) != entry["sha256"]:
                raise ValueError(f"Shard name or checksum mismatch for {path}")
            skipped = log.read(entry["skip_bytes"])
            if (
                hashlib.sha256(skipped).hexdigest() != entry["skip_sha256"]
                or skipped.count(b"\n") != entry["skipped"]
            ):
                raise ValueError(f"Corrupt skip log for {path}")
            count = parquet.metadata.row_group(group).num_rows
            if entry["rows"] + entry["skipped"] != count:
                raise ValueError(f"Wrong row count for {path}")

            # resume checks the bytes verified before publication. A standalone audit
            # also decodes every vector and compares the original paper IDs.
            if not resume:
                ids = parquet.read_row_group(group, columns=["paperid"])["paperid"]
                if verify_shard(path, settings["dimension"], offset, ids, skipped) != entry["rows"]:
                    raise ValueError(f"Manifest mismatch for {path}")
            offset += count
        committed = log.tell()
        if (not resume or len(parts) == groups) and log.read(1):
            raise ValueError("Uncommitted data in skipped.jsonl")
    return offset, committed


def main():
    """Audit production shards or compare reference benchmark neighbors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=DIMENSIONS, default="base")
    parser.add_argument(
        "--source", type=Path, default=Path("../sciscinet_papertitleabstract.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--partial", action="store_true", help="Allow an unfinished prefix")
    parser.add_argument(
        "--neighbors", action="store_true", help="Check the reference benchmark instead"
    )
    parser.add_argument("--models", type=Path, default=Path("/home/ubuntu/models"))
    args = parser.parse_args()
    if args.neighbors:
        root = args.output / "benchmark"
        sample = root / "phase1.parquet"
        population = range(pq.read_metadata(sample).num_rows)
        indices = random.Random(NEIGHBOR_SEED).sample(population, NEIGHBOR_QUERIES)
        report = neighbor_check(args.models, root, sample, indices, args.model)
        (root / f"{args.model}_neighbors.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return

    directory = args.output / f"specter3-{args.model}"
    manifest = json.loads((directory / "manifest.json").read_text())
    settings = manifest["settings"]
    if (
        settings["model"] != args.model
        or settings["dimension"] != DIMENSIONS[args.model]
        or settings["size"] != args.source.stat().st_size
    ):
        raise ValueError("Model, dimension or input size differs from manifest")
    with pq.ParquetFile(args.source) as source:
        rows, _ = verify_run(directory, manifest, source, partial=args.partial)
    skipped = sum(part["skipped"] for part in manifest["parts"])
    print(
        f"Verified {len(manifest['parts'])}/{settings['groups']} groups, "
        f"{rows - skipped:,} vectors, {skipped:,} skipped"
    )


if __name__ == "__main__":
    main()
