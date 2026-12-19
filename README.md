# SciSciNet-v2 SPECTER3

Generate one embedding per eligible [SciSciNet-v2](https://northwestern-cssi.github.io/sciscinet/) title and abstract with [SPECTER3-base](https://huggingface.co/allenai/specter3-base) or [SPECTER3-large](https://huggingface.co/allenai/specter3-large).

* [sglang.sh](sglang.sh) starts the local SGLang embedding server with the benchmarked H100 settings.
* [specter3.py](specter3.py) prepares documents and writes resumable Parquet shards.
* [benchmark.py](benchmark.py) samples papers and measures Transformers and SGLang throughput.
* [validate.py](validate.py) verifies committed shards against the source and checks benchmark neighbor agreement.

## Run Large on the H100

Use the pod's `mlx` environment from the repository root. The default input is `../sciscinet_papertitleabstract.parquet`. Local checkpoints belong in `/home/ubuntu/models/specter3-{base,large}`. Use `--source` and `--models` to override these paths. Both processes must use the same checkpoint and port.

The writer uses Python 3.12, NumPy, PyArrow with FP16 support, orjson, tokenizers and httpx. Serving requires the tested SGLang build with FA3 and CUDA 13. The optional monitoring packages are wandb and nvidia-ml-py. The reference benchmark also needs PyTorch, Transformers and Sentence Transformers.

Start the model in one terminal.

```bash
conda activate mlx
./sglang.sh large
```

The equivalent Python command, `python specter3.py serve --model large`, invokes the same script. For a custom checkpoint directory, set `MODELS_DIR` for the shell launcher and pass the same directory to the writer with `--models`.

Once the server is healthy, run the writer in another terminal. Omit `--wandb` to disable tracking. Replace `large` with `base` in both commands for Base.

```bash
conda activate mlx
# If the monitoring dependencies or login are missing
python -m pip install wandb nvidia-ml-py
wandb login

python specter3.py embed --model large --wandb
```

For a one-group pilot, add `--max-groups 1`. Check it with `python validate.py --model large --partial`. Run the same embed command without the limit to finish the remaining groups. The limit counts new groups per invocation.

## Monitor the run

With `--wandb`, the writer prints the W&B run URL. Open **artemis → sciscinet-v2-specter3-large** in your authenticated workspace. Set `WANDB_ENTITY` if the project belongs to a team other than your default. The manifest stores the W&B run ID. Keep the same entity and output directory when resuming. Metrics use W&B's automatic step counter. Offline sessions cannot join an online history until synced.

| Panel | What to watch |
|---|---|
| `progress/processed_pct`, `progress/committed_pct` | Rows processed including skips, and the fraction safely checkpointed. The committed curve advances in steps. |
| `progress/committed_groups`, `progress/eta_hours` | Verified shards out of 467 and time left at the current session's average input rate. |
| `progress/papers_embedded`, `progress/tokens` | Cumulative vectors and processed tokens after truncation. |
| `throughput/papers_s`, `throughput/tokens_s` | Batch serving rates including HTTP, normalization and FP16 conversion. |
| `throughput/source_rows_s` | Average source rows per second since restart, including preprocessing and completed shard writes. |
| `gpu/estimated_mfu_pct` | Useful matrix FLOPs divided by serving time and the H100 SXM dense BF16 peak of 989 TFLOP/s. |
| `gpu/utilization_pct`, `gpu/vram_gib`, `gpu/power_w`, `gpu/temperature_c` | Device 0 samples at batch boundaries when NVML is available. VRAM here is a snapshot. |
| `input/mean_tokens`, `quality/truncated_papers`, `quality/skipped_rows` | Mean capped length per batch and cumulative truncation and skip counts. |

The writer logs every 4,096 source rows or at the end of a group. Shard progress updates after the manifest is committed. On restart, processed counts can roll back to the last commit. ETA covers the full source even for a limited pilot. Only aggregate metrics and run configuration are explicitly logged. Console capture, code saving and Git tracking are disabled. Paper IDs, text, vectors, skip records and Parquet files stay local.

## Output and recovery

```text
outputs/
└── specter3-large/
    ├── part-00000.parquet
    ├── ...
    ├── part-00466.parquet
    ├── manifest.json
    └── skipped.jsonl
```

Each input row group produces a shard, including an empty shard if all its rows were skipped. Base writes under `outputs/specter3-base/`. Git ignores all outputs. Allow at least 583 GiB for the raw Large vectors before compression, plus headroom for metadata, logs and temporary files.

* `row_index` is the zero-based global source position. `paperid` is the original string. `embedding` is a fixed-size list of 1,024 Base or 2,560 Large FP16 values.
* Input text follows `Title: <title>\n\nAbstract: <abstract>`. The writer reconstructs word positions, keeps all languages, caps at 4,096 tokens with the attended terminal token intact, and normalizes vectors in FP32.
* The skip log records source index, paper ID and reason for missing IDs, blank titles or unusable abstracts. Model, network and storage errors stop the run.
* Each shard is read back and checked against source IDs, positions, skips, dimensions and norms. The writer renames the temporary shard, syncs the skip log and atomically replaces the manifest. A directory lock permits one writer per model.
* Rerun the same command after interruption. Resume compares the source path, size, modification time and footer counts, verifies checkpoint and committed output hashes, discards any uncommitted skip-log tail and replays the unfinished group. Verifying existing shards requires reading their bytes. Use a fresh `--output` root for a different input or model revision.

After completion, independently verify all IDs, hashes, skip counts, dimensions and norms.

```bash
python validate.py --model large
```

## Corpus token distribution

The CPU scan found 122,218,225 eligible rows out of 122,351,775. Base and Large produced identical token counts across those rows. The median was 229 tokens, and 261,841 papers (0.214%) exceeded the 4,096-token cap. The inset shows the long tail before truncation.

![Title and abstract token counts for SPECTER3-small, Base and Large across SciSciNet-v2, with an inset showing papers above each token count](media/corpus.png)

### Phase 1 sample of 100,000 papers

For Base and Large, the sample median was 228 tokens per paper, one token below the full-corpus median. In the sample, 207 papers (0.207%) exceeded 4,096 tokens.

![SPECTER3 token distributions for titles and abstracts in the 100,000-paper SciSciNet-v2 benchmark sample](media/corpus_100k.png)

## Benchmark

The first two commands prepare the uniform 100k sample and the Transformers reference. Run the reference and neighbor check with the GPU free. Start the Large server before running the HTTP comparison. Outputs live in `outputs/benchmark/`.

```bash
python benchmark.py sample
python benchmark.py reference --model large
python validate.py --neighbors --model large
# With the server running
python benchmark.py http --model large --size 100000 --repeats 1
```

The measured server settings are BF16, FA3, 65,536 prefill tokens, 512 running requests, a 0.45 static memory fraction and an 8,192-token server context. Change `PREFILL_TOKENS`, `MAX_REQUESTS`, `MEM_FRACTION` or `PORT` when launching to compare configurations. The client sends eight concurrent requests of 128 papers each to the loopback embeddings endpoint.

### Prefill budget on one H100

Both models reached their highest median throughput at 65,536 prefill tokens. The sweep used 4,096 papers per trial, 1,024 request slots and a static memory fraction of 0.90. For Large, increasing the budget to 262,144 raised peak VRAM from 17.57 to 51.34 GiB while throughput fell from 282.2 to 271.6 papers/s.

![SPECTER3-base and Large throughput and estimated MFU across six prefill budgets, with peak VRAM for each configuration](media/prefill.png)

### Sustained serving with 512 slots and a 0.45 static memory fraction

| Previous 100k HTTP run | Papers/s | Estimated MFU | Peak VRAM |
|---|---:|---:|---:|
| Base | 1,727.9 | 47.13% | 4.66 GiB |
| Large | 285.2 | 61.08% | 17.54 GiB |

These measurements used prepared token IDs. On an 8,192-paper replay matched to the full capped length distribution, Large reached 284.8 papers/s and 61.33% estimated MFU. This projects to about 119 hours of serving before production I/O and preprocessing overhead.

The original Large comparison found 12 of 100k rows below 0.995 cosine against packed Transformers. These were two repeated publisher placeholders. In an independent audit of the 32 lowest-agreement rows, SGLang's minimum cosine against FP32 was 0.998031. The production validator checks file integrity and numerical properties. Scientific retrieval quality requires separate evaluation.
