# SPECTER3 embeddings for SciSciNet-v2

<p align="center">
  <a href="https://huggingface.co/datasets/akhilpandey95/sciscinet_v2_specter3"><img src="https://huggingface.co/datasets/huggingface/brand-assets/resolve/main/hf-logo.svg" width="24" height="24" align="absmiddle" alt="SPECTER3-Large embeddings on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/akhilpandey95/sciscinet_v2_specter3">SPECTER3-Large on Hugging&nbsp;Face</a> &ensp;
  <a href="https://console.cloud.google.com/storage/browser/sciscinet-neo/v2/embeddings">🌐&nbsp;SPECTER2&nbsp;embeddings</a>
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/Northwestern-CSSI/sciscinet-v2"><img src="https://huggingface.co/datasets/huggingface/brand-assets/resolve/main/hf-logo.svg" width="24" height="24" align="absmiddle" alt="SciSciNet-v2 on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/Northwestern-CSSI/sciscinet-v2">SciSciNet‑v2&nbsp;on&nbsp;Hugging&nbsp;Face</a> &ensp;
  <a href="https://northwestern-cssi.github.io/sciscinet/">🌐&nbsp;SciSciNet‑v2&nbsp;website</a>
</p>

This repository generates one [SPECTER3](https://arxiv.org/abs/2612.23488) embedding from the title and abstract of each eligible paper in [SciSciNet-v2](https://northwestern-cssi.github.io/sciscinet/). Each vector retains its `paperid`, so you can link measures of textual similarity to citation, authorship, and affiliation data.

## Data

Of the 122,351,775 rows in `sciscinet_papertitleabstract.parquet`, **122,218,225 were eligible for embedding**. We reconstructed abstracts from the word positions in `abstract_inverted_index` and kept papers in all languages. We excluded 133,550 rows with missing paper IDs, blank titles, or unusable abstracts.

SPECTER3-Base and Large produced identical token counts for every eligible paper. The median input length was 229 tokens, and 261,841 papers (0.214%) exceeded the 4,096-token limit.

![Distribution of title and abstract lengths across SciSciNet-v2. The inset shows the number of papers above each token count before truncation.](media/corpus.png)

## Embeddings

We used SPECTER3-Large to embed all 122,218,225 eligible papers, treating each title and abstract as a single document. The table shows the size of the raw FP16 vectors before compression, excluding IDs, metadata, and temporary files.

| Checkpoint | Dimensions | Bytes per vector | Full corpus |
|---|---:|---:|---:|
| [SPECTER3-Large](https://huggingface.co/allenai/specter3-large) | 2,560 | 5,120 | 583 GiB |

[`specter3.py`](specter3.py) formats each paper as `Title: <title>\n\nAbstract: <abstract>`. The tokenizer truncates long documents to 4,096 tokens while preserving the final token used for pooling. The client sends token IDs to a local SGLang server, L2-normalizes each returned vector in FP32, and stores it in FP16.

For the original SciSciNet-v2 SPECTER2 embeddings, see the [download instructions](https://northwestern-cssi.github.io/sciscinet/#faq) for `gs://sciscinet-neo/v2/embeddings/`.

## Benchmarks

On a single NVIDIA H100 SXM, we measured throughput on a uniform sample of 100,000 eligible papers. Timing began with prepared token IDs and included HTTP requests, inference, normalization, and FP16 conversion. It excluded text reconstruction, tokenization, and Parquet I/O.

| Model | Papers/s | Estimated model FLOPs utilization (MFU) | Peak GPU memory |
|---|---:|---:|---:|
| Base | 1,727.9 | 47.13% | 4.66 GiB |
| Large | 285.2 | 61.08% | 17.54 GiB |

The sample median was 228 tokens, one below the corpus median. A separate replay of 8,192 papers matched the full corpus length distribution after truncation. Large processed 284.8 papers/s in that run, which projects to **about 119 hours of serving time** for all eligible papers. End-to-end processing takes longer.

**Numerical agreement.** For Large, 12 of 100,000 embeddings had cosine similarity below 0.995 against the packed Transformers reference. Those rows contained two repeated publisher placeholders. When we checked the 32 lowest-agreement rows against an FP32 reference, the minimum cosine similarity for SGLang was 0.998031. These checks measure numerical agreement. Evaluating whether the embeddings retrieve relevant papers requires a separate experiment.

<details>
<summary>Sample distribution and H100 configuration</summary>

In the sample, 207 papers (0.207%) exceeded 4,096 tokens.

![Token counts for the 100,000 papers in the benchmark sample.](media/corpus_100k.png)

We varied the number of tokens SGLang could process in a single prefill batch. Each trial used 4,096 papers, 1,024 request slots, and a static memory fraction of 0.90. Both models reached their highest median throughput at 65,536 tokens. Increasing the budget to 262,144 tokens raised peak memory for Large from 17.57 to 51.34 GiB and reduced throughput from 282.2 to 271.6 papers/s.

![Throughput, estimated MFU, and peak GPU memory for Base and Large across six prefill budgets.](media/prefill.png)

For the 100,000-paper runs, [`sglang.sh`](sglang.sh) used BF16, FlashAttention-3, 65,536 prefill tokens, 512 request slots, a static memory fraction of 0.45, and an 8,192-token server context. The client sent eight concurrent requests of 128 papers each. The document limit remained 4,096 tokens.

</details>

<details>
<summary>Reproduce the 100,000-paper benchmark</summary>

Use the [setup below](#usage) with PyTorch, Transformers, Sentence Transformers, `flash-attn-3`, and `nvidia-ml-py`. With the GPU free, draw the sample, generate the Transformers reference, and check nearest-neighbor agreement.

```bash
python benchmark.py sample
python benchmark.py reference --model large
python validate.py --neighbors --model large
```

Start the Large server in another terminal with `./sglang.sh large`. Once it is ready, replay the same sample through SGLang.

```bash
python benchmark.py http --model large --size 100000 --repeats 1
```

[`benchmark.py`](benchmark.py) writes results to `outputs/benchmark/`. To compare server configurations, set `PREFILL_TOKENS`, `MAX_REQUESTS`, or `MEM_FRACTION` when launching the server.

</details>

## Usage

The H100 setup used Python 3.12, CUDA 13, and SGLang with FlashAttention-3. The embedding writer requires NumPy, PyArrow with FP16 support, orjson, tokenizers, and httpx. In both terminals, start in the repository root and activate the same environment (`conda activate mlx` on the benchmark machine).

1. **Prepare the inputs.** Download the [SciSciNet-v2](https://northwestern-cssi.github.io/sciscinet/) title and abstract file from `gs://sciscinet-neo/v2/sciscinet_papertitleabstract.parquet` to `../sciscinet_papertitleabstract.parquet`. Save the [Large checkpoint](https://huggingface.co/allenai/specter3-large) under `/home/ubuntu/models/specter3-large/`. For Base, use the [Base checkpoint](https://huggingface.co/allenai/specter3-base) and replace `large` with `base` throughout.

2. **Start the local server** in the first terminal. The default port is `30000`.

   ```bash
   ./sglang.sh large
   ```

3. **Run a pilot** in the second terminal once the server is ready. This processes one new Parquet row group and checks the completed output against the source.

   ```bash
   python specter3.py embed --model large --max-groups 1
   python validate.py --model large --partial
   ```

4. **Process the remaining groups** and verify the full run. [`validate.py`](validate.py) checks paper IDs, row positions, skip records, file hashes, vector dimensions, and norms.

   ```bash
   python specter3.py embed --model large
   python validate.py --model large
   ```

**Custom paths.** Set `MODELS_DIR` for the launcher and pass the same parent directory to the writer with `--models`. Use `--source` and `--output` consistently for embedding and validation. Set `PORT` in both terminals to change the port.

**Monitoring.** To track a run in Weights & Biases, install `wandb` and `nvidia-ml-py`, run `wandb login`, and add `--wandb` to the embedding command. The writer prints the run URL under the `artemis` project. Watch `progress/committed_pct` for progress saved to disk and `throughput/source_rows_s` for end-to-end throughput. The writer logs aggregate metrics and configuration. Paper IDs, text, and vectors stay local.

**Recovery.** After an interruption, rerun the embedding command with the same input, checkpoint, and output directory. The writer verifies the committed shards and restarts the first unfinished group. Verification reads the existing shards and can take time. Keep the same W&B entity to resume tracking. Use a fresh `--output` directory if the input or checkpoint changes.

## Outputs

The writer creates one Parquet shard per source row group, even if it skips every row in that group. A full run produces 467 shards under `outputs/specter3-large/` or `outputs/specter3-base/`.

| Column | Type | Description |
|---|---|---|
| `row_index` | int64 | Zero-based position in the source file. Skipped rows leave gaps. |
| `paperid` | string | Original SciSciNet-v2 paper ID |
| `embedding` | Fixed-size list of FP16 values | 1,024 values for Base or 2,560 for Large |

`manifest.json` records the run settings and verified shards. `skipped.jsonl` records the source position, paper ID, and reason for each skipped row. Inference, network, and storage errors stop the run.

Use Polars to read the first 1,024 papers across the Large shards. The lazy scan selects only the two columns needed for the example. Each row of the NumPy array `embeddings` corresponds to the same position in `paper_ids`.

```python
import polars as pl

papers = (
    pl.scan_parquet("outputs/specter3-large/part-*.parquet")
    .select("paperid", "embedding")
    .head(1024)
    .collect()
)

paper_ids = papers["paperid"].to_list()
embeddings = papers["embedding"].to_numpy()
print(embeddings.shape)  # (1024, 2560)
```

## Citation

If you use these embeddings in your research, please cite the SciSciNet-v2 dataset, the original SciSciNet paper, and SPECTER3.

**[SciSciNet-v2](https://doi.org/10.57967/hf/5692)**

```bibtex
@misc{akella2025sciscinetv2,
  author = {Akella, Akhil Pandey and Lin, Zihang and Qian, Yifan and Wang, Dashun},
  title  = {{SciSciNet-v2} - a refreshed update to {SciSciNet} a large-scale,
            integrated dataset designed to support research in the science of science domain},
  year   = {2025},
  doi    = {10.57967/hf/5692},
  url    = {https://northwestern-cssi.github.io/sciscinet/}
}
```

**[SciSciNet](https://doi.org/10.1038/s41597-023-02198-9)**

```bibtex
@article{lin2023sciscinet,
  author  = {Lin, Zihang and Yin, Yian and Liu, Lu and Wang, Dashun},
  title   = {{SciSciNet}: A large-scale open data lake for the science of science research},
  journal = {Scientific Data},
  year    = {2023},
  volume  = {10},
  number  = {1},
  pages   = {315},
  doi     = {10.1038/s41597-023-02198-9}
}
```

**[SPECTER3](https://arxiv.org/abs/2612.23488)**

```bibtex
@misc{atmakuri2026specter3,
  author        = {Atmakuri, Shriya and Haddad, Dany and Kishore, Varsha and
                   Tiktinsky, Aryeh and Downey, Doug and Feldman, Sergey and Singh, Amanpreet},
  title         = {{SPECTER3}: Embeddings for Scientific Search and Patent Retrieval},
  year          = {2026},
  eprint        = {2612.23488},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.23488}
}
```

## Acknowledgement

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/lambda-logo-light.svg">
  <img src="assets/lambda-logo-dark.svg" alt="Lambda" width="160">
</picture>

The computing resources for experiments involved in the study were supported entirely by Lambda’s Research Grant Program.

## License

The code and documentation in this repository are available under the [MIT License](LICENSE). The SciSciNet-v2 dataset and SPECTER3 checkpoints have their own terms of use. Lambda retains ownership of its [logos and trademarks](assets/README.md).
