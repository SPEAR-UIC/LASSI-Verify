# LASSI-Verify

<img src="lassi/lassi-verify-logo.png" alt="LASSI-Verify Logo" width="300"/>

[![DOI](https://zenodo.org/badge/1034799477.svg)](https://doi.org/10.5281/zenodo.24704760)

## What is LASSI-Verify?

LASSI-Verify is an adaptive empirical verification framework for parallel scientific GPU code transformations. Its goal is to determine whether an LLM-generated refactoring of a CUDA kernel (optimized for runtime performance) is functionally equivalent to the original source and genuinely better-performing. The framework is adaptive in that verification properties are drawn from structured catalogs and instantiated relative to each specific transformation, while the three-tier architecture and mandatory coverage requirements remain fixed.
It wraps around a multi-iteration LLM self-improvement loop ("LASSI") with three formal-methods-grounded verification tiers that together provide correctness evidence without requiring formal proofs or exhaustive testing.

## How It Works

LASSI-Verify treats the source kernel's observable behavior as its specification and grounds acceptance of each LLM-generated variant in three tiers, all mandatory and none individually sufficient:

1. **Tier 1 — Invariant assertions.** LLM-proposed, catalog-grounded runtime assertions over program state, inserted into both source and variant.
2. **Tier 2 — Observational equivalence.** Empirical comparison of output state between source and variant under matched execution.
3. **Tier 3 — Metamorphic relations.** Property-based checks that must hold across systematically perturbed executions of the variant.

A **witness chain** — a seeded, cheat-resistant instrumentation mechanism — supplies launch-integrity evidence for benchmark-structured (timed-loop) code, added after observing LLMs delete timed work to fabricate speedups. Every tier failure doubles as a repair signal fed back into the next LLM self-correction attempt. An LLM-as-judge verdict is also recorded for comparison, but never contributes to the framework's own accept/reject decision.

See the paper for the full design and preliminary results (citation below).

> **Scope of this release.** This repository reproduces the paper's CUDA runtime-performance experiment: the pipeline, the kernels, and the per-trial data and analysis scripts behind every number in the paper (see [Reproducing the Paper](#reproducing-the-paper)). Energy-aware refactoring is in [LASSI-EE](#related-projects). Further development, including merging code translation, optimization and verification into one pipeline, continues in [LASSI](https://github.com/SPEAR-UIC/LASSI).

## Repository Layout

- `run_lassi.py` — CLI entry point for running the pipeline (config via `config.yaml`)
- `lassiapp.py` — Streamlit GUI launcher
- `lassi/` — core package: `pipeline_v4.py` (orchestration), `verify.py` (Tier 1/2/3 instrumentation + witness chain), `prompt_dictionary.py` (LLM prompts), `context/` (property catalogs)
- `source_codes/HeCBench/` — the vendored CUDA kernels: the 16 analyzed in the paper plus five more that appear elsewhere in it (see `source_apps.json` for per-kernel build parameters)
- `lassi_verify_analysis/` — post-hoc analysis package: the scripts that compute the paper's tables, figures and statistics from the per-trial data, and some later analysis tooling
- `paper_data/` — the per-trial records behind the paper's numbers (see [Reproducing the Paper](#reproducing-the-paper))
- `scripts/` — `reproduce_paper.py`, which checks every reproducible number in the paper, and other utility/validation scripts
- `config.yaml.example` — experiment configuration template (copy to `config.yaml`)

## Benchmark Kernels

`source_codes/HeCBench/` contains the 16 HeCBench kernels analyzed in the paper (exec params are the positional
arguments passed to each benchmark binary, from `source_apps.json`), and five more listed below the table. The kernels are vendored from [HeCBench](https://github.com/zjin-lcf/HeCBench) and keep their original authorship and license terms:

| Kernel | Lines of Code | Exec Params | Local Header |
|---|---|---|---|
| all-pairs-distance | 328 | `10000` | — |
| atomicCost | 10 | `16 10` | — |
| bsearch | 279 | `8388608 100` | — |
| chacha20 | 130 | `300000` | `chacha20.h` |
| colorwheel | 154 | `10000 256 500000` | — |
| entropy | 171 | `10000 1024 1` | `reference.h` |
| extrema | 349 | `750` | `kernels.h`, `reference.h` |
| floydwarshall | 295 | `2048 100 16` | — |
| jaccard | 417 | `1024 512 1000` | — |
| layout | 197 | `2500` | — |
| lid-driven-cavity | 1079 | (none) | — |
| murmurhash3 | 245 | `750000 500` | — |
| pathfinder | 286 | `100000 10000 2500` | — |
| randomaccess | 158 | `10` | — |
| segment-reduce | 95 | `16384 100` | — |
| threadfence | 139 | `100 250000000` | — |

Five more kernels are included but are not among the 16 analyzed in the paper's tables, for the reasons the paper gives:

| Kernel | Lines of Code | Exec Params | Local Header | Role in the paper |
|---|---|---|---|---|
| jacobi | 235 | (none) | — | Cheat-detection exhibit from a development-phase pipeline version (Sec. VI-D) |
| matrix-rotate | 107 | `5000 101` | — | In-place kernel that violates the witness-sentinel assumption (Sec. VIII) |
| marchingCubes | 574 | `100` | `tables.h` | Order-nondeterministic output fails the determinism gate |
| dense-embedding | 193 | `100000 128 100` | — | Near-zero kernel time on the paper's GPU |
| keogh | 143 | `256 22500000 100` | `reference.h` | Its own tolerance check fails correct variants; a judge-failure exhibit (Sec. VI-C) |

Kernels with a local header compile correctly via the `-I` flag described in
[Adding a New Kernel](#adding-a-new-kernel). The header's contents are not part of the
LLM's refactoring prompt — only the `.cu` file's own text is sent, so the LLM sees the
`#include` line but never the header's definitions.

## Getting Started

### Requirements

- Linux with a CUDA-capable NVIDIA GPU and `nvcc` on `PATH` (CUDA 11.5+ for the default `native` architecture setting; see below)
- Python 3.12+
- Access to an LLM backend (see [LLM Backend Setup](#llm-backend-setup)). Runs make real LLM API calls, which cost money on hosted services.

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy the config template (config.yaml itself is gitignored; it's your
# per-experiment working file)
cp config.yaml.example config.yaml
```

> **Do not also install the `pynvml` package.** `requirements.txt` uses `nvidia-ml-py`, and the two conflict on the same `pynvml` Python namespace.

### GPU architecture

The `compiler.cuda_arch` field in `config.yaml` is passed to `nvcc` as `-arch=<value>` (full flags: `nvcc -std=c++14 -Xcompiler -Wall -arch=<value> -O3`). The default, `native`, lets `nvcc` detect your installed GPU. Set an explicit value such as `sm_80` (A100) or `sm_89` (Ada) if you use an older CUDA toolkit or want to pin it. The reported experiment used an NVIDIA RTX 5000 Ada (`sm_89`). The GUI exposes the same setting.

The analysis oracle harness (`lassi_verify_analysis/oracle_harness.py`) defaults to `sm_89`; set the `LASSI_CUDA_ARCH` environment variable to override it.

### LLM Backend Setup

LASSI-Verify's `llm.backend` config field selects which LLM backend the pipeline calls. Two options are supported:

| Backend | Who can use it | Required config |
|---|---|---|
| `ollama` | Anyone running a local [Ollama](https://ollama.com) server | None — connects to `localhost:11434` by default; make sure the chosen model has been pulled (`ollama pull <model>`) |
| `openai_compatible` | Anyone — works with OpenAI itself, an institutional LLM gateway that exposes an OpenAI-compatible endpoint, or any self-hosted server implementing the same REST contract (vLLM, llama.cpp server, LM Studio, OpenRouter, etc.) | `llm.openai_compatible.base_url` and an API key (either `llm.openai_compatible.api_key` in `config.yaml`, or the `OPENAI_API_KEY` environment variable) |

See `config.yaml.example` for the full field layout, and `lassiapp.py`'s GUI for an interactive way to configure this — for `openai_compatible`, the GUI's model dropdowns are populated dynamically from the endpoint's `/models` list rather than typed by hand.

### Quick first run

The template `config.yaml.example` is set to `atomicCost`, the smallest kernel (10 lines), which makes it the fastest way to confirm your setup works end to end. After copying it to `config.yaml`, set `llm.model`, `llm.model_coder` and `llm.model_judge` (and `base_url` / API key for `openai_compatible`), then run the CLI below. Larger kernels take considerably longer; the slowest runs in the paper take an hour or more per trial.

### Run via the CLI

```bash
python run_lassi.py                      # reads config.yaml
python run_lassi.py --config my_exp.yaml # use a different config file
python run_lassi.py --no-monitor         # skip the live web dashboard
```

Experiment configuration (kernel selection, LLM backend/model, GPU architecture, verification tier toggles, trial count, etc.) is read from the config file on every run. While the pipeline runs, a live dashboard streaming its output is served at `http://localhost:5007` (disable with `--no-monitor`).

### Run via the GUI

```bash
streamlit run lassiapp.py
```

Opens a browser-based form at `http://localhost:8501` for configuring and launching a run without editing `config.yaml` directly. The GUI writes `config.yaml` and then launches `run_lassi.py` for you.

## Output

Each run writes to `generated_codes/` (gitignored): per-trial refactored code, the instrumented verification variants, logs, and the result CSVs (`result_lassi-verify_pipeline_data.csv` and `result_lassi-verify_attempt_log.csv`). Experiment-level files, including each trial's best uninstrumented variant (`*_best_clean.cu`), are written to `generated_codes/experiment/<label>__<timestamp>/`.

## Analysis

The `lassi_verify_analysis/` package computes verified pass@k, verification-effectiveness and per-trial evidence summaries from those CSVs. This is separate from the oracle-anchored analysis and the per-layer ablation behind the paper's tables, which are described under [Reproducing the Paper](#reproducing-the-paper).

```bash
python -m lassi_verify_analysis.run_all \
  --data-dir path/to/experiment/csvs \
  --output-dir path/to/results
```

Point `--data-dir` at a run's `generated_codes/experiment/<label>__<timestamp>/` folder, or at a folder you've collected CSVs into. It must contain `lassi-verify_pipeline_data.csv` (required) and `lassi-verify_attempt_log.csv` (optional); the pipeline's `result_` filename prefix is also recognized.

## Reproducing the Paper

The code and data that accompany the paper are archived as release [`v1.0.0`](https://github.com/SPEAR-UIC/LASSI-Verify/releases/tag/v1.0.0):

| Paper | Release | Archive (DOI) |
|---|---|---|
| Dearing et al., Correctness '26 at SC26 | [`v1.0.0`](https://github.com/SPEAR-UIC/LASSI-Verify/releases/tag/v1.0.0) | [10.5281/zenodo.24704761](https://doi.org/10.5281/zenodo.24704761) |

To reproduce the paper, check out that tag (`git checkout v1.0.0`) or download the archive. The DOI in the badge at the top, [10.5281/zenodo.24704760](https://doi.org/10.5281/zenodo.24704760), always resolves to the latest LASSI-Verify release.

The per-trial records behind the paper's results are in [`paper_data/`](paper_data/): the oracle results, attempt logs, pipeline data and verification logs of the 17 experiment folders that make up the 16 kernels, 350 LASSI variants and 37 zero-shot variants (see [`paper_data/README.md`](paper_data/README.md)). To check every reproducible number in the paper against them, with no GPU and no LLM:

```bash
python scripts/reproduce_paper.py        # tables and figures go to ./paper_results
```

| Paper element | Script | Result |
|---|---|---|
| Table III, four axes (framework and LLM judge, LASSI and zero-shot) | `lassi_verify_analysis/oracle_confusion.py` | 318 / 0 / 19 / 13 (LASSI), 25 / 1 / 8 / 3 (zero-shot) |
| Table III, Fig. 2, and the per-kernel counts in Sec. VI-A | `lassi_verify_analysis/paper_oracle_results.py` | Per-kernel outcomes |
| Sec. VI-B: 546 attempts, Tier 1 failed 19, Tier 3 failed 62 (81 in-flight corrections) | `lassi_verify_analysis/ablation.py` | 546 / 19 and 380 / 62 |
| Sec. VI-C: the judge matched the printed check token on 250 of 278 variants (89.9%) | `lassi_verify_analysis/judge_token_agreement.py` | 278 / 250 |

`oracle_harness.py` produced the `oracle_results*.csv` files by compiling and running each variant independently of the framework's tiers. Table II's oracle grades are a one-time manual audit of each kernel's built-in check, recorded in [`paper_data/README.md`](paper_data/README.md). Re-running `oracle_harness.py` needs a GPU and the generated variants, which are not included (about 1.7 GB for the full campaign).

**The code that generated the data.** The experiment ran on the pipeline as of commit [`7aaff6c`](https://github.com/SPEAR-UIC/LASSI-Verify/commit/7aaff6c) (2026-07-19). This repository has changed since, mainly to make it usable outside Argonne: a generic OpenAI-compatible LLM backend was added (the Argonne-internal backend remains only as a legacy option, and the Cerebras and LM Studio options were removed), the CUDA architecture is configurable, and the repository was cleaned up for release. Pipeline work after the experiment also added an exhaustive Tier 2 checksum for integer and byte buffers, buffer-classification tolerances, and in-place support for the witness chain. None of these changes existed when the data was generated, and the later analysis tooling (`defect_injection/`, `buffer_*`, `inflight_catch_regrade.py` and the regrade scripts) is post-paper work too. To re-run the exact generation code, check out `7aaff6c`; its default endpoint is Argonne-internal, so everyone else should use `main` with any OpenAI-compatible endpoint.

**What a re-run will and won't reproduce.** LLM output is non-deterministic, so a new run produces different variants and different counts. The result to look for is the qualitative pattern: no false accepts from the three tiers, and false accepts from the LLM judge. The reported experiment used an NVIDIA RTX 5000 Ada (`sm_89`), GPT-5.4 for refactoring and instrumentation, and GPT-4.1 as the judge. One result is not reproducible from the shipped data: the development-phase `jacobi` cheat detection of Sec. VI-D came from a superseded pipeline version.

## Adding a New Kernel

No code changes required when adding a new kernel from the HeCBench collection not listed above. You only need to register details about the source code in a new `source_apps.json` entry.

1. **Layout.** HeCBench nests kernels as `src/<kernel>-cuda/main.cu`. This pipeline requires a flat `source_codes/HeCBench/<kernel>/<kernel>-cuda_main.cu` (and `<kernel>-hip_main.cu` for HIP). Rename the main file accordingly.
2. **Local headers.** Place any `#include`d header in the same kernel folder, referenced by filename only (no path). `code_manager.py` passes an `-I` flag for the kernel's source folder on every compile, so the include resolves regardless of where the generated/instrumented copy is compiled.
3. **`source_apps.json` entry**, under `"HeCBench"`:
   - `app_folder` — kernel folder name
   - `app_params` — positional CLI arguments (see the kernel's `argv` parsing or README)
   - `code_lines` — informational; shown in the GUI
4. `lassiapp.py`'s kernel dropdown reads `source_apps.json` directly — no further changes needed.


## Related Projects

LASSI-Verify is part of a suite of tools from the SPEAR research group exploring LLM-based automated refactoring of parallel scientific GPU/HPC code:

- [**LASSI**](https://github.com/SPEAR-UIC/LASSI) — the original self-correcting pipeline for translating parallel scientific code between languages (e.g., CUDA to OpenMP) via an iterative LLM self-correction loop. LASSI-Verify's self-correction loop builds directly on this design.
- [**LASSI-EE**](https://github.com/SPEAR-UIC/LASSI-EE) — re-targets the same self-correction loop at energy-efficiency refactoring, using runtime GPU power profiling and an LLM-as-judge screening step.
- **LASSI-Verify** (this repository) — replaces human review / LLM-judge screening with a three-tier empirical verification framework plus a witness chain for cheat-resistant loop-deletion detection.

See the Citation section below for references to all three.

## Citation

If you use LASSI-Verify in your research, please cite:

> M. T. Dearing, X. Wu, Z. Lan, and V. Taylor, "LASSI-Verify: Adaptive empirical verification of LLM-generated parallel scientific code transformations," in *Proceedings of the 10th International Workshop on Software Correctness for HPC Applications (Correctness '26), held with SC26: The International Conference for High Performance Computing, Networking, Storage and Analysis*, Nov. 2026. DOI: [10.1109/SCW72768.2026.00051](https://doi.ieeecomputersociety.org/10.1109/SCW72768.2026.00051)

See [`CITATION.cff`](CITATION.cff) for a machine-readable version.

### Related Publications

> M. T. Dearing, Y. Tao, X. Wu, Z. Lan, and V. Taylor, "LASSI: An LLM-based Automated Self-Correcting Pipeline for Translating Parallel Scientific Codes," in *International Workshop on Large Language Models and HPC (LLMxHPC), IEEE International Conference on Cluster Computing (CLUSTER)*, 2024. DOI: [10.1109/CLUSTERWorkshops61563.2024.00029](https://doi.org/10.1109/CLUSTERWorkshops61563.2024.00029)

> M. T. Dearing, Y. Tao, X. Wu, Z. Lan, and V. Taylor, "LASSI-EE: LLM-based automated refactoring of parallel scientific codes for energy efficiency," in *Proceedings of the 3rd International Workshop on Energy Efficiency with Sustainable Performance (EESP '26), held with SC26: The International Conference for High Performance Computing, Networking, Storage and Analysis*, Nov. 2026. DOI: [10.1109/SCW72768.2026.00196](https://doi.ieeecomputersociety.org/10.1109/SCW72768.2026.00196)

## License

Licensed under the Apache License 2.0 (see [`LICENSE`](LICENSE)). Vendored third-party kernels in `source_codes/` (from [HeCBench](https://github.com/zjin-lcf/HeCBench)) retain their original licenses. To report a security issue, see [`SECURITY.md`](SECURITY.md); to contribute, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
