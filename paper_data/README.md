# Paper data

The per-trial records behind the results of *LASSI-Verify: Adaptive empirical verification of LLM-generated parallel scientific code transformations* (Correctness '26). From the repository root, `python scripts/reproduce_paper.py` recomputes the paper's numbers from these files and checks each one against the value printed in the paper. See [Reproducing the Paper](../README.md#reproducing-the-paper) for what each script produces.

## Contents

```
campaign/    17 experiment folders (named as the pipeline wrote them), one per kernel run
reference/   two saved aggregate files used by or compared against the analysis scripts
```

Each folder in `campaign/` holds:

| File | What it is |
|---|---|
| `oracle_results.csv` | Independent oracle verdict for every self-corrected LASSI variant (from `oracle_harness.py`) |
| `oracle_results_zeroshot.csv` | The same for the raw zero-shot variants |
| `result_lassi-verify_attempt_log.csv` | One row per attempt: tier verdicts, witness-chain label, LLM-judge verdict and response |
| `result_lassi-verify_pipeline_data.csv` | One row per trial: the pipeline's per-trial summary |
| `result_verification_log_*_Trial<N>.json` | Per-trial verification log: every tier's detail for every attempt |

The generated `.cu` variants, binaries, monitor logs and power traces (about 1.7 GB for the full campaign) are not included.

## Which folders, and what they contain

The paper's 16 kernels, 3 trials each, give 350 oracle-gradable LASSI variants and 37 zero-shot variants (Table II). The counts below are the paper's.

| Kernel | Oracle grade (Table II) | LASSI n | Zero-shot n | Folder(s) in `campaign/` |
|---|---|---:|---:|---|
| entropy | reliable (gold) | 22 | 3 | `KERNEL_EXP-SC26_ENTROPY_2__07-19-2026_t15_29_00` |
| all-pairs-distance | reliable (gold) | 22 | 1 | `…ALLPAIRS_1__07-20-2026_t00_11_40` |
| threadfence | reliable (gold) | 19 | 3 | `…THREADF_1__07-20-2026_t14_07_07` |
| layout | reliable (gold) | 12 | 2 | `…LAYOUT_1__07-20-2026_t18_40_16` |
| bsearch | reliable (gold) | 24 | 2 | `…BSEARCH_1__07-21-2026_t07_47_59` |
| floydwarshall | reliable (gold) | 27 | 3 | `…FLOYDW_1__07-23-2026_t00_31_21` and `…FLOYDW_2__07-23-2026_t07_42_47` (combined) |
| chacha20 | reliable (gold) | 27 | 3 | `…CHACHA20_1__07-22-2026_t17_22_45` |
| murmurhash3 | reliable (gold) | 23 | 2 | `…MURMURH_1__07-23-2026_t19_45_45` |
| atomicCost | reliable | 20 | 3 | `…ATOMIC_1__07-20-2026_t08_52_15` |
| extrema | reliable | 12 | 2 | `…EXTREMA_1__07-19-2026_t21_47_11` |
| randomaccess | weak | 26 | 3 | `…RANDA_1__07-21-2026_t21_03_54` |
| colorwheel | broken; graded vs. source output | 27 | 3 | `…COLORW_1__07-22-2026_t13_50_27` |
| jaccard | weak (workload) | 23 | 1 | `…JACCARD_1__07-24-2026_t10_49_40` |
| segment-reduce | reliable (gold) | 21 | 3 | `…SEGMENTR_1__07-25-2026_t19_56_25` |
| lid-driven-cavity | absent; graded vs. source output | 24 | 3 | `…LIDDRIVENC_1__07-24-2026_t16_03_41` |
| pathfinder | absent; graded vs. source output | 21 | 0 | `…PATHFINDER_1__07-26-2026_t05_34_18` |
| **Total** | | **350** | **37** | 17 folders |

Notes on the table:

- **Oracle grades.** Each kernel's built-in check was audited before being trusted as ground truth: *reliable* (exact or discrete, and the unmodified source passes it; *gold* marks the checks that compare against an independent reference), *weak* (tolerates a bounded fraction of wrong results by design), *broken* (the unmodified source fails its own check), or *absent*. Where the check is broken or absent, variants are graded against the source's own output. The audit is a one-time manual step, and the grades are fixed inputs to the analysis. The harness's per-kernel grading configuration is `KERNEL_CONFIGS` in `lassi_verify_analysis/oracle_harness.py`.
- **jaccard** is graded by a built-in check that covers only a fixed 4×4 known-answer matrix, not the benchmark workload, so its clean cells are weaker evidence than those of other kernels.
- **pathfinder** has no zero-shot population because all three of its zero-shot variants crashed and were excluded as untestable.
- **colorwheel and lid-driven-cavity** hold one extra row each in `oracle_results.csv` (28 and 25). Each is one `UNTESTABLE` row, which the analysis excludes, giving the paper's 27 and 24 and a total of 350.
- **Why two floydwarshall folders.** Trial 1 is in the first folder. Trials 2 and 3 of the original run aborted at Tier 3, so they were re-run as a two-trial top-up, which is the second folder. The abort did not recur in the top-up.
- **Not included.** Runs the paper does not use were left out: `ENTROPY_1` (discarded after a since-fixed bug), `EXTREMA_2`, the two `JACOBI` runs, `KEOGH` and `MATRIXR`. `jacobi`, `keogh` and `matrix-rotate` appear in the paper only as qualitative exhibits or excluded kernels.

## Reference files

- `reference/oracle_confusion_matrix_cumulative.csv` is the aggregate table `paper_oracle_results.py` reads to produce Table III and Fig. 2. It was saved on 2026-07-27. The script that wrote it is not in this repository, and it may have been assembled by hand. It reproduces the paper's Table III, and `reproduce_paper.py` also recomputes Table III directly from `campaign/` with `oracle_confusion.py`, so the two are checked against each other and against the paper.
- `reference/ablation_results_cumulative.csv` is the saved output of `ablation.py` (2026-07-27). `reproduce_paper.py` recomputes the same quantities from `campaign/`.

## Provenance

The data was generated between 2026-07-19 and 2026-07-26 by the pipeline as of commit `7aaff6c`, on one NVIDIA RTX 5000 Ada (`sm_89`), with GPT-5.4 for refactoring and instrumentation and GPT-4.1 as the judge. The paper describes one uniform pipeline configuration for all kernels.
