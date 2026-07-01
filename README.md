# KMNetV2-FSL — single-file federated histopathology pipeline

One file (`kmnetv2_fsl.py`), one command, runs the whole thing start to finish:
in-memory non-IID partition → cross-dataset Shared-Learning warm-start → FedAvg
training of KMNetV2 (frozen MobileNetV2 + B-spline KAN head) over several seeds →
across-seed statistics → median-seed evaluation → saved `θ*` for the next dataset.

This implements the pipeline described in *“KMNetV2-FSL: An Efficient Federated
Learning Framework with Cross-Dataset Shared Learning for Privacy-Preserving
Histopathological Image Classification.”* The data is **not** partitioned on disk
beforehand — it is split across clients in memory at run time. An input weight
file is **always** supplied for the Shared-Learning warm-start (with a graceful
fallback to ImageNet init if it is missing or incompatible).

---

## Install

```bash
pip install -r requirements.txt
```

Python 3.9–3.11. On Apple Silicon install `tensorflow-macos` (and optionally
`tensorflow-metal`) instead of `tensorflow`.

---

## Run

Edit the **CONFIG block** at the top of `kmnetv2_fsl.py` (paths, `K`, seeds,
hyperparameters), then:

```bash
python kmnetv2_fsl.py
```

Every CONFIG value can also be overridden on the command line, so the same file
serves all four datasets without editing:

```bash
# Chaoyang (4 classes, K=4, 3 seeds), warm-started from the IDC checkpoint
python kmnetv2_fsl.py \
    --train-dir /data/chaoyang/train --test-dir /data/chaoyang/test \
    --num-clients 4 --seeds 0 1 2 \
    --init-weights idc_theta.pkl --output-weights chaoyang_theta.pkl
```

`python kmnetv2_fsl.py --help` lists the override flags.

### Outputs

- `OUTPUT_WEIGHTS_PATH` — the representative (median-seed) global weights `θ*`,
  in the same `{weights, accuracy, class, seed, class_names}` pickle format the
  loader expects, so it can warm-start the next dataset.
- `OUTPUT_DIR/` — `classification_report.txt`, `confusion_matrix.png`,
  `roc_curve.png`, `learning_curves.png`, and `results_summary.json`
  (per-seed accuracy/AUC/rounds + across-seed mean ± std with 95% CI).

---

## What the pipeline does (mapped to the paper)

1. **In-memory non-IID partition** (Sec. 4.1). Each dataset’s *training pool* is
   split across `K` clients with per-class proportions from a symmetric
   Dirichlet(`α = 0.5`); the partition is fixed by **seed 42** and reused across
   runs, and every client holds out **10%** locally for validation. The test set
   stays whole for final evaluation.
2. **Cross-dataset Shared-Learning warm-start** (Sec. 4.3.2, Algorithm 1,
   Fig. 2). Feature-extraction layers are copied where shapes match; the KAN
   output layer (base `β`, spline `σ`) is reconciled to the target label space
   through a class map `π` under three regimes — **copy** (`Cs = Ct`), **slice**
   (`Cs > Ct`, keep the first `Ct` or a chosen subset), **expand** (`Cs < Ct`,
   new classes keep their init). Output tensors are located *by shape* (σ = last
   3-D tensor; β = the preceding 2-D tensor with matching class dimension), so
   layer ordering can’t break the transfer.
3. **KMNetV2** (Sec. 4.3.3, Table 3). Frozen ImageNet MobileNetV2 → global
   average pool → Dense(128) + LayerNorm → KAN(128→64) → Dropout(0.1) →
   KAN(64→C) → softmax. Only the head trains (~0.24M params).
4. **FedAvg** (Sec. 4.3.1, Eq. 1). Each round: broadcast global weights, every
   client trains `E` local epochs, the server aggregates by
   `w^(t+1) = Σ_k (n_k/n) w_k^(t)`. Early stopping (patience 3) on the **mean
   per-client validation accuracy**; the highest-validation round is kept as
   `θ*`.
5. **Multi-seed statistics** (Sec. 5 evaluation protocol). Test accuracy is
   reported as **mean ± std over seeds** with a 95% CI, alongside Macro-AUC.
6. **Median-seed (“representative”) evaluation.** The seed whose test accuracy is
   the median is the reported run — its classification report, confusion matrix,
   ROC/Macro-AUC, learning curves, and a bootstrap accuracy CI are produced.
7. **Hand-off.** `θ*` is saved and can warm-start the next dataset, closing the
   loop in Fig. 1.

---

## Per-dataset settings (from the paper)

Set these per dataset (CONFIG block or CLI). `K` and the seed count are the main
things that change; everything else can stay at the defaults.

| Dataset | Classes (abbrev.) | `NUM_CLIENTS` (K) | `SEEDS` |
|---|---|---|---|
| PatchCamelyon (PCamV1) | 2 — NM, PM | 10 | 3 (`0 1 2`) |
| Breast Histopathology (IDC) | 2 — Non-IDC, IDC | 5 | 3 (`0 1 2`) |
| Chaoyang | 4 — N, SL, AC, AD | 4 | 3 (`0 1 2`) |
| PH-Neg | 3 — ET, MF, PV | 3 | 5 (`0 1 2 3 4`) |

PH-Neg uses 5 seeds because its small size (300 images) makes it more sensitive
to initialisation. `NUM_CLASSES` is auto-detected from the class subfolders.

The cross-dataset chain (Fig. 1) is run by pointing each dataset’s
`--init-weights` at the previous dataset’s saved `θ*`.

---

## Hyperparameters (Table 4)

These are the CONFIG defaults:

| Setting | Value | CONFIG variable |
|---|---|---|
| Input size | 224 × 224 × 3 | `IMG_SIZE` |
| Projection units `d_p` | 128 | `PROJ_UNITS` |
| KAN hidden units | 64 | `KAN_UNITS` |
| KAN grid size `G` | 5 | `GRID_SIZE` |
| KAN spline order `p` | 3 (cubic) | `SPLINE_ORDER` |
| KAN grid range | [−2, 2] | `GRID_RANGE` |
| Dropout | 0.1 | `DROPOUT_RATE` |
| L2 regularisation | 1e-4 | `L2_REG` |
| Optimiser | Adam | — |
| Learning rate | 5e-4 | `LEARNING_RATE` |
| Loss | categorical cross-entropy | — |
| Batch size | 32 | `BATCH_SIZE` |
| Aggregation | FedAvg, `n_k/n` | `AGGREGATION="samples"` |
| Max communication rounds | 500 | `MAX_ROUNDS` |
| Early-stopping patience | 3 | `PATIENCE` |
| Local epochs `E` | 3 | `LOCAL_EPOCHS` |
| Augmentation | rot ±20°, shift 10%, zoom 20%, h-flip | `AUG_*` |
| Init | ImageNet backbone + SL transfer | `INIT_WEIGHTS_PATH` |

---

## Reproducibility

- The partition is fixed by `PARTITION_SEED = 42` and reused across all seeds and
  methods, so differences reflect the algorithm, not the split. Each model run is
  separately seeded (`SEEDS`).
- The reported number is the **across-seed mean ± std with a 95% CI**; the
  representative run is the **median-accuracy seed** (not best or worst), which
  keeps the reported behaviour from being driven by a lucky/unlucky init.
- Pin exact versions before submission: `pip freeze > requirements.lock.txt`.

### Defaults follow the paper, not the original notebook

A few values in the original exploratory notebook differ from the paper’s
Table 4 / Section 4. This file uses the **paper** values; flip the CONFIG
variable if you need to reproduce the older notebook runs exactly.

| Setting | Paper (default here) | Original notebook |
|---|---|---|
| `LEARNING_RATE` | 5e-4 | 5e-3 |
| `LOCAL_EPOCHS` | 3 | 10 |
| `BATCH_SIZE` | 32 | 16 |
| Augmentation | rot 20°, zoom 0.20 | rot 15°, zoom 0.15 |
| `AGGREGATION` | `samples` (`n_k/n`, Eq. 1) | `uniform` (1/K) |
| `SELECTION` | `val` (mean per-client val acc) | `test` (test-set accuracy) |

`SELECTION="val"` matches the paper’s checkpoint criterion and avoids selecting
on the test set; `"test"` is available only for back-compatibility.
