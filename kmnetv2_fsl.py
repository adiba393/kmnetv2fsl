#!/usr/bin/env python3
# =============================================================================
# KMNetV2-FSL  --  single-file, end-to-end federated histopathology pipeline
# =============================================================================
# Paper: "KMNetV2-FSL: An Efficient Federated Learning Framework with
#         Cross-Dataset Shared Learning for Privacy-Preserving Histopathological
#         Image Classification" (Tahsin et al.).
#
# WHAT THIS ONE FILE DOES, IN ORDER (one command, start to finish):
#   1. In-memory non-IID partition of the TRAINING directory across K clients
#      (symmetric Dirichlet, alpha = 0.5, fixed seed 42). The data is NOT
#      partitioned on disk beforehand -- it is split here at run time. The test
#      set stays whole/centralised for final evaluation. (Paper Sec. 4.1)
#   2. Cross-dataset Shared-Learning warm-start from an INPUT weight file via
#      copy / slice / expand class alignment (Algorithm 1, Fig. 2). Always
#      attempted; falls back to ImageNet init with a status flag if the file is
#      missing or incompatible.
#   3. KMNetV2 = frozen MobileNetV2 backbone + 2-layer B-spline KAN head
#      (Sec. 4.3.3, Table 3). Only the head trains (~0.24M params).
#   4. FedAvg training across K clients with E local epochs/round, sample-
#      weighted aggregation w^(t+1) = sum_k (n_k/n) w_k^(t)  (Eq. 1), early
#      stopping on the mean per-client VALIDATION accuracy (Sec. 4.3, Table 4).
#   5. Multiple seeds -> mean +/- std test accuracy with 95% CI and Macro-AUC.
#   6. Median-seed ("representative") evaluation: classification report,
#      confusion matrix, ROC + Macro-AUC, learning curves, bootstrap CI.
#   7. Saves the representative global weights theta* to an OUTPUT weight file,
#      which can warm-start the NEXT dataset (close the loop, Fig. 1).
#
# HOW TO RUN:
#   - Edit the CONFIG block below (paths, K, seeds, hyperparameters), then:
#         python kmnetv2_fsl.py
#   - Or override any CONFIG value on the command line, e.g.:
#         python kmnetv2_fsl.py --train-dir /data/chaoyang/train \
#             --test-dir /data/chaoyang/test --num-clients 4 --seeds 0 1 2 \
#             --init-weights pretrained_idc.pkl --output-weights chaoyang_theta.pkl
#
# See README.md for the per-dataset settings taken from the paper.
# =============================================================================

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
from glob import glob
from pathlib import Path

import numpy as np

# NOTE: TensorFlow / Keras / pandas / sklearn / scipy / matplotlib are imported
# LAZILY inside the functions that need them, so `--help` and the pure
# partition/transfer/stats helpers work even before those heavy libs load.

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# #############################################################################
# CONFIG  --  edit these, or override any of them with the matching CLI flag.
# Defaults follow the PAPER (Table 4 + Section 4). Where the original notebook
# differed, the difference is noted in a comment so you can switch back.
# #############################################################################

# ---- Data (one general config; change these per dataset you run) ------------
TRAIN_DIR  = "data/train"   # ImageFolder: one subfolder per class. Split here.
TEST_DIR   = "data/test"    # ImageFolder: held-out test set (stays centralised).
IMG_SIZE   = 224            # network input is IMG_SIZE x IMG_SIZE x 3 (Table 4)
BATCH_SIZE = 32             # Table 4 (note: original notebook used 16)

# ---- Federated partition (in-memory, non-IID) ------------------------------
NUM_CLIENTS    = 3          # K. Paper: PCamV1=10, IDC=5, Chaoyang=4, PH-Neg=3
DIRICHLET_ALPHA = 0.5       # symmetric Dirichlet label-skew (Sec. 4.1, fixed)
PARTITION_SEED  = 42        # partition is fixed by seed 42 and reused (Sec. 4.1)
VAL_SPLIT       = 0.10      # each client holds out 10% locally for validation
MIN_PER_CLIENT  = 1         # keep every client shard non-empty (re-draw guard)

# ---- Random seeds for the model/training runs ------------------------------
# Paper reports mean +/- std over seeds; the median-accuracy seed is the
# representative run. Use 3 seeds for PCamV1/IDC/Chaoyang, 5 for PH-Neg.
SEEDS = [0, 1, 2, 3, 4]

# ---- Cross-dataset Shared-Learning warm-start (ALWAYS provide an input file)-
INIT_WEIGHTS_PATH  = "input_weights.pkl"   # source theta* from a prior dataset
OUTPUT_WEIGHTS_PATH = "kmnetv2_theta_star.pkl"  # representative theta* to save
RETAINED_CLASSES = None     # slice regime (Cs>Ct): optional list of source class
                            # indices to keep; None -> keep the first Ct (default)

# ---- KMNetV2 architecture (Table 3 / Table 4) ------------------------------
PROJ_UNITS   = 128          # Dense projection width d_p before the KAN head
KAN_UNITS    = 64           # hidden KAN width
GRID_SIZE    = 5            # B-spline grid size G   (basis count K = G + order)
SPLINE_ORDER = 3            # B-spline order p (cubic)
GRID_RANGE   = (-2.0, 2.0)  # fixed spline grid range
DROPOUT_RATE = 0.1
L2_REG       = 1e-4
FREEZE_BACKBONE = True      # only the head trains (~0.24M params)

# ---- Optimisation / FedAvg (Table 4) ---------------------------------------
LEARNING_RATE = 5e-4        # Table 4 (note: original notebook used 5e-3)
LOCAL_EPOCHS  = 3           # E local epochs per client per round (Table 4;
                            #   note: original notebook used 10)
MAX_ROUNDS    = 500         # max communication rounds
PATIENCE      = 3           # early-stopping patience (rounds without improvement)
AGGREGATION   = "samples"   # "samples" -> n_k/n weighting (Eq. 1, paper);
                            #   "uniform" -> 1/K (original notebook)
SELECTION     = "val"       # checkpoint/early-stop criterion (paper = "val":
                            #   mean per-client validation accuracy). "test"
                            #   would select on the test set (not recommended).

# ---- On-the-fly augmentation (training only; Sec. 4.2.2) -------------------
AUG_ROTATION   = 20         # +/- degrees (paper; notebook used 15)
AUG_WIDTH_SHIFT = 0.10
AUG_HEIGHT_SHIFT = 0.10
AUG_ZOOM       = 0.20       # paper (notebook used 0.15)
AUG_HFLIP      = True

# ---- Evaluation / outputs ---------------------------------------------------
OUTPUT_DIR      = "kmnetv2_outputs"   # figures + summary json go here
BOOTSTRAP_ITERS = 10000     # bootstrap resamples for the accuracy CI
CI_ALPHA        = 0.05      # 95% confidence interval
SAVE_FIGURES    = True
FIGURE_DPI      = 150
VERBOSE_ROUNDS  = True      # print per-round training progress


# #############################################################################
# Utilities
# #############################################################################
def set_seed(seed: int) -> None:
    """Seed python / numpy / tensorflow for a reproducible run."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except ImportError:
        pass


def list_class_dirs(root: str):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


# #############################################################################
# 1. In-memory non-IID Dirichlet partition  (no folders written to disk)
# #############################################################################
def dirichlet_partition(train_dir, num_clients, alpha, seed,
                        min_per_client=1, max_redraws=1000):
    """Split TRAIN_DIR across clients with a symmetric Dirichlet(alpha) draw.

    Per-class proportions over clients are drawn independently (label-distribution
    skew, the standard non-IID protocol). Returns, per client, a list of
    (absolute_path, class_name) pairs -- nothing is written to disk.

    Returns
    -------
    clients : list[list[tuple[str, str]]]   (one (path, label) list per client)
    counts  : np.ndarray (num_clients, num_classes)
    class_names : list[str]
    """
    rng = np.random.default_rng(seed)
    class_names = list_class_dirs(train_dir)
    if not class_names:
        raise ValueError(f"No class subfolders in '{train_dir}'.")

    files_by_class = {}
    for c in class_names:
        cdir = os.path.join(train_dir, c)
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith(IMG_EXTS))
        rng.shuffle(files)
        files_by_class[c] = files

    num_classes = len(class_names)

    def draw():
        assign = {}
        for c in class_names:
            n = len(files_by_class[c])
            if n == 0:
                assign[c] = np.array([], dtype=int)
                continue
            props = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(props) * n).astype(int)
            cuts[-1] = n
            who = np.zeros(n, dtype=int)
            start = 0
            for i in range(num_clients):
                who[start:cuts[i]] = i
                start = cuts[i]
            assign[c] = who
        return assign

    assign = None
    counts = None
    for _ in range(max_redraws):
        assign = draw()
        counts = np.zeros((num_clients, num_classes), dtype=int)
        for ci, c in enumerate(class_names):
            for i in range(num_clients):
                counts[i, ci] = int(np.sum(assign[c] == i))
        if counts.sum(axis=1).min() >= min_per_client:
            break
    else:
        print(f"[WARN] min_per_client={min_per_client} not met after "
              f"{max_redraws} draws; using last draw.")

    clients = [[] for _ in range(num_clients)]
    for c in class_names:
        who = assign[c]
        for f, i in zip(files_by_class[c], who):
            clients[i].append((os.path.abspath(os.path.join(train_dir, c, f)), c))
    return clients, counts, class_names


def print_partition_table(counts, class_names):
    colw = max(8, max(len(c) for c in class_names) + 1)
    header = "client".ljust(8) + "".join(c.rjust(colw) for c in class_names) + "total".rjust(colw)
    print(f"Non-IID partition (alpha={DIRICHLET_ALPHA}, seed={PARTITION_SEED}, K={counts.shape[0]})")
    print("-" * len(header)); print(header); print("-" * len(header))
    for i in range(counts.shape[0]):
        row = f"client_{i}".ljust(8)
        row += "".join(str(int(counts[i, j])).rjust(colw) for j in range(len(class_names)))
        row += str(int(counts[i].sum())).rjust(colw)
        print(row)
    print("-" * len(header))


# #############################################################################
# 2. Cross-dataset Shared-Learning transfer (Algorithm 1; copy/slice/expand)
# #############################################################################
def align_transfer(src_weights, tgt_weights, retained=None):
    """Align source weights onto the target model's weight list (Algorithm 1).

    Pure (NumPy) so it is independent of the framework: it operates on the lists
    returned by `model.get_weights()`. Output-layer tensors (KAN base beta and
    spline sigma) are located BY SHAPE -- sigma = the last 3-D tensor, beta = the
    nearest preceding 2-D tensor whose class dimension matches sigma -- which
    avoids layer-ordering mismatches. The class map pi reconciles differing class
    counts via copy (Cs=Ct), slice (Cs>Ct), or expand (Cs<Ct).

    Returns (new_weights, info) where info has ok/regime/Cs/Ct/reason.
    """
    if len(src_weights) != len(tgt_weights):
        return tgt_weights, {"ok": False, "reason": "weight-count mismatch"}

    # Locate sigma (last 3-D tensor) and beta (preceding 2-D with matching class dim).
    sigma = next((i for i in range(len(tgt_weights) - 1, -1, -1)
                  if np.ndim(tgt_weights[i]) == 3), None)
    if sigma is None:
        return tgt_weights, {"ok": False, "reason": "output spline tensor not found"}
    Ct = tgt_weights[sigma].shape[1]
    beta = next((i for i in range(sigma - 1, -1, -1)
                 if np.ndim(tgt_weights[i]) == 2 and tgt_weights[i].shape[1] == Ct), None)
    if beta is None:
        return tgt_weights, {"ok": False, "reason": "output base tensor not found"}
    if np.ndim(src_weights[sigma]) != 3 or np.ndim(src_weights[beta]) != 2:
        return tgt_weights, {"ok": False, "reason": "source output tensors mismatch"}

    Cs = src_weights[sigma].shape[1]
    if src_weights[sigma].shape[1] != src_weights[beta].shape[1]:
        return tgt_weights, {"ok": False, "reason": "source class dims disagree"}

    # Build target-to-source class map pi: {1..Ct} -> {1..Cs} U {None}
    pi = [j if j < min(Cs, Ct) else None for j in range(Ct)]   # copy / shared
    if Cs > Ct and retained is not None:                       # slice: retained subset
        pi = [retained[j] if j < len(retained) else None for j in range(Ct)]
    regime = "copy" if Cs == Ct else ("slice" if Cs > Ct else "expand")

    new = []
    for i in range(len(tgt_weights)):
        if i == beta:
            w = np.array(tgt_weights[i]).copy()
            for j, s in enumerate(pi):
                if s is not None:
                    w[:, j] = src_weights[i][:, s]
            new.append(w)
        elif i == sigma:
            w = np.array(tgt_weights[i]).copy()
            for j, s in enumerate(pi):
                if s is not None:
                    w[:, j, :] = src_weights[i][:, s, :]
            new.append(w)
        elif np.shape(src_weights[i]) == np.shape(tgt_weights[i]):
            new.append(src_weights[i])            # transfer feature-extraction layer
        else:
            new.append(tgt_weights[i])            # otherwise keep default init
    return new, {"ok": True, "regime": regime, "Cs": int(Cs), "Ct": int(Ct)}


def shared_learning_transfer(path, global_model, local_model, retained=None):
    """Load a source pickle and warm-start both models (Algorithm 1 wrapper).

    Degrades gracefully (returns False, keeps ImageNet init) if the file is
    missing or incompatible, reporting a status flag rather than raising.
    """
    if not path or not Path(path).exists():
        print(f"[SL] input weight file '{path}' not found -> ImageNet init only.")
        return False
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        src = data["weights"] if isinstance(data, dict) and "weights" in data else data
    except Exception as e:
        print(f"[SL] could not read '{path}' ({e}) -> ImageNet init only.")
        return False

    new_weights, info = align_transfer(src, global_model.get_weights(), retained=retained)
    if not info["ok"]:
        print(f"[SL] transfer skipped ({info['reason']}) -> ImageNet init only.")
        return False
    global_model.set_weights(new_weights)
    local_model.set_weights(global_model.get_weights())
    print(f"[SL] warm-started from '{path}': regime={info['regime']} "
          f"(Cs={info['Cs']} -> Ct={info['Ct']}).")
    return True


# #############################################################################
# 3. KMNetV2 model: frozen MobileNetV2 backbone + 2-layer B-spline KAN head
# #############################################################################
def _kan_layer_class():
    """Define and return the KANLinear layer class (lazy TF import)."""
    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import Layer

    class KANLinear(Layer):
        """B-spline Kolmogorov-Arnold layer: per-edge spline + residual SiLU."""

        def __init__(self, in_features, out_features, grid_size=5, spline_order=3,
                     grid_range=(-2.0, 2.0), kernel_regularizer=None, **kwargs):
            super().__init__(**kwargs)
            self.in_features = in_features
            self.out_features = out_features
            self.grid_size = grid_size
            self.spline_order = spline_order
            self.grid_range = grid_range
            self.kernel_regularizer = regularizers.get(kernel_regularizer)
            self.k = spline_order + grid_size  # basis functions per edge (K = G + p)
            h = (grid_range[1] - grid_range[0]) / grid_size
            grid_pts = tf.linspace(grid_range[0] - spline_order * h,
                                   grid_range[1] + spline_order * h,
                                   grid_size + 2 * spline_order + 1)
            self.grid = tf.Variable(tf.tile(grid_pts[tf.newaxis, :], [in_features, 1]),
                                    trainable=False, dtype=tf.float32, name="grid")

        def build(self, input_shape):
            self.base_weight = self.add_weight(
                name="base_weight", shape=(self.in_features, self.out_features),
                initializer="glorot_uniform", regularizer=self.kernel_regularizer, trainable=True)
            self.spline_weight = self.add_weight(
                name="spline_weight", shape=(self.in_features, self.out_features, self.k),
                initializer="zeros", regularizer=self.kernel_regularizer, trainable=True)
            super().build(input_shape)

        def b_splines(self, x):
            x = tf.expand_dims(x, -1)
            g = self.grid[tf.newaxis, :, :]
            bases = tf.cast((x >= g[:, :, :-1]) & (x < g[:, :, 1:]), tf.float32)
            for o in range(1, self.spline_order + 1):
                left = (x - g[:, :, :-(o + 1)]) / (g[:, :, o:-1] - g[:, :, :-(o + 1)] + 1e-8)
                right = (g[:, :, o + 1:] - x) / (g[:, :, o + 1:] - g[:, :, 1:-o] + 1e-8)
                bases = left * bases[:, :, :-1] + right * bases[:, :, 1:]
            return bases

        def call(self, x):
            base_out = tf.matmul(tf.nn.silu(x), self.base_weight)
            spline_out = tf.einsum("bik,iok->bo", self.b_splines(x), self.spline_weight)
            return base_out + spline_out

        def get_config(self):
            cfg = super().get_config()
            cfg.update(dict(in_features=self.in_features, out_features=self.out_features,
                            grid_size=self.grid_size, spline_order=self.spline_order,
                            grid_range=self.grid_range,
                            kernel_regularizer=regularizers.serialize(self.kernel_regularizer)))
            return cfg

    return KANLinear


def build_model(num_classes):
    """Build KMNetV2 (frozen MobileNetV2 + projection + LN + 2 KAN layers)."""
    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import (Dense, Dropout, GlobalAveragePooling2D,
                                          LayerNormalization)
    from tensorflow.keras.models import Model

    KANLinear = _kan_layer_class()
    input_shape = (IMG_SIZE, IMG_SIZE, 3)
    base = MobileNetV2(include_top=False, input_shape=input_shape, weights="imagenet")
    base.trainable = not FREEZE_BACKBONE  # frozen keeps BN in inference mode

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(PROJ_UNITS, activation=None, kernel_regularizer=regularizers.l2(L2_REG))(x)
    x = LayerNormalization()(x)  # keeps features in the splines' active interval
    x = KANLinear(PROJ_UNITS, KAN_UNITS, GRID_SIZE, SPLINE_ORDER, GRID_RANGE,
                  kernel_regularizer=regularizers.l2(L2_REG), name="kan1")(x)
    x = Dropout(DROPOUT_RATE)(x)
    logits = KANLinear(KAN_UNITS, num_classes, GRID_SIZE, SPLINE_ORDER, GRID_RANGE,
                       kernel_regularizer=regularizers.l2(L2_REG), name="kan_out")(x)
    out = tf.keras.layers.Softmax()(logits)
    return Model(inputs=base.input, outputs=out)


def make_optimizer():
    from tensorflow.keras.optimizers import Adam
    return Adam(learning_rate=LEARNING_RATE)


# #############################################################################
# FedAvg aggregation primitives
# #############################################################################
def scale_weights(weights, scalar):
    return [scalar * w for w in weights]


def sum_weights(scaled_list):
    import tensorflow as tf
    return [tf.math.reduce_sum(t, axis=0) for t in zip(*scaled_list)]


# #############################################################################
# 4. Data loaders (in-memory shards -> per-client train/val + central test)
# #############################################################################
def make_client_generators(client_items, class_names, seed):
    """Build (train_gen, val_gen, n_train) for one client from its (path,label) list.

    Uses two generators sharing the same validation_split so the 10% holdout is
    identical, but only the training subset is augmented (val is rescale-only,
    per Sec. 4.2.2).
    """
    import pandas as pd
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    df = pd.DataFrame(client_items, columns=["filename", "class"])
    df = df.sample(frac=1.0, random_state=PARTITION_SEED).reset_index(drop=True)

    aug = ImageDataGenerator(
        rescale=1.0 / 255, validation_split=VAL_SPLIT,
        rotation_range=AUG_ROTATION, width_shift_range=AUG_WIDTH_SHIFT,
        height_shift_range=AUG_HEIGHT_SHIFT, zoom_range=AUG_ZOOM,
        horizontal_flip=AUG_HFLIP, fill_mode="nearest")
    plain = ImageDataGenerator(rescale=1.0 / 255, validation_split=VAL_SPLIT)

    common = dict(dataframe=df, x_col="filename", y_col="class",
                  target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
                  class_mode="categorical", classes=class_names)
    train_gen = aug.flow_from_dataframe(subset="training", shuffle=True, seed=seed, **common)
    val_gen = plain.flow_from_dataframe(subset="validation", shuffle=False, **common)
    return train_gen, val_gen, train_gen.samples


def make_test_generator(class_names):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    return ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        directory=TEST_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode="categorical", classes=class_names, shuffle=False)


# #############################################################################
# 5. One federated run for a single seed
# #############################################################################
def run_one_seed(seed, clients, class_names, test_gen, num_classes):
    """FedAvg training for one seed. Returns theta*, history, test predictions."""
    import copy
    set_seed(seed)

    # Build per-client generators once (partition fixed by seed 42).
    client_train, client_val, client_n = [], [], []
    for items in clients:
        tg, vg, n = make_client_generators(items, class_names, seed)
        client_train.append(tg); client_val.append(vg); client_n.append(n)
    client_n = np.asarray(client_n, dtype=float)

    if AGGREGATION == "samples":
        agg_w = (client_n / client_n.sum()).tolist()          # n_k / n  (Eq. 1)
    else:
        agg_w = [1.0 / len(clients)] * len(clients)            # uniform 1/K

    g_model = build_model(num_classes)
    l_model = build_model(num_classes)
    g_model.compile(optimizer=make_optimizer(), loss="categorical_crossentropy", metrics=["accuracy"])
    l_model.compile(optimizer=make_optimizer(), loss="categorical_crossentropy", metrics=["accuracy"])

    # Shared-Learning warm-start (always attempted; graceful fallback).
    shared_learning_transfer(INIT_WEIGHTS_PATH, g_model, l_model, retained=RETAINED_CLASSES)

    best_crit, best_w, best_round, no_imp = -1.0, None, 0, 0
    hist = {"val_acc": [], "test_acc": [], "test_loss": []}

    for r in range(MAX_ROUNDS):
        scaled = []
        for c in range(len(clients)):
            l_model.set_weights(g_model.get_weights())
            l_model.fit(client_train[c], epochs=LOCAL_EPOCHS, verbose=0)
            scaled.append(scale_weights(l_model.get_weights(), agg_w[c]))
        g_model.set_weights(sum_weights(scaled))               # FedAvg aggregate

        # Checkpoint criterion: mean per-client validation accuracy (paper).
        if SELECTION == "val":
            vaccs = [g_model.evaluate(vg, verbose=0)[1] for vg in client_val]
            crit = float(np.mean(vaccs)) * 100
        else:
            crit = g_model.evaluate(test_gen, verbose=0)[1] * 100

        tl, ta = g_model.evaluate(test_gen, verbose=0)         # tracked for curves
        hist["val_acc"].append(crit)
        hist["test_acc"].append(ta * 100)
        hist["test_loss"].append(float(tl))
        if VERBOSE_ROUNDS:
            print(f"[seed {seed}] round {r + 1:>3}  val={crit:5.2f}%  test={ta * 100:5.2f}%")

        if crit > best_crit:
            best_crit, best_w, best_round, no_imp = crit, copy.deepcopy(g_model.get_weights()), r + 1, 0
        else:
            no_imp += 1
        if no_imp >= PATIENCE:
            if VERBOSE_ROUNDS:
                print(f"[seed {seed}] early stop @ round {r + 1} (best round {best_round})")
            break

    g_model.set_weights(best_w)
    probs = np.asarray(g_model.predict(test_gen, verbose=0))
    y_true = np.asarray(test_gen.classes)
    test_acc = float((probs.argmax(1) == y_true).mean() * 100)
    return {"seed": seed, "weights": best_w, "best_round": best_round,
            "hist": hist, "probs": probs, "y_true": y_true,
            "test_acc": test_acc, "class_names": class_names, "num_classes": num_classes}


# #############################################################################
# 6. Statistics + median-seed evaluation
# #############################################################################
def mean_std_ci(values, ci_alpha=0.05):
    from scipy import stats
    a = np.asarray(values, float); n = len(a); mean = float(a.mean())
    if n < 2:
        return dict(n=n, mean=mean, std=0.0, ci_low=mean, ci_high=mean,
                    min=mean, max=mean, median=mean)
    std = float(a.std(ddof=1)); sem = std / np.sqrt(n)
    m = float(stats.t.ppf(1 - ci_alpha / 2, df=n - 1)) * sem
    return dict(n=n, mean=mean, std=std, ci_low=mean - m, ci_high=mean + m,
                min=float(a.min()), max=float(a.max()), median=float(np.median(a)))


def bootstrap_acc_ci(y_true, y_pred, n_boot=10000, seed=0, ci_alpha=0.05):
    rng = np.random.default_rng(seed)
    correct = (np.asarray(y_true) == np.asarray(y_pred)).astype(float); n = len(correct)
    boots = np.array([correct[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [100 * ci_alpha / 2, 100 * (1 - ci_alpha / 2)])
    return float(correct.mean()), float(lo), float(hi)


def macro_auc(probs, y_true, num_classes):
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import label_binarize
    yb = label_binarize(y_true, classes=list(range(num_classes)))
    try:
        return float(roc_auc_score(yb, probs, average="macro", multi_class="ovr"))
    except ValueError:
        return float("nan")


def median_seed_index(test_accs):
    """Representative run = the median-accuracy seed (argsort middle)."""
    a = np.asarray(test_accs, float)
    return int(np.argsort(a)[len(a) // 2])


def save_figures(rep, out_dir):
    """Confusion matrix, ROC, and learning curves for the representative seed."""
    if not SAVE_FIGURES:
        return {}
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, roc_curve, auc
        from sklearn.preprocessing import label_binarize
    except Exception as e:
        print(f"[fig] skipped ({e}).")
        return {}

    y_true, probs = rep["y_true"], rep["probs"]
    y_pred = probs.argmax(1); names = rep["class_names"]; C = rep["num_classes"]
    paths = {}

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(names))
    ax.set_xticks(ticks); ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_yticks(ticks); ax.set_yticklabels(names)
    th = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(len(cm)):
        for j in range(len(cm[i])):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > th else "black")
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    ax.set_title(f"Confusion Matrix (seed {rep['seed']}, acc {rep['test_acc']:.2f}%)")
    fig.tight_layout(); p = str(Path(out_dir) / "confusion_matrix.png")
    fig.savefig(p, dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig); paths["confusion_matrix"] = p

    yb = label_binarize(y_true, classes=list(range(C)))
    fig = plt.figure(figsize=(8, 6))
    for i, name in enumerate(names):
        fpr, tpr, _ = roc_curve(yb[:, i], probs[:, i])
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC (One-vs-Rest, seed {rep['seed']})"); plt.legend(loc="lower right"); plt.grid(alpha=0.3)
    fig.tight_layout(); p = str(Path(out_dir) / "roc_curve.png")
    fig.savefig(p, dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig); paths["roc_curve"] = p

    h = rep["hist"]; rounds = range(1, len(h["test_acc"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(rounds, h["val_acc"], marker="o", ms=4, label="Val (criterion)")
    axes[0].plot(rounds, h["test_acc"], marker="^", ms=4, ls="--", label="Test")
    axes[0].set_title(f"Accuracy / round (seed {rep['seed']})")
    axes[0].set_xlabel("Communication Round"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(rounds, h["test_loss"], marker="^", ms=4, color="#dc2626", label="Test Loss")
    axes[1].set_title("Test loss / round"); axes[1].set_xlabel("Communication Round")
    axes[1].set_ylabel("Loss"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout(); p = str(Path(out_dir) / "learning_curves.png")
    fig.savefig(p, dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig); paths["learning_curves"] = p
    return paths


def evaluate(results, out_dir):
    """Across-seed statistics + median-seed report; returns summary + rep run."""
    from sklearn.metrics import classification_report

    test_accs = [r["test_acc"] for r in results]
    aucs = [macro_auc(r["probs"], r["y_true"], r["num_classes"]) for r in results]
    rounds = [r["best_round"] for r in results]

    print("\n" + "=" * 70)
    print(f"{'seed':>6} {'test_acc(%)':>12} {'macro_AUC':>11} {'rounds':>8}")
    for r, a, au, rd in zip(results, test_accs, aucs, rounds):
        print(f"{r['seed']:>6} {a:>12.2f} {au:>11.4f} {rd:>8d}")
    acc_s = mean_std_ci(test_accs, CI_ALPHA)
    auc_s = mean_std_ci([a for a in aucs if not np.isnan(a)], CI_ALPHA)
    print("-" * 70)
    print(f"Accuracy  : {acc_s['mean']:.2f} +/- {acc_s['std']:.2f} %   "
          f"95% CI [{acc_s['ci_low']:.2f}, {acc_s['ci_high']:.2f}]  median {acc_s['median']:.2f}")
    print(f"Macro-AUC : {auc_s['mean']:.4f} +/- {auc_s['std']:.4f}")
    print(f"Report in paper as:  {acc_s['mean']:.1f} +/- {acc_s['std']:.1f} %")

    # Representative (median) seed -> full report + figures
    idx = median_seed_index(test_accs)
    rep = results[idx]
    yb_pred = rep["probs"].argmax(1)
    print("\n" + "=" * 70)
    print(f"Representative (median) seed: {rep['seed']}  "
          f"test acc {rep['test_acc']:.2f}%  rounds {rep['best_round']}")
    report_txt = classification_report(rep["y_true"], yb_pred,
                                       target_names=rep["class_names"], digits=4)
    print(report_txt)
    acc_b, lo, hi = bootstrap_acc_ci(rep["y_true"], yb_pred, BOOTSTRAP_ITERS, 0, CI_ALPHA)
    rep_auc = macro_auc(rep["probs"], rep["y_true"], rep["num_classes"])
    print(f"Bootstrap accuracy : {acc_b * 100:.2f}%  95% CI [{lo * 100:.2f}, {hi * 100:.2f}]")
    print(f"Macro-AUC          : {rep_auc:.4f}")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "classification_report.txt").write_text(report_txt)
    figs = save_figures(rep, out_dir)

    summary = {
        "per_seed": [{"seed": r["seed"], "test_acc": a, "macro_auc": au, "rounds": rd}
                     for r, a, au, rd in zip(results, test_accs, aucs, rounds)],
        "accuracy_mean_std_ci": acc_s,
        "macro_auc_mean_std": auc_s,
        "representative_seed": rep["seed"],
        "representative_test_acc": rep["test_acc"],
        "representative_bootstrap_ci": [acc_b, lo, hi],
        "representative_macro_auc": rep_auc,
        "figures": figs,
    }
    with open(Path(out_dir) / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    return summary, rep


# #############################################################################
# Orchestration
# #############################################################################
def apply_cli_overrides():
    """Let any CONFIG constant be overridden from the command line."""
    p = argparse.ArgumentParser(
        description="KMNetV2-FSL end-to-end (edit the CONFIG block, or override here).")
    p.add_argument("--train-dir"); p.add_argument("--test-dir")
    p.add_argument("--num-clients", type=int); p.add_argument("--alpha", type=float)
    p.add_argument("--partition-seed", type=int)
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--init-weights"); p.add_argument("--output-weights")
    p.add_argument("--local-epochs", type=int); p.add_argument("--rounds", type=int)
    p.add_argument("--patience", type=int); p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float); p.add_argument("--aggregation", choices=["samples", "uniform"])
    p.add_argument("--selection", choices=["val", "test"])
    p.add_argument("--output-dir"); p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    g = globals()
    for flag, name in [("train_dir", "TRAIN_DIR"), ("test_dir", "TEST_DIR"),
                       ("num_clients", "NUM_CLIENTS"), ("alpha", "DIRICHLET_ALPHA"),
                       ("partition_seed", "PARTITION_SEED"), ("seeds", "SEEDS"),
                       ("init_weights", "INIT_WEIGHTS_PATH"), ("output_weights", "OUTPUT_WEIGHTS_PATH"),
                       ("local_epochs", "LOCAL_EPOCHS"), ("rounds", "MAX_ROUNDS"),
                       ("patience", "PATIENCE"), ("batch_size", "BATCH_SIZE"),
                       ("lr", "LEARNING_RATE"), ("aggregation", "AGGREGATION"),
                       ("selection", "SELECTION"), ("output_dir", "OUTPUT_DIR")]:
        val = getattr(a, flag, None)
        if val is not None:
            g[name] = val
    if a.quiet:
        g["VERBOSE_ROUNDS"] = False


def main():
    apply_cli_overrides()

    print("=" * 70)
    print("KMNetV2-FSL  |  one-file federated pipeline")
    print(f"  train_dir   : {TRAIN_DIR}")
    print(f"  test_dir    : {TEST_DIR}")
    print(f"  clients (K) : {NUM_CLIENTS}   alpha={DIRICHLET_ALPHA}  partition_seed={PARTITION_SEED}")
    print(f"  seeds       : {SEEDS}")
    print(f"  warm-start  : {INIT_WEIGHTS_PATH}  ->  saves {OUTPUT_WEIGHTS_PATH}")
    print(f"  FedAvg      : E={LOCAL_EPOCHS}  max_rounds={MAX_ROUNDS}  patience={PATIENCE}  "
          f"agg={AGGREGATION}  select={SELECTION}")
    print(f"  optim       : Adam lr={LEARNING_RATE}  batch={BATCH_SIZE}")
    print("=" * 70)

    # 1) In-memory non-IID partition (fixed by seed 42, reused across seeds).
    clients, counts, class_names = dirichlet_partition(
        TRAIN_DIR, NUM_CLIENTS, DIRICHLET_ALPHA, PARTITION_SEED, MIN_PER_CLIENT)
    num_classes = len(class_names)
    print_partition_table(counts, class_names)
    print(f"Detected {num_classes} classes: {class_names}\n")

    # 2) Central test generator (built once).
    test_gen = make_test_generator(class_names)

    # 3) Multi-seed federated training.
    results = []
    for s in SEEDS:
        print(f"\n----- seed {s} -----")
        results.append(run_one_seed(s, clients, class_names, test_gen, num_classes))

    # 4) Statistics + representative-seed evaluation.
    summary, rep = evaluate(results, OUTPUT_DIR)

    # 5) Save the representative theta* (warm-starts the next dataset).
    with open(OUTPUT_WEIGHTS_PATH, "wb") as f:
        pickle.dump({"weights": rep["weights"], "accuracy": rep["test_acc"],
                     "class": rep["num_classes"], "seed": rep["seed"],
                     "class_names": rep["class_names"]}, f)
    print("\n" + "=" * 70)
    print(f"Saved representative weights theta* -> {OUTPUT_WEIGHTS_PATH}")
    print(f"Outputs (figures + summary)         -> {OUTPUT_DIR}/")
    print("To chain to the next dataset, set INIT_WEIGHTS_PATH to this file and")
    print("change TRAIN_DIR/TEST_DIR, then run again.")
    print("=" * 70)


if __name__ == "__main__":
    main()
