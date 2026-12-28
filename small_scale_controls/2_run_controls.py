#!/usr/bin/env python3
"""
Control experiments for KMNetV2-FSL (IEEE J-BHI manuscript JBHI-05936-2026)

One program for the experiments that the reviewers ask for and that need training. It follows the protocol of
Section III and Table IV of the manuscript and trains every arm of a comparison itself, the reference arms included,
so that all numbers of one table come from the same code.

    python 2_run_controls.py check
        Self-test on synthetic images (a few minutes, no data needed).

    python 2_run_controls.py run --chaoyang DIR --phneg DIR
        The core comparisons (stages clean, columns, optimisers, mlp). Stop and restart as often as you like:
        finished runs are skipped. Writes new_results.zip at the end.

    python 2_run_controls.py run --chaoyang DIR --phneg DIR --idc DIR --pcam DIR --stages all
        Everything, in order of importance. Single stages: --stages alpha,sources

    python 2_run_controls.py report
        Rebuild the summary and new_results.zip from the runs that are finished.

Needs Python 3.9+, TensorFlow 2.10 or later (tested with 2.10, 2.15 and 2.22), NumPy and Pillow; h5py for PCamV1.
"""
import argparse
import csv
import itertools
import json
import math
import os
import platform
import re
import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

# ------------------------------------------------------------------ protocol (Section III, Table IV of the manuscript)
IMG = 224                 # input size
BATCH = 32
LOCAL_EPOCHS = 3
LR, BETA1, BETA2, EPS = 5e-4, 0.9, 0.999, 1e-7      # Adam with the Keras defaults
WEIGHT_DECAY = 1e-4       # l2 penalty on the kernels of the head
DROPOUT = 0.1
PATIENCE = 3              # rounds without a better mean client validation accuracy
MAX_ROUNDS = 500
ALPHA = 0.5               # Dirichlet concentration
PART_SEED = 42            # seed of the client allocation
MIN_CLIENT = 10           # smallest client
VAL_SHARE = 0.10          # validation share of every client
PROJ, KAN_UNITS = 128, 64
GRID, ORDER, GRID_MIN, GRID_MAX = 5, 3, -2.0, 2.0
PROX_GRID = (0.01, 0.1, 1.0)                        # FedProx: mu is chosen from these on validation data, seed 0
# Batch normalisation of the backbone: momentum of the moving averages, which are used for validation and testing. That of
# MobileNetV2 in Keras, 0.999, is far too slow on small datasets: a client of PH-Neg makes 9 steps per round, after which the averages have moved
# by 1%. In the small-scale runs (3_small_study.py, 23 steps per round) the test accuracy was then 37 to 59%, against 91% with 0.9.
# "fixed" keeps the statistics of the ImageNet weights (backbone called with training=False); there it was 72 to 79%.
BN = "0.9"
SOURCE_SEEDS = (0, 1, 2)  # a source is the seed whose best validation accuracy is the median of these

DATASETS = {
    # classes in the order of Table II; patterns match a folder name (or a part of the file name)
    "chaoyang": dict(K=4, classes=["N", "SL", "AC", "AD"],
                     patterns=[r"0|n|normal.*", r"1|sl|serr.*", r"2|ac|adenoc.*", r"3|ad|adenoma.*"],
                     expected=dict(train=[1111, 842, 1404, 664], test=[705, 321, 840, 273])),
    "phneg": dict(K=3, classes=["ET", "MF", "PV"],
                  patterns=[r"0|et|essential.*", r"1|mf|pmf|primary.*|myelofib.*", r"2|pv|poly.*"],
                  expected=dict(train=[80, 80, 80], test=[20, 20, 20])),
    "idc": dict(K=5, classes=["Non-IDC", "IDC"], patterns=[r"0|non.?idc.*", r"1|idc.*"], expected=None),
    "pcam": dict(K=10, classes=["NM", "PM"], patterns=[r"0|nm|neg.*", r"1|pm|pos.*"], expected=None),
}

STAGES = {
    "clean": "KMNetV2 from ImageNet, and shared learning from a source that never saw the target",
    "columns": "shared learning with a new output layer, and with permuted output columns",
    "optimisers": "FedProx and SCAFFOLD instead of shared learning",
    "mlp": "MLP head with the parameter count of the KAN head, with its own sources",
    "alpha": "Dirichlet alpha 0.1 and 1.0, IID allocation, and further partition seeds",
    "sources": "alternative sources: equally large samples of IDC and PCamV1 (needs --idc and --pcam)",
    "dense": "the dense head of the ablation, with and without shared learning, over all seeds",
    "heads": "projection only, projection + LN, MLP-64 and spline-only heads",
    "backbones": "DenseNet121 and VGG19 over all seeds",
    "cases": "Chaoyang split by the case number in the file names, clients made of whole cases",
    "grouped": "IDC split by patient and PCamV1 on its official slide-disjoint split (needs --idc and --pcam)",
    "norm": "only the batch-normalisation statistics of the source, all weights from ImageNet (with --bn 0.999 or similar)",
}
CORE = ["clean", "columns", "optimisers", "mlp"]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

tf = None                 # imported on first use


def load_tf():
    global tf
    if tf is None:
        try:
            import tensorflow as _tf
        except ImportError:
            sys.exit("TensorFlow is missing. Install it with:  pip install tensorflow numpy pillow")
        tf = _tf
        for g in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass
    return tf


def seed_pair(*key):
    """Two 32-bit seeds that depend on nothing but the key, so that a run can be repeated in any order."""
    a, b = np.random.SeedSequence([int(k) for k in key]).generate_state(2)
    return np.array([a & 0x7FFFFFFF, b & 0x7FFFFFFF], dtype=np.int32)


# ------------------------------------------------------------------ data
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
TRAIN_NAMES, TEST_NAMES = r"train|training|trn|val|valid|validation", r"test|testing|tst"


def match(name, patterns):
    for i, p in enumerate(patterns):
        if re.fullmatch(p, name.strip().lower()):
            return i
    return None


def list_images(root, ds):
    """Returns (relative path, class, 'train' | 'test' | None) for every image below root."""
    root, spec = Path(root), DATASETS[ds]
    if not root.is_dir():
        sys.exit(f"{ds}: folder not found: {root}")
    if ds == "chaoyang":                              # official release: train.json and test.json beside the images
        found = {p.name.lower(): p for p in root.rglob("*.json") if p.name.lower() in ("train.json", "test.json")}
        if len(found) == 2:
            rows = []
            for part in ("train", "test"):
                js = found[part + ".json"]
                for r in json.loads(js.read_text(encoding="utf-8")):
                    p = js.parent / r["name"]
                    rows.append((str(p.relative_to(root)), int(r["label"]), part))
            return rows
    rows, unknown = [], Counter()
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_TYPES or p.name.startswith("."):
            continue
        rel = p.relative_to(root)
        folders = [f for f in rel.parts[:-1]]
        part = None
        for f in folders:
            if re.fullmatch(TRAIN_NAMES, f.lower()):
                part = "train"
            elif re.fullmatch(TEST_NAMES, f.lower()):
                part = "test"
        label = None
        for f in reversed(folders):
            if not re.fullmatch(TRAIN_NAMES + "|" + TEST_NAMES, f.lower()):
                label = match(f, spec["patterns"])
                if label is not None:
                    break
        if label is None:                             # class in the file name, e.g. ET_012.png
            for token in re.split(r"[_\-\s.()]+", p.stem):
                label = match(token, [q.split("|", 1)[1] for q in spec["patterns"]])
                if label is not None:
                    break
        if label is None:
            unknown[str(rel.parent)] += 1
            continue
        rows.append((str(rel), label, part))
    if unknown:
        print(f"{ds}: no class found for {sum(unknown.values())} images, e.g. in {list(unknown)[:4]}; they are left out")
    if not rows:
        sys.exit(f"{ds}: no images with a known class below {root}")
    return rows


def group_of(ds, name):
    """Case, patient or slide that the file name gives (Chaoyang: number at the start; IDC: patient number)."""
    base = Path(name).name
    m = re.match(r"(\d{4,})", base)
    return m.group(1) if (m and ds in ("chaoyang", "idc")) else None


def read_images(root, names, size):
    from PIL import Image
    X = None
    for i, n in enumerate(names):
        with Image.open(Path(root) / n) as im:
            im = im.convert("RGB")
            if max(im.size) > size or size == IMG:
                im = im.resize((size, size), Image.BILINEAR)
            a = np.asarray(im, dtype=np.uint8)
        if X is None:
            X = np.empty((len(names),) + a.shape, np.uint8)
        if a.shape != X.shape[1:]:
            a = np.asarray(Image.fromarray(a).resize(X.shape[2:0:-1], Image.BILINEAR), dtype=np.uint8)
        X[i] = a
        if (i + 1) % 2000 == 0:
            print(f"    {i + 1} of {len(names)} images read", flush=True)
    return X


def stratified_take(y, n, rng):
    """Indices of n items with the class proportions of y (largest remainders)."""
    n = min(n, len(y))
    cl, cnt = np.unique(y, return_counts=True)
    q = n * cnt / cnt.sum()
    k = np.floor(q).astype(int)
    for i in np.argsort(-(q - k), kind="stable")[: n - k.sum()]:
        k[i] += 1
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:m] for c, m in zip(cl, k)]))


def pack(ds, split, X, y, names, tr, te, groups=None):
    tr, te = np.asarray(tr), np.asarray(te)
    return dict(ds=ds, split=split, K=DATASETS[ds]["K"], classes=DATASETS[ds]["classes"],
                X=X, y=np.asarray(y, np.int32), names=list(names), train=tr, test=te, groups=groups)


def load_small(ds, root, cache):
    """Chaoyang and PH-Neg at 224 x 224; the split of the paper where the folders give one."""
    rows = list_images(root, ds)
    names, y = [r[0] for r in rows], np.array([r[1] for r in rows], np.int32)
    parts = [r[2] for r in rows]
    if any(p == "test" for p in parts):
        te = [i for i, p in enumerate(parts) if p == "test"]
        tr = [i for i, p in enumerate(parts) if p != "test"]
        split = "as given by the folders or json files"
    else:                                             # PH-Neg: 20% of every class for testing
        rng = np.random.default_rng(PART_SEED)
        te = np.concatenate([rng.permutation(np.flatnonzero(y == c))[: int(round(0.2 * (y == c).sum()))]
                             for c in np.unique(y)])
        tr = np.setdiff1d(np.arange(len(y)), te)
        split = f"stratified 80/20, seed {PART_SEED}"
    f, X = Path(cache) / f"{ds}_{IMG}.npz", None
    if f.exists():
        with np.load(f, allow_pickle=False) as z:
            if list(z["names"]) == names:
                X = z["X"]
    if X is None:
        print(f"{ds}: reading {len(names)} images (once)", flush=True)
        X = read_images(root, names, IMG)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, X=X, names=np.array(names))
    d = pack(ds, split, X, y, names, np.sort(tr), np.sort(te), [group_of(ds, n) for n in names])
    exp = DATASETS[ds]["expected"]
    n = len(d["classes"])
    got = dict(train=np.bincount(y[d["train"]], minlength=n).tolist(), test=np.bincount(y[d["test"]], minlength=n).tolist())
    print(f"{ds}: training pool {got['train']}, test {got['test']} ({split})")
    if exp and got != exp:
        print(f"  NOTE: Table II of the paper has {exp['train']} and {exp['test']}. Check the folder before you use the results.")
    return d


def load_idc(root, n_train, n_test, by_patient, seed=PART_SEED):
    rows = list_images(root, "idc")
    names, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows], np.int32)
    g = np.array([group_of("idc", n) or "" for n in names])
    rng = np.random.default_rng(seed)
    if by_patient:
        if (g == "").any():
            sys.exit("idc: patient number not found in every file name")
        pats = rng.permutation(np.unique(g))
        test_p = set(pats[: int(round(0.21 * len(pats)))])
        is_te = np.array([p in test_p for p in g])
        tr, te = np.flatnonzero(~is_te), np.flatnonzero(is_te)
    else:
        tr, te = np.arange(len(y)), np.array([], int)
    if n_train:
        tr = tr[stratified_take(y[tr], n_train, rng)]
    if n_test and len(te):
        te = te[stratified_take(y[te], n_test, rng)]
    keep = np.concatenate([tr, te]).astype(int)
    print(f"idc: reading {len(keep)} of {len(names)} patches", flush=True)
    X = read_images(root, names[keep], 50)
    return pack("idc", "patient-disjoint" if by_patient else "sample for source models", X, y[keep], names[keep],
                np.arange(len(tr)), np.arange(len(tr), len(keep)), list(g[keep]))


def load_pcam(root, n_train, n_test, official, seed=PART_SEED):
    """PCamV1 from the original HDF5 files (camelyonpatch_level_2_split_*_x.h5, *_y.h5)."""
    import h5py
    root, rng = Path(root), np.random.default_rng(seed)

    def one(part, n):
        fx = sorted(root.rglob(f"*split_{part}_x.h5")) + sorted(root.rglob(f"*split_{part}_x"))
        fy = sorted(root.rglob(f"*split_{part}_y.h5")) + sorted(root.rglob(f"*split_{part}_y"))
        if not fx or not fy:
            sys.exit(f"pcam: camelyonpatch_level_2_split_{part}_x.h5 / _y.h5 not found below {root}")
        with h5py.File(fy[0], "r") as h:
            y = np.asarray(h["y"]).reshape(-1).astype(np.int32)
        idx = stratified_take(y, n, rng) if n else np.arange(len(y))
        with h5py.File(fx[0], "r") as h:
            x = np.concatenate([h["x"][idx[i:i + 256]] for i in range(0, len(idx), 256)])
        meta = sorted(root.rglob(f"*split_{part}_meta.csv"))          # slide of every patch, if the file is there
        wsi = [r.get("wsi") for r in csv.DictReader(open(meta[0], encoding="utf-8"))] if meta else []
        g = [wsi[i] for i in idx] if len(wsi) == len(y) else [None] * len(idx)
        return x.astype(np.uint8), y[idx], [f"{part}/{i}" for i in idx], g

    print("pcam: reading patches", flush=True)
    xa, ya, na, ga = one("train", n_train)
    if official:
        xb, yb, nb, gb = one("test", n_test)
        xa, ya, na, ga = np.concatenate([xa, xb]), np.concatenate([ya, yb]), na + nb, ga + gb
        n = len(ya) - len(yb)
    else:
        n = len(ya)
    dark = float(xa[:200].mean())
    if dark < 110:
        print("  NOTE: these patches are dark on average; look at a few. H&E patches are pink on white.")
    return pack("pcam", "official slide-disjoint split" if official else "sample for source models", xa, ya, na,
                np.arange(n), np.arange(n, len(ya)), ga)


def chaoyang_by_case(d, seed=PART_SEED, share=0.3):
    """Whole cases (number at the start of the file name) are held out. Training images keep their official training
    labels; test images are official test images, whose labels three pathologists agreed on."""
    g = np.array([x or "?" for x in d["groups"]])
    if (g == "?").any():
        print("chaoyang: file names carry no case number; stage 'cases' is skipped")
        return None
    rng = np.random.default_rng(seed)
    cases = rng.permutation(np.unique(g[d["test"]]))
    held, n, goal = set(), 0, share * len(d["test"])
    for c in cases:
        if n >= goal:
            break
        held.add(c)
        n += int((g[d["test"]] == c).sum())
    out = dict(d)
    out["train"] = np.array([i for i in d["train"] if g[i] not in held])
    out["test"] = np.array([i for i in d["test"] if g[i] in held])
    out["split"] = "case-disjoint"
    return out


# ------------------------------------------------------------------ clients
def allocate(y, K, scheme, alpha, seed, groups=None):
    """Client shards of the training pool, as lists of positions in y."""
    rng = np.random.default_rng(seed)
    if scheme == "groups":                            # whole cases, largest first, each to the smallest client
        g = np.array(groups)
        cnt = Counter(g)
        parts, size = [[] for _ in range(K)], np.zeros(K, int)
        order = sorted(cnt, key=lambda c: (-cnt[c], c))
        for c in order:
            k = int(np.argmin(size))
            parts[k] += np.flatnonzero(g == c).tolist()
            size[k] += cnt[c]
        return [np.sort(p) for p in parts]
    for _ in range(100000):
        parts = [[] for _ in range(K)]
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            if scheme == "iid":
                cut = [round(len(idx) * (k + 1) / K) for k in range(K - 1)]
            else:
                cut = (np.cumsum(rng.dirichlet(np.full(K, alpha)))[:-1] * len(idx)).astype(int)
            for k, p in enumerate(np.split(idx, cut)):
                parts[k] += p.tolist()
        if min(len(p) for p in parts) >= MIN_CLIENT:
            return [np.sort(p).astype(int) for p in parts]
    raise RuntimeError(f"no allocation of {len(y)} images with at least {MIN_CLIENT} per client found (alpha {alpha})")


def hold_out(shard, y, seed):
    """10% of a client's shard for validation, with its class proportions."""
    n = max(1, int(round(VAL_SHARE * len(shard))))
    v = shard[stratified_take(y[shard], n, np.random.default_rng(seed))]
    return np.setdiff1d(shard, v), v


# ------------------------------------------------------------------ model
KNOTS = GRID_MIN + (GRID_MAX - GRID_MIN) / GRID * np.arange(-ORDER, GRID + ORDER + 1)      # -4.4 ... 4.4
N_BASIS = GRID + ORDER


def bspline(x):
    """Cubic B-spline basis on the padded uniform grid (Cox-de Boor); zero beyond the outermost knots."""
    t = tf.constant(KNOTS, tf.float32)
    x = x[..., None]
    b = tf.cast((x >= t[:-1]) & (x < t[1:]), tf.float32)
    for p in range(1, ORDER + 1):
        left = (x - t[: -(p + 1)]) / (t[p:-1] - t[: -(p + 1)]) * b[..., :-1]
        right = (t[p + 1:] - x) / (t[p + 1:] - t[1:-p]) * b[..., 1:]
        b = left + right
    return b


def glorot(rng, shape, fan_in, fan_out):
    lim = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, shape).astype(np.float32)


class Head:
    """Classification heads. The names of the variables that carry a class axis are in self.out."""
    KINDS = ("kan", "kan0", "spline", "mlp572", "mlp64", "proj", "proj_ln", "dense1024")      # kan0: splines start at zero

    def __init__(self, kind, d, C):
        assert kind in self.KINDS, kind
        self.kind, self.C = kind, C
        S, H = {}, []                                 # name -> shape; H: names under weight decay
        if kind == "dense1024":
            S["dense/w"], S["dense/b"] = (d, 1024), (1024,)
            last = 1024
        else:
            S["proj/w"], S["proj/b"] = (d, PROJ), (PROJ,)
            if kind != "proj":
                S["ln/gain"], S["ln/bias"] = (PROJ,), (PROJ,)
            last = PROJ
            if kind in ("kan", "kan0", "spline"):
                if kind != "spline":
                    S["kan1/base"] = (PROJ, KAN_UNITS)
                S["kan1/spline"] = (PROJ, KAN_UNITS, N_BASIS)
                last = KAN_UNITS
            elif kind.startswith("mlp"):
                u = int(kind[3:])
                S["hidden/w"], S["hidden/b"] = (PROJ, u), (u,)
                last = u
        if kind in ("kan", "kan0", "spline"):
            if kind != "spline":
                S["out/base"] = (last, C)
            S["out/spline"] = (last, C, N_BASIS)
        else:
            S["out/w"], S["out/b"] = (last, C), (C,)
        self.shapes = S
        self.names = list(S)
        self.out = {n: (0 if n == "out/b" else 1) for n in S if n.startswith("out/")}      # class axis
        self.decay = [n for n in S if n.split("/")[1] in ("w", "base", "spline")]
        self.vars = [tf.Variable(np.zeros(s, np.float32), name=n.replace("/", "_")) for n, s in S.items()]
        self.v = dict(zip(self.names, self.vars))

    def initial(self, seed):
        """Initial values for a seed: Glorot-uniform weights, small random spline coefficients, zero biases. kan0 draws the
        same numbers as kan and then sets the spline coefficients to zero, so that the two differ in nothing else."""
        rng = np.random.default_rng([7, seed])
        out = []
        for n, s in self.shapes.items():
            k = n.split("/")[1]
            if k in ("w", "base"):
                out.append(glorot(rng, s, s[0], s[1]))
            elif k == "spline":
                out.append((rng.normal(0.0, 0.05, s) * (self.kind != "kan0")).astype(np.float32))
            else:
                out.append(np.full(s, 1.0 if k == "gain" else 0.0, np.float32))
        return out

    def n_params(self):
        return int(sum(np.prod(s) for s in self.shapes.values()))

    def _kan(self, x, name):
        y = tf.einsum("bdm,dum->bu", bspline(x), self.v[name + "/spline"])
        if name + "/base" in self.v:
            y += tf.matmul(tf.nn.silu(x), self.v[name + "/base"])
        return y

    def __call__(self, z, seed=None, trace=None):
        """Logits. Dropout is active when a seed is given. trace collects the inputs of the KAN layers."""
        v = self.v

        def drop(h):
            if seed is None:
                return h
            keep = tf.random.stateless_uniform(tf.shape(h), seed=seed) >= DROPOUT
            return tf.where(keep, h / (1.0 - DROPOUT), 0.0)

        if self.kind == "dense1024":
            h = tf.nn.relu(tf.matmul(z, v["dense/w"]) + v["dense/b"])
            return tf.matmul(h, v["out/w"]) + v["out/b"]
        p = tf.matmul(z, v["proj/w"]) + v["proj/b"]
        q = p
        if "ln/gain" in v:
            m, s = tf.nn.moments(p, [-1], keepdims=True)
            q = (p - m) / tf.sqrt(s + 1e-3) * v["ln/gain"] + v["ln/bias"]
        if self.kind in ("kan", "kan0", "spline"):
            h = self._kan(q, "kan1")
            if trace is not None:
                trace.update(projected=p, normalised=q, second=h)
            return self._kan(drop(h), "out")
        if self.kind.startswith("mlp"):
            q = tf.nn.silu(tf.matmul(q, v["hidden/w"]) + v["hidden/b"])
        return tf.matmul(drop(q), v["out/w"]) + v["out/b"]


def make_backbone(name, weights, size):
    A = tf.keras.applications
    f = {"mobilenetv2": A.MobileNetV2, "densenet121": A.DenseNet121, "vgg19": A.VGG19}[name]
    return f(include_top=False, weights=weights, input_shape=(size, size, 3), pooling="avg")


def augment(x, seed, size):
    """Rotation up to 20 degrees, shifts up to 10%, zoom 0.8 to 1.2 per axis, horizontal flip; nearest fill.
    Same transform as the Keras ImageDataGenerator with the settings of Section III-B."""
    n = tf.shape(x)[0]
    u = tf.random.stateless_uniform((n, 6), seed=seed)
    a = (u[:, 0] * 2 - 1) * (20.0 * math.pi / 180.0)
    tr, tc = (u[:, 1] * 2 - 1) * 0.1 * size, (u[:, 2] * 2 - 1) * 0.1 * size
    zr, zc = 0.8 + 0.4 * u[:, 3], 0.8 + 0.4 * u[:, 4]
    c, s = tf.cos(a), tf.sin(a)
    # (row, col)_in = R S Z (row, col)_out about the image centre
    m00, m01, m02 = c * zr, -s * zc, c * tr - s * tc
    m10, m11, m12 = s * zr, c * zc, s * tr + c * tc
    o = size / 2.0 - 0.5
    m02 = m02 + o - o * (m00 + m01)
    m12 = m12 + o - o * (m10 + m11)
    zero = tf.zeros_like(a)
    t = tf.stack([m11, m10, m12, m01, m00, m02, zero, zero], axis=1)                      # in x, y order
    x = tf.raw_ops.ImageProjectiveTransformV3(images=x, transforms=t, output_shape=[size, size], fill_value=0.0,
                                              interpolation="BILINEAR", fill_mode="NEAREST")
    return tf.where(u[:, 5][:, None, None, None] < 0.5, x[:, :, ::-1, :], x)


class Engine:
    """One compiled network. Weights are lists of arrays that are swapped in and out, so all runs of the same
    architecture share it. The local step is Adam on  gradient + correction + mu (w - w_round):
    FedAvg has neither term, FedProx the last, SCAFFOLD the correction c - c_k."""

    def __init__(self, backbone, head, C, size=IMG, bn=BN):
        load_tf()
        self.size, self.C, self.key = size, C, (backbone, head, C)
        self.base = make_backbone(backbone, None, size)
        self.bn_training = bn != "fixed"              # see BN
        if self.bn_training:
            for layer in self.base.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.momentum = float(bn)
        self.head = Head(head, int(self.base.output_shape[-1]), C)
        self.vars = list(self.base.weights) + self.head.vars
        ids = {id(v) for v in self.base.trainable_weights} | {id(v) for v in self.head.vars}
        self.is_tr = [id(v) in ids for v in self.vars]
        self.tvars = [v for v, t in zip(self.vars, self.is_tr) if t]
        self.p_all = int(sum(np.prod(v.shape) for v in self.vars))
        self.p_tr = int(sum(np.prod(v.shape) for v in self.tvars))

        def slot():
            return [tf.Variable(np.zeros(tuple(v.shape), np.float32), trainable=False) for v in self.tvars]
        self.m, self.s, self.gsum, self.corr, self.ref = slot(), slot(), slot(), slot(), slot()
        self.t = tf.Variable(0.0, trainable=False)
        img, lab, sd, sc = (tf.TensorSpec([None, None, None, 3], tf.uint8), tf.TensorSpec([None], tf.int32),
                            tf.TensorSpec([2], tf.int32), tf.TensorSpec([], tf.float32))
        self.step = tf.function(self._step, input_signature=[img, lab, sd, sd, sc, sc])
        self.prob = tf.function(self._prob, input_signature=[img])
        self.sgd = False                              # plain SGD instead of Adam; used by the self-test

    def _prepare(self, xb):
        x = tf.image.resize(tf.cast(xb, tf.float32) / 255.0, (self.size, self.size))
        return tf.ensure_shape(x, [None, self.size, self.size, 3])

    def _prob(self, xb):
        return tf.nn.softmax(self.head(self.base(self._prepare(xb), training=False)))

    def _step(self, xb, yb, s_aug, s_drop, lr, mu):
        x = tf.ensure_shape(augment(self._prepare(xb), s_aug, self.size), [None, self.size, self.size, 3])
        with tf.GradientTape() as tape:
            logits = self.head(self.base(x, training=self.bn_training), seed=s_drop)
            ce = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(yb, logits))
            loss = ce + WEIGHT_DECAY * tf.add_n([tf.reduce_sum(tf.square(self.head.v[n])) for n in self.head.decay])
        g = tape.gradient(loss, self.tvars)
        self.t.assign_add(1.0)
        a = lr * tf.sqrt(1.0 - tf.pow(BETA2, self.t)) / (1.0 - tf.pow(BETA1, self.t))
        for i, v in enumerate(self.tvars):
            self.gsum[i].assign_add(g[i])
            gi = g[i] + self.corr[i] + mu * (tf.convert_to_tensor(v) - self.ref[i])
            if self.sgd:
                v.assign(tf.convert_to_tensor(v) - lr * gi)
            else:
                self.m[i].assign(BETA1 * self.m[i] + (1.0 - BETA1) * gi)
                self.s[i].assign(BETA2 * self.s[i] + (1.0 - BETA2) * tf.square(gi))
                v.assign(tf.convert_to_tensor(v) - a * self.m[i] / (tf.sqrt(self.s[i]) + EPS))
        return ce, tf.reduce_mean(tf.cast(tf.equal(tf.argmax(logits, 1, tf.int32), yb), tf.float32))

    def set(self, w):
        for v, a in zip(self.vars, w):
            v.assign(a)

    def get(self):
        return [np.asarray(v).copy() for v in self.vars]

    def reset_optimiser(self):
        for group in (self.m, self.s, self.gsum):
            for v in group:
                v.assign(tf.zeros_like(v))
        self.t.assign(0.0)

    def predict(self, X, idx, batch=128):
        if not len(idx):
            return np.zeros((0, self.C), np.float32)
        return np.concatenate([self.prob(X[idx[i:i + batch]]).numpy() for i in range(0, len(idx), batch)])


# ------------------------------------------------------------------ shared-learning transfer (Supplementary Algorithm S1)
def class_map(mode, Cs, Ct, seed):
    """pi: source class for every target class, or None for a class that keeps its new column."""
    n = min(Cs, Ct)
    if mode == "newhead":
        return [None] * Ct
    if mode == "positional":
        return [j if j < n else None for j in range(Ct)]
    if mode == "permuted":                            # no column stays at its position
        c = [p for p in itertools.permutations(range(Cs), n) if all(p[j] != j for j in range(n))]
        order = np.random.default_rng(11).permutation(len(c))          # another assignment for every seed, as far as possible
        return list(c[order[seed % len(c)]]) + [None] * (Ct - n)
    raise ValueError(mode)


def transfer(src, dst, names, out_axis, pi):
    """Copies every tensor of the source except the output layer, whose class columns follow pi."""
    res = []
    for s, d, n in zip(src, dst, names):
        if n in out_axis:
            d = d.copy()
            for j, i in enumerate(pi):
                if i is not None:
                    if out_axis[n] == 0:
                        d[j] = s[i]
                    else:
                        d[:, j] = s[:, i]
            res.append(d)
        else:
            if s.shape != d.shape:
                raise ValueError(f"shape of {n} differs: {s.shape}, {d.shape}")
            res.append(s.copy())
    return res


# ------------------------------------------------------------------ training
def train(eng, d, w0, *, seed, algo="fedavg", mu=0.0, scheme="dirichlet", alpha=ALPHA, part_seed=PART_SEED,
          max_rounds=MAX_ROUNDS, patience=PATIENCE, epochs=LOCAL_EPOCHS, lr=LR, log=print):
    """Federated training with early stopping on the mean client validation accuracy. algo 'central' pools the
    clients' training images, keeps the optimiser state and evaluates after every epoch."""
    X, y, pool = d["X"], d["y"], d["train"]
    g = [d["groups"][i] for i in pool] if scheme == "groups" else None
    shards = [pool[p] for p in allocate(y[pool], d["K"], scheme, alpha, part_seed, g)]
    pairs = [hold_out(s, y, [part_seed, k]) for k, s in enumerate(shards)]
    tr, va = [p[0] for p in pairs], [p[1] for p in pairs]
    central = algo == "central"
    if central:
        tr, E = [np.sort(np.concatenate(tr))], 1
    else:
        E = epochs
    n_k = np.array([len(t) for t in tr], float)
    share = n_k / n_k.sum()
    tidx = [i for i, t in enumerate(eng.is_tr) if t]
    zeros = [np.zeros(tuple(v.shape), np.float32) for v in eng.tvars]
    c_glob, c_loc = [z.copy() for z in zeros], [[z.copy() for z in zeros] for _ in tr]
    for v, z in zip(eng.corr, zeros):
        v.assign(z)
    W = [np.array(a, np.float32) for a in w0]
    best, best_w, best_r, wait, hist = -1.0, W, 0, 0, []
    eng.reset_optimiser()
    for r in range(1, max_rounds + 1):
        t0, new, dc, loss, acc, steps = time.time(), [np.zeros_like(a) for a in W], None, 0.0, 0.0, 0
        for k, idx in enumerate(tr):
            eng.set(W)
            if not central:
                eng.reset_optimiser()
            else:
                for v in eng.gsum:
                    v.assign(tf.zeros_like(v))
            for v, i in zip(eng.ref, tidx):
                v.assign(W[i])
            if algo == "scaffold":
                for v, a, b in zip(eng.corr, c_glob, c_loc[k]):
                    v.assign(a - b)
            ns = 0
            for e in range(E):
                order = np.random.default_rng([seed, r, k, e]).permutation(idx)
                for b in range(0, len(order), BATCH):
                    j = order[b:b + BATCH]
                    l_, a_ = eng.step(X[j], y[j], seed_pair(1, seed, r, k, e, b), seed_pair(2, seed, r, k, e, b),
                                      np.float32(lr), np.float32(mu if algo == "fedprox" else 0.0))
                    loss, acc, steps, ns = loss + float(l_), acc + float(a_), steps + 1, ns + 1
            for i, a in enumerate(eng.get()):
                new[i] += (share[k] * a).astype(np.float32)
            if algo == "scaffold":                    # new c_k: mean local gradient of this round (option II)
                ck = [np.asarray(v) / ns for v in eng.gsum]
                diff = [share[k] * (a - b) for a, b in zip(ck, c_loc[k])]
                dc = diff if dc is None else [a + b for a, b in zip(dc, diff)]
                c_loc[k] = ck
        if algo == "scaffold":
            c_glob = [(a + b).astype(np.float32) for a, b in zip(c_glob, dc)]
        W = new
        eng.set(W)
        va_all = np.concatenate(va)
        ok = eng.predict(X, va_all).argmax(1) == y[va_all]
        pos, accs = 0, []
        for v in va:
            accs.append(float(ok[pos:pos + len(v)].mean()))
            pos += len(v)
        m = float(np.mean(accs)) if not central else float(ok.mean())
        hist.append(dict(round=r, val_acc=m, val_acc_clients=accs, train_loss=loss / steps, train_acc=acc / steps,
                         seconds=round(time.time() - t0, 1)))
        better = m > best + 1e-9
        log(f"      round {r:3d}  train acc {acc / steps:.3f}  val acc {m:.4f}{' *' if better else ''}"
            f"  {hist[-1]['seconds']:.0f} s")
        if better:
            best, best_w, best_r, wait = m, W, r, 0
        else:
            wait += 1
            if wait >= patience:
                break
    eng.set(best_w)
    P = eng.predict(X, d["test"])
    return dict(weights=best_w, probs=P, history=hist, best_round=best_r, rounds=len(hist), best_val=best,
                clients=[dict(train=t.tolist(), val=v.tolist()) for t, v in pairs])


# ------------------------------------------------------------------ list of runs
def R(ds, head="kan", sl="none", source=None, algo="fedavg", mu=None, scheme="dirichlet", alpha=ALPHA, part=PART_SEED,
      split="paper", backbone="mobilenetv2"):
    return dict(ds=ds, head=head, sl=sl, source=source, algo=algo, mu=mu, scheme=scheme, alpha=alpha, part=part,
                split=split, backbone=backbone)


def run_id(c, seed):
    a = {"dirichlet": f"a{c['alpha']}", "iid": "iid", "groups": "groups"}[c["scheme"]]
    mu = f"-mu{c['mu']}" if c["algo"] == "fedprox" else ""
    src = f"-from-{c['source']}" if c["source"] else ""
    return (f"{c['ds']}-{c['split']}__{c['backbone']}-{c['head']}__sl-{c['sl']}{src}__{c['algo']}{mu}"
            f"__{a}-p{c['part']}__s{seed}")


def plan(stages, have):
    """Configurations of the chosen stages in order; every configuration is run with all seeds."""
    two = [d for d in ("chaoyang", "phneg") if d in have]
    other = {"chaoyang": "phneg", "phneg": "chaoyang"}
    out = []

    def add(stage, c, seeds="all"):
        out.append((stage, c, seeds))
    for st in stages:
        if st == "clean":
            for d in two[::-1]:
                add(st, R(d))
            for d in two:
                add(st, R(d, sl="positional", source=other[d]))
        elif st == "columns":
            for d in two:
                for m in ("newhead", "permuted"):
                    add(st, R(d, sl=m, source=other[d]))
        elif st == "norm":
            for d in two:
                add(st, R(d, sl="normstats", source=other[d]))
        elif st == "optimisers":
            for d in two:
                add(st, R(d, algo="fedprox", mu="tuned"))
                add(st, R(d, algo="scaffold"))
        elif st in ("mlp", "dense"):
            h = "mlp572" if st == "mlp" else "dense1024"
            for d in two[::-1]:
                add(st, R(d, head=h))
            for d in two:
                add(st, R(d, head=h, sl="positional", source=other[d]))
        elif st == "alpha":                           # partition seed moves with the training seed
            for d in two:
                for scheme, a in (("dirichlet", 0.1), ("dirichlet", 1.0), ("iid", ALPHA), ("dirichlet", ALPHA)):
                    add(st, R(d, scheme=scheme, alpha=a, part="seed"))
                    add(st, R(d, sl="positional", source=other[d], scheme=scheme, alpha=a, part="seed"))
        elif st == "sources":
            for s in ("idc", "pcam"):
                if s in have:
                    add(st, R(s, split="sample"))
                    for d in two:
                        add(st, R(d, sl="positional", source=s))
        elif st == "heads":
            for h in ("proj", "proj_ln", "mlp64", "spline"):
                for d in two:
                    add(st, R(d, head=h))
        elif st == "backbones":
            for b in ("densenet121", "vgg19"):
                for d in two:
                    add(st, R(d, head="dense1024", backbone=b))
        elif st == "cases" and "chaoyang" in have:
            for c in (R("chaoyang", split="cases", scheme="groups"),
                      R("chaoyang", split="cases", scheme="groups", sl="positional", source="phneg"),
                      R("chaoyang", split="cases", scheme="groups", algo="central", head="dense1024")):
                add(st, c)
        elif st == "grouped":
            for s in ("idc", "pcam"):
                if s in have:
                    add(st, R(s, split="grouped", sl="positional", source="phneg"))
                    add(st, R(s, split="grouped", algo="central", head="dense1024"))
    return out


# ------------------------------------------------------------------ running
class Lab:
    def __init__(self, a):
        self.a, self.out = a, Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.roots = {k: getattr(a, k) for k in DATASETS if getattr(a, k, None)}
        self.data, self.eng, self.imagenet = {}, None, {}
        self.times = defaultdict(list)
        # runs with different settings must not end up in one table
        now = {k: getattr(a, k) for k in ("epochs", "patience", "max_rounds", "image_size", "weights", "source_images",
                                          "max_train", "max_test", "bn")}
        f = self.out / "settings.json"
        if f.exists() and json.loads(f.read_text(encoding="utf-8")) != now:
            sys.exit(f"{self.out} holds runs with other settings ({f.read_text(encoding='utf-8')}). Use another folder: --out NAME")
        f.write_text(json.dumps(now), encoding="utf-8")

    def dataset(self, ds, split):
        k = (ds, split)
        if k not in self.data:
            big = [q for q in self.data if q[0] in ("idc", "pcam")]
            for q in big:
                del self.data[q]
            a = self.a
            if ds in ("chaoyang", "phneg"):
                if (ds, "paper") not in self.data:
                    self.data[(ds, "paper")] = load_small(ds, self.roots[ds], self.out / "cache")
                if split == "cases":
                    self.data[k] = chaoyang_by_case(self.data[(ds, "paper")])
            else:
                f = load_idc if ds == "idc" else load_pcam
                n = (a.source_images, 0) if split == "sample" else (a.max_train, a.max_test)
                self.data[k] = f(self.roots[ds], n[0], n[1], split == "grouped")
            self.describe(k)
        return self.data[k]

    def describe(self, k):
        d = self.data[k]
        if d is None:
            return
        f = self.out / "datasets.json"
        info = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        n = len(d["classes"])
        e = dict(split=d["split"], classes=d["classes"], n_train_pool=len(d["train"]), n_test=len(d["test"]),
                 train_per_class=np.bincount(d["y"][d["train"]], minlength=n).tolist(),
                 test_per_class=np.bincount(d["y"][d["test"]], minlength=n).tolist())
        if d["groups"] and all(d["groups"][i] for i in np.r_[d["train"], d["test"]]):
            a, b = {d["groups"][i] for i in d["train"]}, {d["groups"][i] for i in d["test"]}
            e["groups"] = dict(train=len(a), test=len(b), in_both=len(a & b))
            print(f"  {k[0]}: file names give {len(a)} groups in the training pool, {len(b)} in the test set, {len(a & b)} in both")
        info["/".join(k)] = e
        f.write_text(json.dumps(info, indent=1), encoding="utf-8")
        m = self.out / "manifests"
        m.mkdir(exist_ok=True)
        with open(m / f"split_{k[0]}_{k[1]}.csv", "w", newline="", encoding="utf-8") as h:
            w = csv.writer(h)
            w.writerow(["index", "file", "class", "part"])
            for part in ("train", "test"):
                for i in d[part]:
                    w.writerow([int(i), d["names"][i], d["classes"][d["y"][i]], part])

    def engine(self, c):
        C = len(DATASETS[c["ds"]]["classes"])
        key = (c["backbone"], c["head"], C)
        if self.eng is None or self.eng.key != key:
            self.eng = None
            load_tf().keras.backend.clear_session()
            self.eng = Engine(*key, size=self.a.image_size, bn=self.a.bn)
        return self.eng

    def pretrained(self, backbone):
        if backbone not in self.imagenet:
            load_tf()
            b = make_backbone(backbone, None if self.a.weights == "none" else "imagenet", self.a.image_size)
            self.imagenet[backbone] = [np.asarray(v).copy() for v in b.weights]
        return self.imagenet[backbone]

    def folder(self, c, seed):
        return self.out / "runs" / run_id(c, seed)

    def result(self, c, seed):
        f = self.folder(c, seed) / "run.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def source(self, c):
        """Checkpoint of the source: the seed with the median best validation accuracy (Section III-C)."""
        split = "sample" if c["source"] in ("idc", "pcam") else "paper"
        s = R(c["source"], head=c["head"], backbone=c["backbone"], split=split)
        got = [(self.result(s, q), q) for q in SOURCE_SEEDS]
        for r, q in got:
            if r is None or not (self.folder(s, q) / "weights.npz").exists():
                self.one(s, q)
        got = sorted((self.result(s, q)["best_val_acc"], q) for q in SOURCE_SEEDS)
        q = got[len(got) // 2][1]
        z = np.load(self.folder(s, q) / "weights.npz", allow_pickle=False)
        return [z[f"a{i}"] for i in range(len(z.files))], run_id(s, q), len(DATASETS[c["source"]]["classes"])

    def tuned_mu(self, c):
        """FedProx: mu with the best validation accuracy at seed 0; fewer rounds decide a tie."""
        res = []
        for m in PROX_GRID:
            q = dict(c, mu=m)
            if self.result(q, 0) is None:
                self.one(q, 0)
            r = self.result(q, 0)
            res.append((-r["best_val_acc"], r["rounds_executed"], m))
        return min(res)[2]

    def one(self, c, seed):
        rid = run_id(c, seed)
        print(f"\n  >> {rid}", flush=True)
        d = self.dataset(c["ds"], c["split"])
        if d is None:
            return
        t0 = time.time()
        src = None
        if c["sl"] != "none":
            src, src_id, Cs = self.source(c)
        eng = self.engine(c)
        w0 = [a.copy() for a in self.pretrained(c["backbone"])] + eng.head.initial(seed)
        info = dict(pi=None, source_run=None)
        if src is not None:
            if c["sl"] == "normstats":                # nothing that was learned by gradient steps is transferred
                w0, pi = [w if t else a.copy() for a, w, t in zip(src, w0, eng.is_tr)], None
            else:
                names = [f"backbone/{i}" for i in range(len(self.pretrained(c["backbone"])))] + eng.head.names
                pi = class_map(c["sl"], Cs, eng.C, seed)
                w0 = transfer(src, w0, names, eng.head.out, pi)
            info = dict(pi=pi, source_run=src_id)
        r = train(eng, d, w0, seed=seed, algo=c["algo"], mu=c["mu"] or 0.0, scheme=c["scheme"], alpha=c["alpha"],
                  part_seed=c["part"], max_rounds=self.a.max_rounds, patience=self.a.patience, epochs=self.a.epochs)
        f = self.folder(c, seed)
        f.mkdir(parents=True, exist_ok=True)
        yt, C = d["y"][d["test"]], eng.C
        cm = np.zeros((C, C), int)
        np.add.at(cm, (yt, r["probs"].argmax(1)), 1)
        central = c["algo"] == "central"
        per = 0 if central else 2 * 4 * (eng.p_all + (eng.p_tr if c["algo"] == "scaffold" else 0))
        rec = dict(id=rid, config=c, seed=seed, **info, test_acc=float(np.trace(cm) / max(1, cm.sum())),
                   best_val_acc=r["best_val"], rounds_executed=r["rounds"], round_retained=r["best_round"],
                   bytes_per_client_and_round=per, payload_bytes=per * d["K"] * r["rounds"], parameters=eng.p_all,
                   trainable=eng.p_tr, head_parameters=eng.head.n_params(), confusion=cm.tolist(), history=r["history"],
                   clients=[dict(n_train=len(q["train"]), n_val=len(q["val"]),
                                 per_class=np.bincount(d["y"][q["train"] + q["val"]], minlength=C).tolist())
                            for q in r["clients"]],
                   minutes=round((time.time() - t0) / 60, 2), software=versions())
        if len(yt):
            with open(f / "test_predictions.csv", "w", newline="", encoding="utf-8") as h:
                w = csv.writer(h)
                w.writerow(["file", "group", "label"] + [f"p{j}" for j in range(C)])
                for i, p in zip(d["test"], r["probs"]):
                    unit = d["groups"][i] if d["groups"] else None
                    w.writerow([d["names"][i], unit or "", int(d["y"][i])] + [f"{v:.6g}" for v in p])
        keep = c["sl"] == "none" and c["algo"] == "fedavg" and c["part"] == PART_SEED and c["split"] in ("paper", "sample")
        keep = keep or (c["head"] == "kan" and c["sl"] == "positional" and c["split"] == "paper" and seed == 0
                        and c["source"] in ("chaoyang", "phneg") and c["part"] == PART_SEED)
        if keep or self.a.keep_weights:
            np.savez(f / "weights.npz", **{f"a{i}": w for i, w in enumerate(r["weights"])})
        al = self.out / "manifests" / f"clients_{c['ds']}_{c['split']}_{c['scheme']}_{c['alpha']}_p{c['part']}.json"
        al.parent.mkdir(exist_ok=True)
        if not al.exists():
            al.write_text(json.dumps(r["clients"]), encoding="utf-8")
        tmp = f / "run.tmp"
        tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        tmp.replace(f / "run.json")
        self.times[(c["ds"], c["backbone"])].append(rec["minutes"])
        print(f"     test {100 * rec['test_acc']:.2f}%  rounds {r['rounds']} (kept {r['best_round']})  {rec['minutes']:.1f} min",
              flush=True)

    def run(self, stages):
        todo = []
        for st, c, _ in plan(stages, self.roots):
            for s in range(self.a.seeds):
                q = dict(c)
                if q["part"] == "seed":
                    q["part"] = PART_SEED + s
                todo.append((st, q, s))
        print(f"{len(todo)} runs in the stages {', '.join(stages)}")
        for ds in self.roots:                         # find a wrong folder now, not in the middle of the night
            if ds in ("chaoyang", "phneg"):
                self.dataset(ds, "paper")
            elif ds == "idc" and not next(Path(self.roots[ds]).rglob("*_class0.png"), None):
                sys.exit(f"idc: no files named <patient>_idx5_..._class0.png below {self.roots[ds]}")
            elif ds == "pcam" and not next(Path(self.roots[ds]).rglob("*split_train_x*"), None):
                sys.exit(f"pcam: camelyonpatch_level_2_split_train_x.h5 not found below {self.roots[ds]}")
        last, failed = None, []
        for i, (st, c, s) in enumerate(todo):
            if st != last:
                print(f"\n=== stage {st}: {STAGES[st]}")
                last = st
            try:
                if c["mu"] == "tuned":
                    c = dict(c, mu=self.tuned_mu(dict(c)))
                if self.result(c, s) is not None:
                    continue
                self.one(c, s)
            except KeyboardInterrupt:
                print("\nStopped. Start the same command again to go on; the run that was interrupted is repeated.")
                return
            except Exception:                         # one failed run must not cost the rest of the night
                failed.append(run_id(c, s))
                print(traceback.format_exc())
                with open(self.out / "errors.csv", "a", encoding="utf-8") as h:
                    csv.writer(h).writerow([failed[-1], traceback.format_exc()])
            left = [q["ds"] for _, q, z in todo[i + 1:] if q["mu"] == "tuned" or self.result(q, z) is None]
            known = {k[0]: np.mean(v) for k, v in self.times.items()}
            if left and all(d in known for d in left):
                print(f"     {len(left)} runs left, about {sum(known[d] for d in left) / 60:.1f} h at the present speed")
        for ds in ("chaoyang", "phneg"):
            if ds in self.roots:
                self.splines(ds)
        report(self.out)
        if failed:
            print(f"{len(failed)} runs failed: {', '.join(failed[:6])}. The reasons are in errors.csv; start the command again "
                  "to repeat them, or send me new_results.zip as it is.")

    def splines(self, ds):
        """Inputs of both KAN layers on test images, and representative learned edge functions (reviewer 1)."""
        src = {"chaoyang": "phneg", "phneg": "chaoyang"}[ds]
        c, f = R(ds, sl="positional", source=src), self.out / f"splines_{ds}.json"
        w = self.folder(c, 0) / "weights.npz"
        if f.exists() or not w.exists():
            return
        eng, d = self.engine(c), self.dataset(ds, "paper")
        z = np.load(w, allow_pickle=False)
        eng.set([z[f"a{i}"] for i in range(len(z.files))])
        edges = np.linspace(-12, 12, 241)
        acc = {k: [] for k in ("projected", "normalised", "second")}
        for i in range(0, len(d["test"]), 64):
            t = {}
            x = eng._prepare(tf.constant(d["X"][d["test"][i:i + 64]]))
            eng.head(eng.base(x, training=False), trace=t)
            for k in acc:
                acc[k].append(t[k].numpy().ravel())
        out = dict(run=run_id(c, 0), bins=edges.tolist(), inputs={}, edges=[])
        for k, v in acc.items():
            v = np.concatenate(v)
            out["inputs"][k] = dict(histogram=np.histogram(v, edges)[0].tolist(), n=int(v.size), mean=float(v.mean()),
                                    sd=float(v.std()), outside_2=float((np.abs(v) > 2).mean()),
                                    outside_4_4=float((np.abs(v) > 4.4).mean()))
        grid = np.linspace(-6, 6, 241).astype(np.float32)
        B, act = bspline(tf.constant(grid)).numpy(), tf.nn.silu(tf.constant(grid)).numpy()
        for layer in ("kan1", "out"):
            cs, cb = eng.head.v[layer + "/spline"].numpy(), eng.head.v[layer + "/base"].numpy()
            norm = np.sqrt((cs ** 2).sum(-1) + cb ** 2)
            order = np.dstack(np.unravel_index(np.argsort(norm.ravel()), norm.shape))[0]
            for q in (1.0, 0.99, 0.95, 0.75, 0.5, 0.25):
                i, j = order[int(round(q * (len(order) - 1)))]
                out["edges"].append(dict(layer=layer, quantile=q, i=int(i), j=int(j), base=float(cb[i, j]),
                                         spline=cs[i, j].tolist(), x=grid[::4].tolist(),
                                         phi=(cb[i, j] * act + B @ cs[i, j])[::4].tolist()))
        f.write_text(json.dumps(out), encoding="utf-8")


def versions():
    load_tf()
    return dict(python=platform.python_version(), tensorflow=tf.__version__, numpy=np.__version__,
                devices=[g.name for g in tf.config.list_physical_devices("GPU")] or ["CPU"], system=platform.system())


# ------------------------------------------------------------------ summary
def label(c):
    sl = {"none": "no SL", "positional": "SL, positional map", "newhead": "SL, new output layer",
          "permuted": "SL, permuted columns", "normstats": "normalisation statistics only"}[c["sl"]]
    if c["source"]:
        sl += f", source {c['source']}"
    al = {"dirichlet": f"alpha {c['alpha']}", "iid": "IID", "groups": "whole cases per client"}[c["scheme"]]
    opt = {"fedavg": "FedAvg", "fedprox": f"FedProx (mu {c['mu']})", "scaffold": "SCAFFOLD", "central": "centralised"}[c["algo"]]
    p = "" if c["part"] == PART_SEED else ", partition seed varies"
    b = "" if c["backbone"] == "mobilenetv2" else c["backbone"] + " + "
    where = "" if c["algo"] == "central" else f"; {al}{p}"
    return f"{b}{c['head']}; {sl}; {opt}{where}" + ("" if c["split"] in ("paper", "sample") else f"; {c['split']} split")


def report(out):
    out = Path(out)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "runs").glob("*/run.json"))]
    if not recs:
        print("no finished runs yet")
        return
    # two designs: the partition of the paper for all seeds, or (stage alpha) partition seed 42 + training seed
    fixed, moving, G = defaultdict(dict), defaultdict(dict), {}
    for r in recs:
        c = dict(r["config"])
        part = c.pop("part")
        k = json.dumps(c, sort_keys=True)
        if part == PART_SEED:
            fixed[k][r["seed"]] = r
        if part == PART_SEED + r["seed"]:
            moving[k][r["seed"]] = r
    for k in set(fixed) | set(moving):
        both = len(moving.get(k, {})) > 1
        if both:
            G[json.dumps(dict(json.loads(k), part="varies"), sort_keys=True)] = moving[k]
        if k in fixed and (len(fixed[k]) > 1 or not both):
            G[json.dumps(dict(json.loads(k), part=PART_SEED), sort_keys=True)] = fixed[k]

    def ms(v, f=1):
        v = np.array(v, float)
        return f"{v.mean():.{f}f} ± {v.std(ddof=1):.{f}f}" if len(v) > 1 else f"{v[0]:.{f}f}"
    lines, rows = ["# Summary of the finished runs", "", "Accuracy: test accuracy (%) at the round kept by validation. "
                   "Rounds: communication rounds executed (epochs for centralised). Mean ± SD over seeds.", ""], []
    for ds in DATASETS:
        g = [(json.loads(k), v) for k, v in G.items() if json.loads(k)["ds"] == ds]
        if not g:
            continue
        ref = {(c["split"], c["scheme"], c["alpha"], c["part"], c["head"], c["backbone"]): v for c, v in g
               if c["sl"] == "none" and c["algo"] == "fedavg"}
        lines += [f"## {ds}", "", "| configuration | seeds | accuracy | rounds | payload (GB) | "
                  "rounds saved against FedAvg without SL, same seed (95% interval) |", "|---|---|---|---|---|---|"]
        for c, v in sorted(g, key=lambda q: (q[0]["split"], q[0]["part"] != PART_SEED, q[0]["head"], q[0]["algo"], q[0]["sl"])):
            S = sorted(v)
            b = ref.get((c["split"], c["scheme"], c["alpha"], c["part"], c["head"], c["backbone"]))
            diff = ""
            if b and b is not v and c["algo"] != "central":
                q = np.array([b[s]["rounds_executed"] - v[s]["rounds_executed"] for s in S if s in b], float)
                if len(q) > 1:
                    h = T975.get(len(q) - 1, 1.96) * q.std(ddof=1) / math.sqrt(len(q))
                    diff = f"{q.mean():.1f} ({q.mean() - h:.1f} to {q.mean() + h:.1f})"
            acc = [100 * v[s]["test_acc"] for s in S]
            has = sum(map(sum, v[S[0]]["confusion"])) > 0
            rd, gb = [v[s]["rounds_executed"] for s in S], np.mean([v[s]["payload_bytes"] for s in S]) / 1e9
            lines.append(f"| {label(c)} | {len(S)} | {ms(acc, 2) if has else '-'} | {ms(rd)} | {gb:.2f} | {diff} |")
            rows.append([ds, label(c), len(S), *(f"{x:.4f}" for x in (np.mean(acc), np.std(acc, ddof=1) if len(S) > 1 else 0)),
                         f"{np.mean(rd):.2f}", f"{np.std(rd, ddof=1) if len(S) > 1 else 0:.2f}", f"{gb:.4f}",
                         " ".join(f"{x:.2f}" for x in acc), " ".join(map(str, rd))])
        lines.append("")
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["dataset", "configuration", "seeds", "accuracy_mean", "accuracy_sd", "rounds_mean", "rounds_sd",
                    "payload_gb", "accuracy_by_seed", "rounds_by_seed"])
        w.writerows(rows)
    z = out.parent / "new_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as h:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".csv", ".md") and "cache" not in p.parts:
                h.write(p, p.relative_to(out))
    print("\n" + "\n".join(lines))
    print(f"{len(recs)} finished runs. Send this file: {z.resolve()} ({z.stat().st_size / 1e6:.1f} MB, no images and no weights)")


# ------------------------------------------------------------------ self-test
def check(verbose=True):
    """Checks the implementation against the numbers printed in the paper and against independent calculations."""
    load_tf()
    ok = []

    def test(name, good):
        ok.append(bool(good))
        if verbose:
            print(f"  {'ok  ' if good else 'FAIL'} {name}", flush=True)
    print(f"self-test with TensorFlow {tf.__version__}, devices {versions()['devices']}")
    # parameter counts of the paper (three classes)
    want = {"kan": 239680, "mlp572": 239731, "dense1024": 1314819, "proj": 164355, "proj_ln": 164611,
            "mlp64": 172675, "spline": 231296}
    test("head sizes agree with the paper", all(Head(k, 1280, 3).n_params() == v for k, v in want.items()))
    # spline basis
    x = np.linspace(-6, 6, 2401).astype(np.float32)
    B = bspline(tf.constant(x)).numpy()
    test("spline basis sums to one on [-2, 2] and is zero beyond 4.4",
         np.allclose(B[np.abs(x) < 1.999].sum(1), 1, atol=1e-5) and np.all(B[np.abs(x) > 4.4001] == 0) and B.shape[1] == 8)
    # client allocation
    y = np.repeat([0, 1, 2, 3], [1111, 842, 1404, 664])
    p = allocate(y, 4, "dirichlet", 0.5, 42)
    q = allocate(y, 4, "dirichlet", 0.5, 42)
    i = allocate(y, 4, "iid", 0.5, 42)
    test("client allocation is complete, repeatable and has at least 10 images per client",
         sorted(np.concatenate(p)) == list(range(len(y))) and all(np.array_equal(a, b) for a, b in zip(p, q))
         and min(map(len, p)) >= 10)
    test("IID allocation gives every client the same class proportions",
         max(np.ptp([np.mean(y[a] == c) for a in i]) for c in range(4)) < 0.005)
    # transfer rule
    names, ax = ["body", "out/base", "out/spline"], {"out/base": 1, "out/spline": 1}
    rng = np.random.default_rng(0)
    s4 = [rng.normal(size=(5, 5)), rng.normal(size=(6, 4)), rng.normal(size=(6, 4, 8))]
    d3 = [np.zeros((5, 5)), np.zeros((6, 3)), np.zeros((6, 3, 8))]
    a = transfer(s4, d3, names, ax, class_map("positional", 4, 3, 0))
    b = transfer(s4, d3, names, ax, class_map("newhead", 4, 3, 0))
    pi = class_map("permuted", 4, 3, 1)
    c = transfer(s4, d3, names, ax, pi)
    s3 = [s4[0], s4[1][:, :3], s4[2][:, :3]]
    e = transfer(s3, [np.zeros((5, 5)), np.ones((6, 4)), np.ones((6, 4, 8))], names, ax, class_map("positional", 3, 4, 0))
    test("transfer: slice, expand, new output layer and permuted columns",
         np.array_equal(a[2], s4[2][:, :3]) and np.array_equal(a[0], s4[0]) and not b[1].any() and np.array_equal(b[0], s4[0])
         and all(pi[j] != j for j in range(3)) and all(np.array_equal(c[2][:, j], s4[2][:, pi[j]]) for j in range(3))
         and np.array_equal(e[1][:, :3], s3[1]) and np.all(e[1][:, 3] == 1))
    # small end-to-end run with random weights
    n, size = 96, 64
    yy = np.arange(n) % 3
    X = rng.integers(0, 60, (n, size, size, 3)).astype(np.uint8)
    for k in range(3):
        X[yy == k, :, :, k] += 150
    d = dict(ds="phneg", split="synthetic", K=3, classes=["a", "b", "c"], X=X, y=yy.astype(np.int32),
             names=[str(k) for k in range(n)], train=np.arange(72), test=np.arange(72, n), groups=None)
    eng = Engine("mobilenetv2", "kan", 3, size=size)
    test("KMNetV2 has 2,497,664 parameters, 2,463,552 of them trainable", (eng.p_all, eng.p_tr) == (2497664, 2463552))
    w0 = [np.asarray(v).copy() for v in make_backbone("mobilenetv2", None, size).weights] + eng.head.initial(0)
    quiet = dict(seed=0, max_rounds=2, patience=2, epochs=1, log=lambda *_: None)
    r = {m: train(eng, d, w0, algo=m, mu=1.0, **quiet) for m in ("fedavg", "fedprox", "scaffold", "central")}
    again = train(eng, d, w0, algo="fedavg", **quiet)

    def dist(u, v):
        return math.sqrt(sum(float(((a_ - b_) ** 2).sum()) for a_, b_, t in zip(u, v, eng.is_tr) if t))
    loss = {m: [h["train_loss"] for h in v["history"]] for m, v in r.items()}
    tol = 1e-2 if tf_has_gpu() else 1e-4
    test("SCAFFOLD equals FedAvg in the first round (its control variates start at zero) and differs afterwards",
         abs(loss["scaffold"][0] - loss["fedavg"][0]) < tol and abs(loss["scaffold"][1] - loss["fedavg"][1]) > 1e-3)
    ref = dist(r["fedavg"]["weights"], w0)
    test("FedProx and centralised training give other weights than FedAvg", ref > 0 and all(
        dist(r["fedavg"]["weights"], r[m]["weights"]) > 1e-3 * ref for m in ("fedprox", "central")))
    test("a repeated run gives the same result", abs(loss["fedavg"][1] - [h["train_loss"] for h in again["history"]][1]) < 10 * tol)
    print("self-test passed" if all(ok) else "SELF-TEST FAILED: do not start the runs; send me this output")
    return all(ok)


# ------------------------------------------------------------------ command line
def main(argv=None):
    for f in (sys.stdout, sys.stderr):
        if hasattr(f, "reconfigure"):
            f.reconfigure(errors="replace")           # consoles that cannot show every character
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["check", "run", "report", "stages"])
    for k in DATASETS:
        p.add_argument(f"--{k}", metavar="DIR", help=f"folder of {k}")
    p.add_argument("--stages", default="core", help="core, all, or names separated by commas")
    p.add_argument("--seeds", type=int, default=3, help="seeds per configuration (default 3; raise it later to add runs)")
    p.add_argument("--out", default="results", help="folder for the results (default: results)")
    p.add_argument("--source-images", type=int, default=4021, help="stage sources: images taken from IDC and PCamV1")
    p.add_argument("--max-train", type=int, default=20000, help="stage grouped: training images (0 = all)")
    p.add_argument("--max-test", type=int, default=20000, help="stage grouped: test images (0 = all)")
    p.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--epochs", type=int, default=LOCAL_EPOCHS)
    p.add_argument("--bn", default=BN, help="batch normalisation: momentum of the moving averages (default 0.9), or fixed for the "
                                           "statistics of the ImageNet weights")
    p.add_argument("--keep-weights", action="store_true", help="keep the weights of every run")
    p.add_argument("--image-size", type=int, default=IMG, help=argparse.SUPPRESS)
    p.add_argument("--min-client", type=int, default=MIN_CLIENT, help=argparse.SUPPRESS)
    p.add_argument("--weights", default="imagenet", help=argparse.SUPPRESS)
    p.add_argument("--skip-check", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    globals()["MIN_CLIENT"] = a.min_client
    if a.command == "stages":
        for k, v in STAGES.items():
            print(f"{k:11s} {'core' if k in CORE else '    '}  {v}")
        return 0
    if a.command == "check":
        return 0 if check() else 1
    if a.command == "report":
        report(a.out)
        return 0
    names = CORE if a.stages == "core" else list(STAGES) if a.stages == "all" else a.stages.split(",")
    for s in names:
        if s not in STAGES:
            p.error(f"unknown stage {s}; choose from {', '.join(STAGES)}")
    if a.bn != "fixed":
        try:
            assert 0 <= float(a.bn) < 1
        except (AssertionError, ValueError):
            p.error("--bn: fixed, or a number from 0 to below 1")
    if "norm" in names and (a.bn == "fixed" or float(a.bn) < 0.99):
        names.remove("norm")
        print("stage norm left out: it makes sense only where the averages follow slowly, for example with --bn 0.999")
    if not (a.chaoyang and a.phneg):
        p.error("--chaoyang and --phneg are needed: each is the source of the other")
    if a.seeds < 3:
        p.error("at least 3 seeds: the source model is the median of three")
    if not a.skip_check and not check():
        return 1
    if not tf_has_gpu():
        print("No GPU found: on a processor the runs would take weeks. On Windows, TensorFlow sees the GPU only up to version "
              "2.10, or inside WSL2; Colab and Kaggle offer one.")
    Lab(a).run(names)
    return 0


def tf_has_gpu():
    return bool(load_tf().config.list_physical_devices("GPU"))


if __name__ == "__main__":
    sys.exit(main())
