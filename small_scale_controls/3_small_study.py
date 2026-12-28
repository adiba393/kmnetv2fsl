#!/usr/bin/env python3
"""
Small-scale controls for KMNetV2-FSL on public images. Runs on a computer without a GPU.

Same network, transfer rule, client allocation, optimiser settings, augmentation and stopping rule as 2_run_controls.py
(Section III and Table IV of the paper). Smaller: 1,000 training images, four clients, 96 x 96 pixels.

    CRC    CRC-VAL-HE-7K, nine tissue classes of colorectal tissue: main target
           training pool 1,000 patches, test set 2,000 others (the file names give no patient)
    PCam   PatchCamelyon, two classes: source for CRC, and second target with CRC as its source
           training pool: 1,000 patches of the official validation partition; test set: 4,000 patches of the official
           test partition (no slide in common)

Fixed on 25 December 2026 after a pilot that looked at the reference alone (FedAvg from ImageNet weights, seed 0), before any
run with shared learning, another optimiser or another head: the pool, the number of clients, the momentum BN below, and
CRC as main target, because the reference improves there over several rounds, while on 1,000 or 2,000 PCam patches it is at
its best after the first two. At 19:00, when only runs of the reference had finished, four groups were added: a source that had
itself started from the target ("informed", as the submitted text had described it for Chaoyang by mistake), the dense head with
and without the transfer, pooled training, and the transfer of the normalisation statistics alone. At 20:00, after the first
seven runs with transfer on CRC, the order was changed and 14 runs of the later groups were dropped, to finish in one night:
the transfer to PCam and the momentum 0.999 of MobileNetV2 in Keras now come earlier; the dense head is trained without
transfer only; two MLP arms have three seeds. At 21:30, with five seeds of all transfer arms finished in both directions, the
intervals of the rounds were too wide to decide whether the transfer shortens training: five more seeds were added for the
reference and the proposed transfer in both directions. At 23:30, three runs with the momentum 0.999 had shown a test accuracy of 37 to 59% instead of 91%: with so few
steps per round the averages stay far behind. The other runs with 0.999 were dropped. The same comparison was tried with fixed
normalisation statistics (backbone called with training=False) and given up at 23:45 after five runs: training was unstable (72
to 79% on CRC, chance level in most rounds on PCam), so that these runs say nothing about the transfer. On 26 December the
pooled training was dropped before any of its runs had started. What is finished is reported in full.

Second batch, planned on 26 December 2026 at 18:10, after the first batch had been analysed (see jobs2 and analysis_plan.txt): the
four configurations of the paper's ablation, pooled training included; other degrees of heterogeneity, FedProx, SCAFFOLD and an
informed source on PCam as well; a third dataset as a further source; DenseNet121 and VGG19 on PCam. At 18:20 the authors' own script became available. In it the
spline coefficients start at zero, whereas the first batch had started them at random (standard deviation 0.05), because the paper
does not say how. After two runs with zeros (CRC, seeds 0 and 1), whose accuracy after the first round was 3 to 6 points higher, all
comparisons with a KAN head were planned again with zeros (head "kan0", 18:45). The runs of the first batch stay in the results.
The queue is worked through in a fixed order until the morning of 27 December; what is finished by then is reported in full.

    python 3_small_study.py prepare --raw FOLDER      reads the downloads once (their names are in FILES below)
    python 3_small_study.py prepare3 --raw FOLDER     the same for the third dataset
    python 3_small_study.py run                       trains; stop and start it as you like, or start it in two windows
    python 3_small_study.py extras                    afterwards: more PCam patches, inputs and learned functions of the KAN head
    python 3_small_study.py list                      what is finished
"""
import argparse
import csv
import gzip
import importlib.util
import json
import os
import re
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("controls", HERE / "2_run_controls.py")
k = importlib.util.module_from_spec(_s)
_s.loader.exec_module(k)

FILES = {
    "Zenodo record 2546921 (PatchCamelyon, MIT licence)": [
        "camelyonpatch_level_2_split_valid_x.h5.gz", "camelyonpatch_level_2_split_valid_y.h5.gz",
        "camelyonpatch_level_2_split_valid_meta.csv", "camelyonpatch_level_2_split_test_x.h5.gz",
        "camelyonpatch_level_2_split_test_y.h5.gz", "camelyonpatch_level_2_split_test_meta.csv"],
    "Zenodo record 1214456 (Kather et al., CC BY 4.0)": ["CRC-VAL-HE-7K.zip"],
    "Zenodo record 53169 (Kather et al. 2016, CC BY 4.0), third dataset": ["Kather_texture_2016_image_tiles_5000.zip"],
    "MobileNetV2 weights for ImageNet, as used by Keras": ["mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"],
    "the same for the backbone comparison": ["densenet121_weights_tf_dim_ordering_tf_kernels_notop.h5",
                                             "vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5"],
}
WEIGHTS = "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
OTHER_WEIGHTS = {"densenet121": "densenet121_weights_tf_dim_ordering_tf_kernels_notop.h5",
                 "vgg19": "vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5"}

# ---- fixed before the main runs ----
SIZE, POOL, CLIENTS = 96, 1000, 4
N_TEST = {"pcam": 4000, "crc": 2000, "k16": 2000}
N_CURVE = 1000                           # test images for the curve per round ...
CURVE_ROUNDS = {"crc": 8, "pcam": 6, "k16": 8}     # ... of at least so many rounds
SEEDS, FEW, MORE, TEN = range(5), range(3), range(5, 10), range(10)
# Momentum of the batch-normalisation moving averages. Keras uses 0.999 in MobileNetV2: with about 2,200 steps per client and
# round (PCamV1 in the paper) the averages then follow the data by 1 - 0.999^2200 = 89% in every round. Here a client makes
# about 24 steps per round, for which 0.999 would give 2%; 0.9 gives 1 - 0.9^24 = 92%, the same as in the large runs.
BN = 0.9
CLASSES = {"pcam": ["NM", "PM"], "crc": ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"],
           "k16": ["TUMOR", "STROMA", "COMPLEX", "LYMPHO", "DEBRIS", "MUCOSA", "ADIPOSE", "EMPTY"]}
OTHER = {"pcam": "crc", "crc": "pcam"}
THIRD = True                             # False: leave out the third dataset
EXTRA = False                            # True: also one Adam for all clients, the third dataset as target, more seeds


# ------------------------------------------------------------------ data
def prepare(raw, out):
    import h5py
    from PIL import Image
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, y, name, wsi, part = [], [], [], [], []
    for p, n, role in (("valid", POOL, "train"), ("test", N_TEST["pcam"], "test")):
        base = f"camelyonpatch_level_2_split_{p}"
        for q in ("x", "y"):
            f = out / f"{base}_{q}.h5"
            if not f.exists():
                with gzip.open(raw / f"{base}_{q}.h5.gz", "rb") as a, open(f, "wb") as b:
                    shutil.copyfileobj(a, b, 1 << 24)
        with h5py.File(out / f"{base}_y.h5", "r") as h:
            yy = np.asarray(h["y"]).reshape(-1).astype(np.int32)
        idx = k.stratified_take(yy, n, np.random.default_rng([k.PART_SEED, len(yy), n]))
        with h5py.File(out / f"{base}_x.h5", "r") as h:
            X.append(np.stack([h["x"][i] for i in idx]).astype(np.uint8))
        with open(raw / f"{base}_meta.csv", encoding="utf-8") as h:
            w = [r["wsi"] for r in csv.DictReader(h)]
        assert len(w) == len(yy)
        y.append(yy[idx]); name += [f"{p}/{i}" for i in idx]; wsi += [w[i] for i in idx]; part += [role] * n
    pc = dict(X=np.concatenate(X), y=np.concatenate(y), names=np.array(name), groups=np.array(wsi), part=np.array(part))
    a, b = set(pc["groups"][pc["part"] == "train"]), set(pc["groups"][pc["part"] == "test"])
    print(f"PCam: {len(a)} slides in the training pool, {len(b)} in the test set, {len(a & b)} in both; mean colour",
          pc["X"].reshape(-1, 3).mean(0).round(1))
    np.savez(out / "pcam.npz", **pc)
    shutil.copy(raw / "camelyonpatch_level_2_split_valid_meta.csv", out)
    with zipfile.ZipFile(raw / "CRC-VAL-HE-7K.zip") as z:
        files = sorted(n for n in z.namelist() if n.lower().endswith(".tif"))
        lab = np.array([CLASSES["crc"].index(n.split("/")[-2]) for n in files], np.int32)
        rng = np.random.default_rng([k.PART_SEED, len(lab)])
        tr = k.stratified_take(lab, POOL, rng)
        rest = np.setdiff1d(np.arange(len(lab)), tr)
        te = rest[k.stratified_take(lab[rest], N_TEST["crc"], rng)]
        keep = np.concatenate([tr, te])
        im = []
        for i in keep:
            with z.open(files[i]) as h:
                im.append(np.asarray(Image.open(h).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8))
    cr = dict(X=np.stack(im), y=lab[keep], names=np.array([files[i].split("/")[-1] for i in keep]),
              groups=np.array([""] * len(keep)), part=np.array(["train"] * len(tr) + ["test"] * len(te)))
    print("CRC: images per class", np.bincount(lab).tolist(), "pool", np.bincount(cr["y"][:POOL]).tolist(), "mean colour",
          cr["X"].reshape(-1, 3).mean(0).round(1))
    np.savez(out / "crc.npz", **cr)


def prepare3(raw, out):
    """K16: 5,000 tiles of colorectal tissue in eight classes (150 x 150 pixels), pool and test set drawn as for CRC."""
    from PIL import Image
    C = CLASSES["k16"]
    with zipfile.ZipFile(Path(raw) / "Kather_texture_2016_image_tiles_5000.zip") as z:
        files = sorted(n for n in z.namelist() if n.lower().endswith(".tif") and not n.startswith("__MACOSX"))
        lab = np.array([C.index(n.split("/")[-2].split("_", 1)[1]) for n in files], np.int32)
        rng = np.random.default_rng([k.PART_SEED, len(lab)])
        tr = k.stratified_take(lab, POOL, rng)
        rest = np.setdiff1d(np.arange(len(lab)), tr)
        te = rest[k.stratified_take(lab[rest], N_TEST["k16"], rng)]
        keep, im = np.concatenate([tr, te]), []
        for i in keep:
            with z.open(files[i]) as h:
                im.append(np.asarray(Image.open(h).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8))
    r = dict(X=np.stack(im), y=lab[keep], names=np.array([files[i].split("/")[-1] for i in keep]),
             groups=np.array([""] * len(keep)), part=np.array(["train"] * len(tr) + ["test"] * len(te)))
    print("K16: images per class", np.bincount(lab).tolist(), "pool", np.bincount(r["y"][:POOL]).tolist(), "mean colour",
          r["X"].reshape(-1, 3).mean(0).round(1))
    np.savez(Path(out) / "k16.npz", **r)


def load(ds, out):
    z = np.load(Path(out) / f"{ds}.npz", allow_pickle=False)
    tr, te = np.flatnonzero(z["part"] == "train"), np.flatnonzero(z["part"] == "test")
    y = z["y"].astype(np.int32)
    curve = te[k.stratified_take(y[te], N_CURVE, np.random.default_rng(1))]
    return dict(ds=ds, K=CLIENTS, classes=CLASSES[ds], X=z["X"], y=y, names=z["names"], groups=z["groups"], train=tr, test=te,
                curve=curve)


# ------------------------------------------------------------------ training: k.train with a test curve
def by_hospital(g):
    """Clients that are not simulated: the slides of PCam's training pool come from two hospitals (Bejnordi et al., JAMA 2017, Table 1:
    170 training slides from Nijmegen, 100 without and 70 with metastases, and 100 from Utrecht, 60 and 40). The hospital follows from
    the number of the slide; the stain agrees for 53 of the 54 slides of the pool (more red than blue: Nijmegen; the reverse: Utrecht).
    Clients 1 and 2: Nijmegen; 3 and 4: Utrecht. Whole slides, the largest first, each to the smaller client of its hospital."""
    m = [re.fullmatch(r"camelyon16_train_(normal|tumor)_(\d+)", s) for s in g]
    nijmegen = np.array([int(x[2]) <= (100 if x[1] == "normal" else 70) for x in m])
    out = []
    for h in (True, False):
        i = np.flatnonzero(nijmegen == h)
        out += [i[p] for p in k.allocate(np.zeros(len(i), int), 2, "groups", None, 0, groups=g[i])]
    return out


def train(eng, d, w0, *, seed, algo, mu, scheme, alpha, part, log=print):
    """As k.train. In addition the global model is scored on 1,000 test images after every round, for the curves only, and
    a run that stops early goes on to round 8 (PCam: 6) to complete its curve; the checkpoint and the number of rounds are those
    of the stopping rule and do not change by this. algo 'central' pools the clients' training images, keeps the optimiser state and
    is evaluated after every epoch, without a test curve. algo 'central3' pools them too, but is evaluated after every three
    epochs, with the validation images, the stopping rule and the test curve of the federated runs: one step of its history then
    corresponds to one round."""
    X, y, pool, tf = d["X"], d["y"], d["train"], k.tf
    parts = by_hospital(d["groups"][pool]) if scheme == "hospital" else k.allocate(y[pool], d["K"], scheme, alpha, part)
    shards = [pool[p] for p in parts]
    pairs = [k.hold_out(s, y, [part, j]) for j, s in enumerate(shards)]
    tr, va = [p[0] for p in pairs], [p[1] for p in pairs]
    central, pooled = algo == "central", algo in ("central", "central3")
    if pooled:
        tr = [np.sort(np.concatenate(tr))]
    n_k = np.array([len(t) for t in tr], float)
    share = n_k / n_k.sum()
    tidx = [i for i, t in enumerate(eng.is_tr) if t]
    zeros = [np.zeros(tuple(v.shape), np.float32) for v in eng.tvars]
    c_glob, c_loc = [z.copy() for z in zeros], [[z.copy() for z in zeros] for _ in tr]
    for v, z in zip(eng.corr, zeros):
        v.assign(z)
    va_all = np.concatenate(va)

    def score(W):
        eng.set(W)
        ok = eng.predict(X, va_all).argmax(1) == y[va_all]
        if central:
            return float(ok.mean()), None
        cut = np.cumsum([len(v) for v in va])[:-1]
        accs = [float(o.mean()) for o in np.split(ok, cut)]
        return float(np.mean(accs)), float((eng.predict(X, d["curve"]).argmax(1) == y[d["curve"]]).mean())

    W = [np.array(a, np.float32) for a in w0]
    v0, t0_ = score(W)
    hist, best, best_w, best_r, wait, stop = [dict(round=0, val_acc=v0, test_acc=t0_)], -1.0, W, 0, 0, None
    r = 0
    eng.reset_optimiser()
    while (stop is None or (r < CURVE_ROUNDS[d["ds"]] and not central)) and r < k.MAX_ROUNDS:
        r += 1
        t0, new, dc, loss, acc, steps = time.time(), [np.zeros_like(a) for a in W], None, 0.0, 0.0, 0
        for c, idx in enumerate(tr):
            eng.set(W)
            if pooled or algo == "fedavg-oneadam":          # the optimiser keeps its state from client to client
                for v in eng.gsum:
                    v.assign(k.tf.zeros_like(v))
            else:
                eng.reset_optimiser()
            for v, i in zip(eng.ref, tidx):
                v.assign(W[i])
            if algo == "scaffold":
                for v, a, b in zip(eng.corr, c_glob, c_loc[c]):
                    v.assign(a - b)
            ns = 0
            for e in range(1 if central else k.LOCAL_EPOCHS):
                order = np.random.default_rng([seed, r, c, e]).permutation(idx)
                for b in range(0, len(order), k.BATCH):
                    j = order[b:b + k.BATCH]
                    l_, a_ = eng.step(X[j], y[j], k.seed_pair(1, seed, r, c, e, b), k.seed_pair(2, seed, r, c, e, b),
                                      np.float32(k.LR), np.float32(mu if algo == "fedprox" else 0.0))
                    loss, acc, steps, ns = loss + float(l_), acc + float(a_), steps + 1, ns + 1
            for i, a in enumerate(eng.get()):
                new[i] += (share[c] * a).astype(np.float32)
            if algo == "scaffold":
                ck = [np.asarray(v) / ns for v in eng.gsum]
                diff = [share[c] * (a - b) for a, b in zip(ck, c_loc[c])]
                dc = diff if dc is None else [a + b for a, b in zip(dc, diff)]
                c_loc[c] = ck
        if algo == "scaffold":
            c_glob = [(a + b).astype(np.float32) for a, b in zip(c_glob, dc)]
        W = new
        m, tc = score(W)
        hist.append(dict(round=r, val_acc=m, test_acc=tc, train_loss=loss / steps, train_acc=acc / steps,
                         seconds=round(time.time() - t0, 1)))
        mark = ""
        if stop is None:
            if m > best + 1e-9:
                best, best_w, best_r, wait, mark = m, W, r, 0, " *"
            else:
                wait += 1
                if wait >= k.PATIENCE:
                    stop, mark = r, " stop"
        log(f"      round {r:3d}  train {acc / steps:.3f}  val {m:.3f}  test {tc or 0:.3f}{mark}  {hist[-1]['seconds']:.0f} s", flush=True)
    eng.set(best_w)
    return dict(weights=best_w, probs=eng.predict(X, d["test"]), history=hist, best_round=best_r, rounds=stop or r,
                best_val=best, clients=[dict(train=len(t), val=len(v),
                                             per_class=np.bincount(y[np.r_[t, v]], minlength=eng.C).tolist()) for t, v in pairs])


# ------------------------------------------------------------------ list of runs, most important first
def R(ds, head="kan", sl="none", algo="fedavg", mu=None, scheme="dirichlet", alpha=0.5, part=42, bn=BN, src=None, bb=None):
    c = dict(ds=ds, head=head, sl=sl, algo=algo, mu=mu, scheme=scheme, alpha=alpha, part=part, bn=bn)
    if src:
        c["src"] = src                       # source other than the usual one
    if bb:
        c["bb"] = bb                         # backbone other than MobileNetV2
    return c


def source_of(c):
    """The run whose model starts a run with transfer. "informed": this source had itself been started from a model of the target,
    as the source of Chaoyang in the paper (stage T4)."""
    return R(c.get("src") or OTHER[c["ds"]], head=c["head"], bn=c["bn"], sl="positional" if c["sl"] == "informed" else "none")


def rid(c, s):
    a = f"a{c['alpha']}" if c["scheme"] == "dirichlet" else c["scheme"]
    m = f"-mu{c['mu']}" if c["algo"] == "fedprox" else ""
    b = "" if c["bn"] == BN else f"__bn{c['bn']}"
    f = f"-from-{c['src']}" if c.get("src") else ""
    g = f"{c['bb']}-" if c.get("bb") else ""
    return f"{c['ds']}__{g}{c['head']}__sl-{c['sl']}{f}__{c['algo']}{m}__{a}-p{c['part']}{b}__s{s}"


def jobs():
    J = []

    def add(group, c, seeds=SEEDS):
        J.extend((group, dict(c), s) for s in seeds)
    add("base", R("crc")); add("base", R("pcam"))
    for m in ("positional", "newhead", "permuted"):
        add("columns", R("crc", sl=m))
    for m in ("positional", "newhead", "permuted"):
        add("columns on PCam", R("pcam", sl=m))
    for mu in k.PROX_GRID:
        add("optimisers", R("crc", algo="fedprox", mu=mu), [0])
    add("optimisers", R("crc", algo="fedprox", mu="tuned"), [s for s in SEEDS if s])
    add("optimisers", R("crc", algo="scaffold"))
    for c in (R("crc"), R("pcam"), R("pcam", sl="positional"), R("crc", sl="positional")):
        add("more seeds", c, MORE)
    add("informed", R("crc", sl="informed"))
    add("bn", R("crc", bn=0.999), FEW)
    for ds, sl, seeds in (("crc", "none", FEW), ("pcam", "none", [0]), ("pcam", "positional", [0])):
        add("fixed statistics", R(ds, sl=sl, bn="fixed"), seeds)

    def alpha(sch, a):                                       # the client allocation changes with the seed
        for s in FEW:
            add("alpha", R("crc", scheme=sch, alpha=a, part=42 + s), [s])
            add("alpha", R("crc", sl="positional", scheme=sch, alpha=a, part=42 + s), [s])
    alpha("dirichlet", 0.1)
    alpha("iid", 0.5)
    add("mlp", R("crc", head="mlp572"))
    for h in ("dense1024", "spline", "proj_ln", "proj"):
        add("heads", R("crc", head=h), FEW)
    alpha("dirichlet", 1.0)
    add("mlp", R("pcam", head="mlp572"), FEW)
    add("mlp", R("crc", head="mlp572", sl="positional"), FEW)
    return jobs2() + J                       # the second batch first; what is finished of the first one is kept


def jobs2():
    """Second batch (26 December). All KAN heads start with spline coefficients of zero (kan0), as in the authors' script."""
    J = []

    def add(group, c, seeds):
        J.extend((group, dict(c), s) for s in seeds)
    D, H, both = "dense1024", "kan0", ("pcam", "crc")

    def alpha(seeds, levels, parts):                         # the client allocation changes with the seed
        for s in seeds:
            for ds in both:
                for sch, a in levels:
                    for sl in ("none", "positional"):
                        add("heterogeneity", R(ds, head=H, sl=sl, scheme=sch, alpha=a, part=42 + s), [s] if s in parts else [])
    three = (("dirichlet", 0.1), ("dirichlet", 1.0), ("iid", 0.5))
    # 1. reference and shared learning; dense head with and without shared learning; pooled training: the ablation of the paper
    for seeds in (SEEDS, MORE):
        for sl in ("none", "positional"):
            for ds in both[::-1]:
                add("ablation", R(ds, head=H, sl=sl), seeds)
    for sl in ("none", "positional"):
        for ds in both:
            add("ablation", R(ds, head=D, sl=sl), TEN)
    # 2. what is transferred
    for m in ("newhead", "permuted"):
        for ds in both:
            add("columns", R(ds, head=H, sl=m), SEEDS)
    # 3. MLP head of equal size, without and with shared learning
    for sl in ("none", "positional"):
        for ds in both:
            add("mlp", R(ds, head="mlp572", sl=sl), SEEDS)
    for ds in both:
        add("ablation", R(ds, head=D, algo="central3"), SEEDS)
    # 4. a source that had itself started from the target
    for ds in both:
        add("informed", R(ds, head=H, sl="informed"), SEEDS)
    # 5. heterogeneity
    alpha(FEW, three, FEW)
    # 5b. clients that are hospitals (added on 26 December, 20:15, before any run of it)
    for sl in ("none", "positional"):
        add("hospitals", R("pcam", head=H, sl=sl, scheme="hospital"), SEEDS)
    # 6. other optimisers; one Adam state handed from client to client, as in the authors' script
    for ds in both:                                          # mu as chosen in the first batch on CRC (validation, seed 0)
        add("optimisers", R(ds, head=H, algo="scaffold"), SEEDS)
        add("optimisers", R(ds, head=H, algo="fedprox", mu=0.01), SEEDS)
    if EXTRA:
        for ds in both:
            add("one Adam for all clients", R(ds, head=H, algo="fedavg-oneadam"), SEEDS)
    # 7. a third dataset as a further source, and as target
    if THIRD:
        add("third dataset", R("k16", head=H), SEEDS)
        for ds in both:
            add("third dataset", R(ds, head=H, sl="positional", src="k16"), SEEDS)
    # 8. the backbone comparison of the paper (dense head, no shared learning); MobileNetV2 exists
    for bb in ("densenet121", "vgg19"):
        add("backbones", R("pcam", head=D, bb=bb), FEW)
    if not EXTRA:
        return J
    # 9. where time allows: the third dataset as target, more seeds
    if THIRD:
        for src in both:
            add("third dataset", R("k16", head=H, sl="positional", src=src), SEEDS)
    alpha((3, 4), three, (3, 4))
    for ds in both:
        add("ablation", R(ds, head=D, algo="central3"), MORE)
        for m in ("newhead", "permuted"):
            add("columns", R(ds, head=H, sl=m), MORE)
    return J


class Study:
    def __init__(self, data, out, pool=None):
        self.dir, self.out = Path(data), Path(out)
        (self.out / "runs").mkdir(parents=True, exist_ok=True)
        self.data, self.eng, self.w_img = {}, {}, {}

    def d(self, ds):
        if ds not in self.data:
            self.data[ds] = load(ds, self.dir)
        return self.data[ds]

    def engine(self, head, C, bn=BN, bb="mobilenetv2"):
        if (head, C, bn, bb) not in self.eng:
            if bb != "mobilenetv2":                     # large: keep one at a time
                self.eng = {q: e for q, e in self.eng.items() if q[3] == "mobilenetv2"}
            self.eng[(head, C, bn, bb)] = k.Engine(bb, head, C, SIZE, bn=bn)
        return self.eng[(head, C, bn, bb)]

    def imagenet(self, bb="mobilenetv2"):
        if bb not in self.w_img:
            b = k.make_backbone(bb, None, SIZE)
            b.load_weights(str(self.dir / OTHER_WEIGHTS.get(bb, WEIGHTS)))
            self.w_img[bb] = [np.asarray(v).copy() for v in b.weights]
        return self.w_img[bb]

    def path(self, c, s):
        return self.out / "runs" / rid(c, s)

    def result(self, c, s):
        f = self.path(c, s) / "run.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def tuned(self, ds, head):
        """mu of FedProx: best validation accuracy at seed 0, fewer rounds decide a tie. None while a run is missing."""
        res = []
        for m in k.PROX_GRID:
            r = self.result(R(ds, head=head, algo="fedprox", mu=m), 0)
            if r is None:
                return None
            res.append((-r["best_val_acc"], r["rounds"], m))
        return min(res)[2]

    def done(self, c, s):
        """Finished. A model that another run starts from, or that the analyses after the training need, counts only with its
        weights: a result that was brought along without them is computed again (it comes out the same)."""
        if self.result(c, s) is None:
            return False
        need = (c["head"] in ("kan0", "dense1024", "mlp572") and c["sl"] in ("none", "positional") and c["algo"] == "fedavg" and not c.get("bb")
                and c["scheme"] == "dirichlet" and c["alpha"] == 0.5 and c["part"] == 42 and c["bn"] == BN)
        return not need or (self.path(c, s) / "weights.npz").exists()

    def ready(self, c, s):
        """The configuration with everything filled in, or None if a run that it needs is missing."""
        c = dict(c)
        if c["mu"] == "tuned":
            c["mu"] = self.tuned(c["ds"], c["head"])
            if c["mu"] is None:
                return None
        if c["sl"] != "none" and not self.done(source_of(c), s):
            return None
        if c.get("bb") and not (self.dir / OTHER_WEIGHTS[c["bb"]]).exists():
            return None
        if not (self.dir / f"{c['ds']}.npz").exists():
            return None
        return c

    def one(self, group, c, s):
        d, t0 = self.d(c["ds"]), time.time()
        bb = c.get("bb", "mobilenetv2")
        eng = self.engine(c["head"], len(d["classes"]), c["bn"], bb)
        w0, pi, src = [a.copy() for a in self.imagenet(bb)] + eng.head.initial(s), None, None
        if c["sl"] != "none":
            sc = source_of(c)
            z = np.load(self.path(sc, s) / "weights.npz", allow_pickle=False)
            src = rid(sc, s)
            sw = [z[f"a{i}"] for i in range(len(z.files))]
            if c["sl"] == "normstats":                      # only the moving averages of batch normalisation
                w0 = [w if t else a.copy() for a, w, t in zip(sw, w0, eng.is_tr)]
            else:
                pi = k.class_map("positional" if c["sl"] == "informed" else c["sl"], len(CLASSES[sc["ds"]]), eng.C, s)
                names = [f"backbone/{i}" for i in range(len(self.imagenet()))] + eng.head.names
                w0 = k.transfer(sw, w0, names, eng.head.out, pi)
        r = train(eng, d, w0, seed=s, algo=c["algo"], mu=c["mu"] or 0.0, scheme=c["scheme"], alpha=c["alpha"], part=c["part"])
        yt, C = d["y"][d["test"]], eng.C
        cm = np.zeros((C, C), int)
        np.add.at(cm, (yt, r["probs"].argmax(1)), 1)
        per = 0 if c["algo"].startswith("central") else 2 * 4 * (eng.p_all + (eng.p_tr if c["algo"] == "scaffold" else 0))
        rec = dict(id=rid(c, s), group=group, config=c, seed=s, source=src, pi=pi, test_acc=float(np.trace(cm) / cm.sum()),
                   best_val_acc=r["best_val"], rounds=r["rounds"], round_kept=r["best_round"], bytes_per_client_round=per,
                   parameters=eng.p_all, head_parameters=eng.head.n_params(), confusion=cm.tolist(), history=r["history"],
                   clients=r["clients"], minutes=round((time.time() - t0) / 60, 2), software=k.versions())
        f = self.path(c, s)
        np.savez_compressed(f / "test_probs.npz", p=r["probs"].astype(np.float32))
        if bb == "mobilenetv2":                         # the other models are up to 82 MB large
            np.savez(f / "weights.npz", **{f"a{i}": w for i, w in enumerate(r["weights"])})
        (f / "run.tmp").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        (f / "run.tmp").replace(f / "run.json")
        print(f"     test {100 * rec['test_acc']:.1f}%  rounds {r['rounds']} (kept {r['best_round']})  {rec['minutes']:.1f} min", flush=True)

    def model(self, c, s):
        z = np.load(self.path(c, s) / "weights.npz", allow_pickle=False)
        eng = self.engine(c["head"], len(CLASSES[c["ds"]]), c["bn"], c.get("bb", "mobilenetv2"))
        eng.set([z[f"a{i}"] for i in range(len(z.files))])
        return eng

    def extras(self):
        """No training. (a) PCam models on 4,000 further patches of the slides that also gave the training pool, to compare with
        the test slides. (b) Inputs of both KAN layers on the CRC test images, and learned edge functions."""
        import h5py
        f, tf = self.out / "extras", k.tf
        f.mkdir(exist_ok=True)
        d = self.d("pcam")
        pool = {int(n.split("/")[1]) for n in d["names"][d["train"]]}
        slides = set(d["groups"][d["train"]].tolist())
        base = self.dir / "camelyonpatch_level_2_split_valid"
        with h5py.File(f"{base}_y.h5", "r") as h:
            y = np.asarray(h["y"]).reshape(-1).astype(np.int32)
        with open(f"{base}_meta.csv", encoding="utf-8") as h:
            wsi = np.array([r["wsi"] for r in csv.DictReader(h)])
        free = np.array([i for i in range(len(y)) if i not in pool and wsi[i] in slides])
        idx = free[k.stratified_take(y[free], 4000, np.random.default_rng([k.PART_SEED, 3]))]
        with h5py.File(f"{base}_x.h5", "r") as h:
            X = np.stack([h["x"][i] for i in idx]).astype(np.uint8)
        out = dict(index=idx, y=y[idx], wsi=wsi[idx])
        for g, c, s in jobs():
            if c["ds"] == "pcam" and c["head"] == "kan0" and c["bn"] == BN and (self.path(c, s) / "weights.npz").exists():
                out[rid(c, s)] = self.model(c, s).predict(X, np.arange(len(X))).astype(np.float32)
                print("  ", rid(c, s), f"same slides {(out[rid(c, s)].argmax(1) == y[idx]).mean():.3f}", flush=True)
        np.savez_compressed(f / "same_slides.npz", **out)
        d, res = self.d("crc"), {}
        edges, grid = np.linspace(-12, 12, 241), np.linspace(-6, 6, 241).astype(np.float32)
        B, act = k.bspline(tf.constant(grid)).numpy(), tf.nn.silu(tf.constant(grid)).numpy()
        for c, s in ((R("crc", head="kan0", sl="positional"), 0), (R("crc", head="kan0"), 0)):
            if not (self.path(c, s) / "weights.npz").exists():
                continue
            eng, acc = self.model(c, s), {q: [] for q in ("projected", "normalised", "second")}
            for i in range(0, len(d["test"]), 64):
                t = {}
                eng.head(eng.base(eng._prepare(tf.constant(d["X"][d["test"][i:i + 64]])), training=False), trace=t)
                for q in acc:
                    acc[q].append(t[q].numpy().ravel())
            r = dict(bins=edges.tolist(), x=grid.tolist(), inputs={}, edges=[])
            for q, v in acc.items():
                v = np.concatenate(v)
                r["inputs"][q] = dict(histogram=np.histogram(v, edges)[0].tolist(), n=int(v.size), mean=float(v.mean()), sd=float(v.std()),
                                      outside_2=float((np.abs(v) > 2).mean()), outside_4_4=float((np.abs(v) > 4.4).mean()))
            for layer in ("kan1", "out"):
                cs, cb = eng.head.v[layer + "/spline"].numpy(), eng.head.v[layer + "/base"].numpy()
                phi = cb[..., None] * act + np.einsum("ijm,xm->ijx", cs, B)
                size = np.sqrt((phi[..., np.abs(grid) <= 2] ** 2).mean(-1))        # root mean square on the grid range
                order = np.dstack(np.unravel_index(np.argsort(size.ravel()), size.shape))[0]
                for q in (1.0, 0.95, 0.75, 0.5, 0.25, 0.05):
                    i, j = order[int(round(q * (len(order) - 1)))]
                    r["edges"].append(dict(layer=layer, quantile=q, i=int(i), j=int(j), size=float(size[i, j]), base=float(cb[i, j]),
                                           spline=cs[i, j].tolist(), phi=phi[i, j].tolist()))
            res[rid(c, s)] = r
        (f / "splines.json").write_text(json.dumps(res), encoding="utf-8")

    def lock(self, f):
        """Takes a run for this process; a lock whose process is gone is taken over."""
        f.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(f / "lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int((f / "lock").read_text() or 0)
                os.kill(pid, 0)
                return False
            except (OSError, ValueError):
                (f / "lock").unlink(missing_ok=True)
                return self.lock(f)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True

    def run(self, groups=None, limit=None):
        n = 0
        while True:
            todo = [(g, c, s) for g, c, s in jobs() if not groups or g in groups]
            left, did = 0, False
            for g, c0, s in todo:
                c = self.ready(c0, s)
                if c is None:
                    left += 1
                    continue
                if self.done(c, s) or (self.path(c, s) / "failed.txt").exists():
                    continue
                left += 1
                if not self.lock(self.path(c, s)):
                    continue
                print(f"\n  >> [{g}] {rid(c, s)}", flush=True)
                try:
                    self.one(g, c, s)
                except KeyboardInterrupt:
                    raise
                except Exception:
                    print(traceback.format_exc(), flush=True)
                    (self.path(c, s) / "failed.txt").write_text(traceback.format_exc())
                (self.path(c, s) / "lock").unlink(missing_ok=True)
                did, n = True, n + 1
                break                                       # start again at the top, so that the order of importance holds
            if (limit and n >= limit) or (not did and not left):
                return
            if not did:
                time.sleep(10)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "prepare3", "run", "extras", "list"])
    p.add_argument("--raw", help="folder with the downloads")
    p.add_argument("--data", default="small_study_data")
    p.add_argument("--out", default="small_study")
    p.add_argument("--groups", help="only these groups, separated by commas")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.raw, a.data)
        shutil.copy(Path(a.raw) / WEIGHTS, Path(a.data) / WEIGHTS)
        return
    if a.command == "prepare3":
        return prepare3(a.raw, a.data)
    S = Study(a.data, a.out)
    if a.command == "run":
        k.load_tf()
        S.run(a.groups.split(",") if a.groups else None, a.limit)
    if a.command == "extras":
        k.load_tf()
        S.extras()
    for g, c, s in jobs():
        q = S.ready(c, s)
        r = S.result(q, s) if q else None
        if r:
            print(f"{g:11s} {r['id']:62s} test {100 * r['test_acc']:5.1f}%  rounds {r['rounds']:2d}  kept {r['round_kept']:2d}  {r['minutes']:.1f} min")
    if a.command == "list":
        seen, left = set(), {}
        for g, c, s in jobs():
            i = rid(dict(c, mu=0.01) if c["mu"] == "tuned" else c, s)
            if i not in seen:
                seen.add(i)
                if not S.done(c, s):
                    left[g] = left.get(g, 0) + 1
        print(f"\n{len(seen) - sum(left.values())} runs finished, {sum(left.values())} left: " + ", ".join(f"{g} {n}" for g, n in left.items()))


if __name__ == "__main__":
    main()
