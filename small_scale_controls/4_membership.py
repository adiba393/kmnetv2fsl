#!/usr/bin/env python3
"""
Membership inference on the models of the small-scale controls. No training.

Attack: threshold on the cross-entropy loss of an image with its true label (Yeom et al., 2018): images with a low loss are taken for
training images. It needs nothing but the model that every client and the server receive, and the image with its label.

    members        the clients' training images of the run (validation images are left out: they chose the checkpoint)
    non-members    PCam: the 4,000 further patches of the training slides that 3_small_study.py extras draws
                   CRC, K16: the test patches, which come from the same random split

    python 4_membership.py --data DATA --out OUT      writes OUT/extras/membership.npz (losses) and membership.json
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("study", HERE / "3_small_study.py")
st = importlib.util.module_from_spec(_s)
_s.loader.exec_module(st)


def loss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y].astype(np.float64), 1e-12, 1))


def auc(member, other):
    """Probability that a member has a lower loss than a non-member; ties count one half."""
    a = np.sort(other)
    lo, hi = np.searchsorted(a, member, "left"), np.searchsorted(a, member, "right")
    return float(1 - (lo + 0.5 * (hi - lo)).mean() / len(a))


def tpr(member, other, fpr):
    """Share of members found when at most the share fpr of the non-members is taken for members."""
    t = np.sort(other)[int(np.floor(fpr * len(other)))]
    return float((member < t).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="small_study_data")
    ap.add_argument("--out", default="small_study")
    a = ap.parse_args()
    st.k.load_tf()
    S = st.Study(a.data, a.out)
    f = Path(a.out) / "extras"
    old = dict(np.load(f / "membership.npz")) if (f / "membership.npz").exists() else {}
    keep, res = {}, {}
    import h5py
    X2 = y2 = None
    if (f / "same_slides.npz").exists():
        with np.load(f / "same_slides.npz") as z:
            idx = z["index"]
        base = Path(a.data) / "camelyonpatch_level_2_split_valid"
        with h5py.File(f"{base}_y.h5", "r") as h:
            y2 = np.asarray(h["y"]).reshape(-1).astype(np.int32)[idx]
        with h5py.File(f"{base}_x.h5", "r") as h:
            X2 = np.stack([h["x"][i] for i in idx]).astype(np.uint8)
    for g, c, s in st.jobs():
        c = S.ready(c, s)
        if c is None or c["bn"] != st.BN or not (S.path(c, s) / "weights.npz").exists() or st.rid(c, s) in res:
            continue
        if c["scheme"] != "dirichlet" or c["alpha"] != 0.5 or c["part"] != 42 or c["algo"] in ("scaffold", "fedprox"):
            continue
        n, d = st.rid(c, s), S.d(c["ds"])
        if n + "|m" in old:
            m, o = old[n + "|m"], old[n + "|o"]
        else:
            pool = d["train"]
            tr = np.sort(np.concatenate([st.k.hold_out(pool[p], d["y"], [c["part"], j])[0]
                                         for j, p in enumerate(st.k.allocate(d["y"][pool], d["K"], c["scheme"], c["alpha"], c["part"]))]))
            eng = S.model(c, s)
            m = loss(eng.predict(d["X"], tr), d["y"][tr])
            if c["ds"] == "pcam":
                o = loss(eng.predict(X2, np.arange(len(X2))), y2)
            else:
                with np.load(S.path(c, s) / "test_probs.npz") as z:
                    o = loss(z["p"], d["y"][d["test"]])
        keep[n + "|m"], keep[n + "|o"] = m.astype(np.float32), o.astype(np.float32)
        res[n] = dict(auc=auc(m, o), tpr1=tpr(m, o, 0.01), members=len(m), others=len(o), loss_members=float(m.mean()),
                      loss_others=float(o.mean()), acc_members=float((m < np.log(2)).mean()))
        print(f"{n:70s} AUC {res[n]['auc']:.3f}  found at 1% false alarms {100 * res[n]['tpr1']:.1f}%", flush=True)
    np.savez_compressed(f / "membership.npz", **keep)
    (f / "membership.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
