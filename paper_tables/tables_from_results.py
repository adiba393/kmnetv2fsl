#!/usr/bin/env python3
"""
From the results of the main experiments to the tables of the paper: Tables VI, VIII, and IX, Supplementary Tables S2 and S4, and the
derived numbers of Sections III-A, IV-B, IV-C, and S-III. Needs numpy and scipy; no images, no TensorFlow.

    python tables_from_results.py

Inputs, in this folder:
    per_seed_results.csv      test accuracy and rounds of every seed (Supplementary Table S1)
    single_runs.csv           federated runs with the dense head, one per backbone (Tables V and X)
    confusion_matrices.json   Table VII
    clients.csv               images of every client and class (Supplementary Table S3)
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
DATA = ["PCamV1", "IDC", "Chaoyang", "PH-Neg"]
CLIENTS = {"PCamV1": 10, "IDC": 5, "Chaoyang": 4, "PH-Neg": 3}
CLASSES = {"PCamV1": 2, "IDC": 2, "Chaoyang": 4, "PH-Neg": 3}
SLIDES = {"PCamV1": 399, "IDC": 162, "PH-Neg": 11}               # slides of the whole dataset
acc, rounds, single = {}, {}, {}
for r in csv.DictReader(open(HERE / "per_seed_results.csv", encoding="utf-8")):
    acc.setdefault((r["dataset"], r["model"]), []).append(float(r["test_accuracy_percent"]))
    if r["rounds_executed"]:
        rounds.setdefault(r["dataset"], []).append(int(r["rounds_executed"]))
for r in csv.DictReader(open(HERE / "single_runs.csv", encoding="utf-8")):
    single[r["dataset"], r["configuration"], r["backbone"]] = int(r["rounds_executed"])
cm = json.load(open(HERE / "confusion_matrices.json", encoding="utf-8"))
clients = {k: {} for k in DATA}
for r in csv.DictReader(open(HERE / "clients.csv", encoding="utf-8")):
    clients[r["dataset"]].setdefault(int(r["client"]), []).append(int(r["images"]))

# ---------------------------------------------------------------- parameters and payload
BACKBONE = 2_257_984                                             # MobileNetV2 without its classifier


def parameters(classes, head):
    if head == "dense":                                          # 1024 units and the softmax layer
        return BACKBONE + 1280 * 1024 + 1024 + 1024 * classes + classes
    return BACKBONE + 1280 * 128 + 128 + 2 * 128 + (128 * 64 + 64 * classes) * 9   # projection, layer normalisation, two KAN layers


def payload_gb(n_rounds, clients, n_parameters):                 # download and upload of all 32-bit parameters
    return 2 * n_rounds * clients * 4 * n_parameters / 1e9


def z(v, d=1):                                                    # rounded, without a negative zero
    return round(float(v), d) + 0.0


def holm(p):
    order, out, top = np.argsort(p), np.empty(len(p)), 0
    for i, j in enumerate(order):
        top = max(top, min(1, (len(p) - i) * p[j]))
        out[j] = top
    return out


print("Section III-A: label skew of the clients; Section S-III: batch-normalisation statistics (momentum 0.999, batch 32, three epochs, 10% held out)")
rng = np.random.default_rng(0)
for k in DATA:
    M = np.array([clients[k][i] for i in sorted(clients[k])]); size = M.sum(1)
    distance = .5 * np.abs(M / size[:, None] - M.sum(0) / M.sum()).sum(1)                   # total variation distance to the pooled data
    pool = np.repeat(np.arange(M.shape[1]), M.sum(0)); iid = []                              # for comparison: clients of equal size, divided at random
    for _ in range(100):
        parts = np.array_split(rng.permutation(pool), len(M)); share = np.array([np.bincount(p, minlength=M.shape[1]) / len(p) for p in parts])
        iid.append(.5 * np.abs(share - M.sum(0) / M.sum()).sum(1).mean())
    train = size - np.round(.1 * size); steps = 3 * np.maximum(1, np.ceil(train / 32))
    print(f"  {k:9s} smallest client {size.min()} images   average distance {np.average(distance, weights=size):.2f}, IID clients {np.mean(iid):.2f}   "
          f"the averages move by {100 * np.average(1 - .999 ** steps, weights=train):.0f}% per round")

print("\nTable VIII: accuracy (%), rounds, payload (GB)")
pay, pay_dense = {}, {}
for k in DATA:
    f, c, r = np.array(acc[k, "KMNetV2-FSL"]), np.array(acc[k, "Centralised"]), np.array(rounds[k])
    pay[k] = payload_gb(r.mean(), CLIENTS[k], parameters(CLASSES[k], "kan"))
    pay_dense[k] = payload_gb(single[k, "FL", "MobileNetV2"], CLIENTS[k], parameters(CLASSES[k], "dense"))
    print(f"  {k:9s} {f.mean():.1f} +/- {f.std(ddof=1):.1f}   centralised {c.mean():.1f} +/- {c.std(ddof=1):.1f}   difference {z(f.mean() - c.mean()):+.1f}   "
          f"rounds {r.mean():.1f} +/- {r.std(ddof=1):.1f}   payload {pay[k]:.2f}")

print("\nTables VIII and S4, Section IV-B: payload per client and round (MB), rounds, payload (GB); rounds saved; transmission at 10 Mbit/s")
for k in DATA:
    ref, r, n = single[k, "FL", "MobileNetV2"], np.array(rounds[k]), len(rounds[k])
    limit = r.mean() + stats.t.ppf(.975, n - 1) * r.std(ddof=1) * np.sqrt(1 + 1 / n)
    print(f"  {k:9s} dense head {8 * parameters(CLASSES[k], 'dense') / 1e6:.2f} x {ref} rounds = {pay_dense[k]:.2f}   KMNetV2-FSL {8 * parameters(CLASSES[k], 'kan') / 1e6:.2f} x "
          f"{r.mean():.1f} ({r.min()} to {r.max()}) = {pay[k]:.2f}   rounds saved {100 * (1 - r.mean() / ref):.0f}%, in every seed at least {int(100 * (1 - r.max() / ref))}%; "
          f"upper 95% prediction limit {limit:.1f}; "
          f"{r.mean() * 8 * parameters(CLASSES[k], 'kan') * 8 / 1e7 / 60:.1f} instead of {ref * 8 * parameters(CLASSES[k], 'dense') * 8 / 1e7 / 60:.1f} min per client")
print(f"  total     dense head {sum(pay_dense.values()):.2f}   KMNetV2-FSL {sum(pay.values()):.2f}")
for name, k, targets in (("S2 (PH-Neg)", "PH-Neg", ["PCamV1", "IDC", "Chaoyang"]), ("S1 (Chaoyang)", "Chaoyang", ["PH-Neg"])):
    per_round, saved = payload_gb(1, CLIENTS[k], parameters(CLASSES[k], "kan")), sum(pay_dense[t] - pay[t] for t in targets)
    print(f"  source {name}: {1000 * per_round:.1f} MB per round; saves {saved:.1f} GB on {', '.join(targets)}; pays off within {int(saved / per_round)} rounds")
both = sum(payload_gb(single[k, "FL", "MobileNetV2"], CLIENTS[k], parameters(CLASSES[k], "kan")) for k in ("PH-Neg", "Chaoyang"))
print(f"  both sources, each with as many rounds as the dense-head model: {both:.1f} GB; still saved: {100 * (1 - (sum(pay.values()) + both) / sum(pay_dense.values())):.0f}%")

print("\nTable IX: comparison paired by seed; Section S-III: unpaired Welch intervals; Section IV-C: margins")
res = {}
for k in DATA:
    f, c = np.array(acc[k, "KMNetV2-FSL"]), np.array(acc[k, "Centralised"])
    n = min(len(f), len(c)); d = f[:n] - c[:n]
    se = d.std(ddof=1) / np.sqrt(n); t = d.mean() / se; h = stats.t.ppf(.975, n - 1) * se
    pooled = np.sqrt((f[:n].var(ddof=1) + c[:n].var(ddof=1)) / 2)
    vf, vc = f.var(ddof=1) / len(f), c.var(ddof=1) / len(c); sw = np.sqrt(vf + vc)
    dfw = (vf + vc) ** 2 / (vf ** 2 / (len(f) - 1) + vc ** 2 / (len(c) - 1)); D = f.mean() - c.mean(); hw = stats.t.ppf(.975, dfw) * sw
    res[k] = dict(n=n, mean=d.mean(), lo=d.mean() - h, hi=d.mean() + h, t=t, df=n - 1, p=2 * stats.t.sf(abs(t), n - 1), se=se,
                  g=d.mean() / pooled * (1 - 3 / (4 * (2 * n - 2) - 1)), D=D, wlo=D - hw, whi=D + hw, wse=sw, wdf=dfw)
for k, q in zip(DATA, holm([res[k]["p"] for k in DATA])):
    r = res[k]
    print(f"  {k:9s} pairs {r['n']}   {z(r['mean']):+.1f} [{z(r['lo']):+.1f}, {z(r['hi']):+.1f}]   t = {r['t']:.2f} ({r['df']})   p = {r['p']:.3f}, Holm {q:.3f}   Hedges' g {z(r['g'], 2):.2f}   "
          f"Welch {z(r['D']):+.1f} [{r['wlo']:+.1f}, {r['whi']:+.1f}]")
tests = {"Welch": lambda m: holm([stats.t.sf((res[k]["D"] + m) / res[k]["wse"], res[k]["wdf"]) for k in DATA]),
         "paired": lambda m: holm([stats.t.sf((res[k]["mean"] + m) / res[k]["se"], res[k]["df"]) for k in DATA])}
for name, f in tests.items():
    first = optimize.brentq(lambda m: max(f(m)) - .025, .3, 30)
    zero = [k for k, q in zip(DATA, f(0.0)) if q < .025]
    print(f"  one-sided {name} tests at level 0.025 with Holm correction: inferiority by more than the margin is rejected on all four datasets from {first:.2f} points; "
          f"for every margin from zero upwards on {', '.join(zero) or 'none'}; rejected at 1 point on {int((f(1.0) < .025).sum())}, at 2 points on {int((f(2.0) < .025).sum())}")


def wilson(p, n, z=stats.norm.ppf(.975)):
    m, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return m - h, m + h


def newcombe(p, q, n):                                           # difference p - q of two independent proportions
    (a, b), (c, d) = wilson(p, n), wilson(q, n)
    return p - q - np.hypot(p - a, d - q), p - q + np.hypot(b - p, q - c)


print("\nTable VI: precision, recall and F1 per class; Supplementary Table S2: 95% intervals of the finite test set (images, slides)")
for k in DATA:
    p = {}
    for m in ("KMNetV2-FSL", "Centralised"):
        M = np.array(cm[k][m]); P, Q = np.diag(M) / M.sum(0), np.diag(M) / M.sum(1); p[m] = np.trace(M) / M.sum()
        print(f"  {k:9s} {m:12s} " + "   ".join(f"{c} {a:.2f} {b:.2f} {2 * a * b / (a + b):.2f}" for c, a, b in zip(cm[k]["classes"], P, Q)) + f"   accuracy {p[m]:.4f}")
    for unit, n in (("images", int(M.sum())), ("slides", SLIDES.get(k))):
        if n:
            a, b = p["KMNetV2-FSL"], p["Centralised"]
            show = lambda v: f"[{100 * v[0]:.1f}, {100 * v[1]:.1f}]"
            print(f"            {n:6d} {unit}: {100 * a:.1f} {show(wilson(a, n))}   {100 * b:.1f} {show(wilson(b, n))}   difference {100 * (a - b):+.1f} {show(newcombe(a, b, n))}")
