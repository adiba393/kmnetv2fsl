"""Draws the figures of the small-scale controls from out/ and analysis/stats6.json and saves them as PDF and PNG in analysis/.
  fig4_controls:          test accuracy per round with and without shared learning, and the difference of every arm from its
                          reference with 95% t intervals (Fig. 4 of the paper; needs analysis/stats6.json, written by 5_analyse.py)
  figS2_convergence:      test accuracy per round for both heads and for centralised training (Supplementary Fig. S2)
  figS1_bspline_boundary: basis functions, learned edge functions and feature density before and after layer normalisation
                          (Supplementary Fig. S1; needs out/extras/splines.json, written by: 3_small_study.py extras --data data --out out)
Use: python 7_figures.py"""
import glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy import stats

HERE = Path(__file__).resolve().parent
HEAD = "kan0"                                                     # KAN head whose spline coefficients start at zero, as in the paper
OUT = HERE / "analysis"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False, "pdf.fonttype": 42, "mathtext.default": "it"})
BLUE, ORANGE, GREY = "#0072B2", "#C44E00", "#6B6B6B"
ROUNDS = {"crc": 8, "pcam": 6}                                    # rounds that every run reached (fixed in advance)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", name)


def curves():
    """test accuracy after rounds 1 to ROUNDS of every run at the common setting: {(dataset, head, transfer, algorithm): {seed: values}}"""
    from collections import defaultdict
    V = defaultdict(dict)
    for f in glob.glob(str(HERE / "out/runs/*/run.json")):
        d = json.load(open(f)); c = d["config"]
        if c["bn"] != 0.9 or c["scheme"] != "dirichlet" or c["alpha"] != 0.5 or c["part"] != 42 or c.get("bb") or c.get("src"):
            continue
        v = [100 * x["test_acc"] if x["test_acc"] is not None else np.nan for x in d["history"]]
        if c["ds"] in ROUNDS and len(v) > ROUNDS[c["ds"]]:
            V[c["ds"], c["head"], c["sl"], c["algo"]][d["seed"]] = np.array(v[1:ROUNDS[c["ds"]] + 1])
    return V


def mean_interval(runs):
    """mean over the seeds and half-width of its 95% t interval, round by round"""
    q = np.array([runs[s] for s in sorted(runs)])
    return q.mean(0), stats.t.ppf(.975, len(q) - 1) * q.std(0, ddof=1) / np.sqrt(len(q)), len(q)


def figure_4():
    """(a) Convergence of KMNetV2-FSL and of the same model without shared learning. (b) Differences of the arms from their references."""
    S, V = json.load(open(OUT / "stats6.json")), curves()
    COL = {"crc": "#00795C", "pcam": "#8C3FA0"}; NAME = {"crc": "CRC", "pcam": "PCam"}; MK = {"crc": "o", "pcam": "D"}
    # rows: label, seeds, key of the difference (or function), sign
    def q(ds, key, what, sign=1):
        d = S[ds]["hetero"].get(key[1:], {}).get("diff") if key[0] == "@" else S[ds]["pooled"] if key == "pooled" else S[ds]["diff"].get(key)
        if not d or not d.get(what) or d[what][1] is None: return None
        m, lo, hi, n = d[what]
        return (m, lo, hi) if sign > 0 else (-m, -hi, -lo)
    ROWS = [("Shared learning (SL) against no SL", None),
            ("KAN head (KMNetV2-FSL), 10 seeds", "pos_ref"), ("Dense head, 10", "denses_dense"), ("MLP head, 5", "mlps_mlp"),
            ("Third source dataset, 5", "k16_ref"), ("New output layer, 5", "new_ref"), ("Permuted output columns, 5", "perm_ref"),
            ("Clients with \u03b1 = 0.1, 3", "@a0.1"), ("Clients with \u03b1 = 1.0, 3", "@a1.0"), ("IID clients, 3", "@iid"), ("Two hospitals as clients, 5", "@hospital"),
            ("Other changes, no SL", None),
            ("FedProx for FedAvg, 5", "prox_ref"), ("SCAFFOLD for FedAvg, 5", "scaf_ref"), ("MLP for KAN head, 5", "mlp_ref"), ("Dense for KAN head, 10", "-ref_dense"),
            ("Centralised for federated, 5", "cent_dense")]
    COLS = [("r1", "Accuracy, round 1 (pp)", (-10, 20), (-10, 0, 10, 20)), ("acc", "Final accuracy (pp)", (-10, 15), (-10, 0, 10)), ("rounds", "Rounds", (-12, 12), (-10, 0, 10))]
    W, H = 7.16, 2.88; fig = plt.figure(figsize=(W, H)); at = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    # ---- (a) curves
    for k, ds in enumerate(("crc", "pcam")):
        a = at(.42, 1.71 - 1.35 * k, 1.44, .94); n = ROUNDS[ds]; x = np.arange(1, n + 1)
        for sl, col, ls, mk, face, z in (("none", GREY, (0, (3.2, 1.5)), "s", "white", 3), ("positional", COL[ds], "-", MK[ds], COL[ds], 4)):
            m, h, c = mean_interval(V[ds, HEAD, sl, "fedavg"])
            a.fill_between(x, m - h, m + h, color=col, alpha=.18, lw=0, zorder=z - 2)
            a.plot(x, m, color=col, ls=ls, lw=1.2, marker=mk, ms=3.0, mec=col, mfc=face, mew=.8, zorder=z, label="with SL" if sl != "none" else "without SL")
            print(f"fig4a {ds:5s}{sl:11s} seeds {c:2d}  " + " ".join(f"{v:.1f}" for v in m))
        a.set_xticks(range(1, n + 1)); a.margins(x=.05); a.grid(axis="y", color="#E3E3E3", lw=.5, zorder=0); a.set_axisbelow(True)
        lo, hi = a.get_ylim(); a.set_ylim(5 * np.floor(lo / 5), 5 * np.ceil(hi / 5)); a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        a.set_title(NAME[ds], pad=2.5, fontsize=8, color=COL[ds], fontweight="bold"); a.legend(loc="lower right" if ds == "crc" else "upper right", handlelength=2.1, handletextpad=.5, borderaxespad=.1, borderpad=.1, labelspacing=.25, fontsize=7)
        if k: a.set_xlabel("Communication round", labelpad=1.5)
    fig.text(.015 / W, 1.505 / H, "Test accuracy (%)", rotation=90, ha="left", va="center", fontsize=8)
    # ---- (b) differences
    gap = .28; x0, y0, wl, hh = 2.14, .36, 1.78, 2.29; wc = (W - .08 - x0 - wl - 2 * gap) / 3; nr = len(ROWS); Y = lambda i: nr - 1 - i
    b0 = at(x0, y0, wl, hh); b0.set_xlim(0, 1); b0.set_ylim(-.7, nr - .3); b0.axis("off")
    for i, (lab, key) in enumerate(ROWS):
        b0.text(0 if key is None else .045, Y(i), lab, ha="left", va="center", fontsize=7, fontweight="bold" if key is None else "normal", color="black", clip_on=False)
    for j, (what, title, lim, ticks) in enumerate(COLS):
        b = at(x0 + wl + j * (wc + gap), y0, wc, hh); b.set_xlim(*lim); b.set_ylim(-.7, nr - .3); b.axvline(0, color="#555555", lw=.8, zorder=1)
        for t_ in ticks:
            if t_: b.axvline(t_, color="#E6E6E6", lw=.5, zorder=0)
        for i, (lab, key) in enumerate(ROWS):
            if key is None: continue
            sign = -1 if key[0] == "-" else 1; k = key.lstrip("-")
            for ds, dy in (("crc", .19), ("pcam", -.19)):
                v = None if k == "cent_dense" and what != "acc" else q(ds, k, what, sign)
                if v is None: continue
                if k == "scaf_ref" and what == "r1": v = (0.0, 0.0, 0.0)                      # identical by construction: the control variates start at zero
                m, lo, hi = v; y = Y(i) + dy; L, R = max(lo, lim[0]), min(hi, lim[1])
                b.plot([L, R], [y, y], color=COL[ds], lw=1.0, solid_capstyle="butt", zorder=3)
                for cut, xx, mk in ((lo < lim[0], lim[0], "<"), (hi > lim[1], lim[1], ">")):
                    if cut: b.plot([xx], [y], marker=mk, ms=3.0, color=COL[ds], mew=0, clip_on=False, zorder=4)
                b.plot([m], [y], marker=MK[ds], ms=3.3 if ds == "crc" else 3.0, color=COL[ds], mec="white", mew=.35, zorder=5)
        b.set_xticks(ticks); b.set_xticklabels([f"{t_:+d}".replace("-", "\u2212") if t_ else "0" for t_ in ticks]); b.set_yticks([]); b.spines["left"].set_visible(False)
        b.set_title(title, pad=3, fontsize=7.5)
    h = [plt.Line2D([], [], color=COL[ds], marker=MK[ds], ms=3.4, lw=1.0, label=NAME[ds]) for ds in ("crc", "pcam")]
    b0.legend(handles=h, loc="lower left", bbox_to_anchor=(-.02, 1.005), ncols=2, handlelength=1.7, handletextpad=.5, columnspacing=1.3, borderaxespad=0, borderpad=.1, fontsize=7.5)
    fig.text((x0 + wl + 1.5 * wc + gap) / W, .035 / H, "Difference from the reference run with the same seed", ha="center", va="bottom", fontsize=7.5)
    for x_, l in ((.015, "(a)"), (x0 - .22, "(b)")): fig.text(x_ / W, (H - .03) / H, l, fontsize=8, fontweight="bold", va="top")
    save(fig, "fig4_controls")
    return fig


def figure_convergence():
    """Convergence of the four configurations of the ablation on both targets. Bands: 95% t interval of the mean over the seeds."""
    V = curves()
    rows = [("kan0", "KAN head", [("none", "fedavg", 0), ("positional", "fedavg", 1)]), ("dense1024", "Dense head", [("none", "central3", 2), ("none", "fedavg", 0), ("positional", "fedavg", 1)])]
    look = [("FL, no SL", ORANGE, (0, (3.2, 1.5)), "s", "white"), ("FL + SL", BLUE, "-", "o", BLUE), ("Centralised", GREY, (0, (1, 1.2)), "^", "white")]
    fig, ax = plt.subplots(2, 2, figsize=(3.42, 2.38), sharex="col", sharey="col")
    fig.subplots_adjust(left=.128, right=.945, top=.852, bottom=.148, wspace=.2, hspace=.19)
    seen = {}
    for i, (head, title, arms) in enumerate(rows):
        for j, ds in enumerate(("crc", "pcam")):
            a, n = ax[i, j], ROUNDS[ds]
            for sl, algo, k in arms:
                v = V.get((ds, head, sl, algo), {})
                if len(v) < 2:
                    print("figS2: too few runs", ds, head, sl, algo, len(v)); continue
                mean, half, c = mean_interval(v)
                name, col, ls, mk, face = look[k]; x = np.arange(1, n + 1)
                a.fill_between(x, mean - half, mean + half, color=col, alpha=.17, lw=0, zorder=1 + (k != 2))
                seen[name] = a.plot(x, mean, color=col, ls=ls, lw=1.2, marker=mk, ms=3.1, mec=col, mfc=face, mew=.8, label=name, zorder=4)[0]
                print(f"figS2 {ds:5s}{head:10s}{sl:11s}{algo:9s} seeds {c:2d}  " + " ".join(f"{m:.1f}" for m in mean))
            a.set_xticks(range(1, n + 1)); a.margins(x=.05); a.grid(axis="y", color="#E3E3E3", lw=.5, zorder=0); a.set_axisbelow(True)
            if i == 0:
                a.set_title({"crc": "Target CRC", "pcam": "Target PCam"}[ds], pad=3)
            else:
                a.set_xlabel("Communication round", labelpad=1.5)
            if j == 1:
                a.annotate(title, (1.02, .5), xycoords="axes fraction", rotation=270, ha="left", va="center", fontsize=8)
    for j in (0, 1):
        lo, hi = ax[0, j].get_ylim(); ax[0, j].set_ylim(5 * np.floor(lo / 5), 5 * np.ceil(hi / 5)); ax[0, j].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    fig.text(.005, .5, "Test accuracy (%)", rotation=90, ha="left", va="center", fontsize=8)
    order = [k[0] for k in look if k[0] in seen]
    fig.legend([seen[k] for k in order], order, loc="upper center", bbox_to_anchor=(.535, 1.0), ncols=3, handlelength=2.4, handletextpad=.5, columnspacing=1.4, borderaxespad=0, borderpad=.1)
    save(fig, "figS2_convergence")
    return fig


def basis(x):
    t = np.linspace(-4.4, 4.4, 12); x = np.asarray(x, float)[..., None]; b = ((x >= t[:-1]) & (x < t[1:])).astype(float)
    for p in range(1, 4):
        b = (x - t[:-(p + 1)]) / (t[p:-1] - t[:-(p + 1)]) * b[..., :-1] + (t[p + 1:] - x) / (t[p + 1:] - t[1:-p]) * b[..., 1:]
    return b.T


def figure_s1():
    f = HERE / "out/extras/splines.json"
    run = f"crc__{HEAD}__sl-positional__fedavg__a0.5-p42__s0"
    if not f.exists() or run not in json.load(open(f)):
        return print("figS1: run '3_small_study.py extras' first")
    Q = json.load(open(f))[run]
    gx, bins = np.array(Q["x"]), np.array(Q["bins"])
    edge = lambda layer, q: np.array([e for e in Q["edges"] if e["layer"] == layer and e["quantile"] == q][0]["phi"])

    def density(q, k=4):
        mid, h = (bins[:-1] + bins[1:]) / 2, np.array(Q["inputs"][q]["histogram"], float).reshape(-1, k).sum(1)
        return mid.reshape(-1, k).mean(1), h / h.sum() / (k * (bins[1] - bins[0]))
    H = 2.08; fig = plt.figure(figsize=(3.42, H)); at = lambda x, y, w, h: fig.add_axes([x, y / H, w, h / H])
    a, c, d = at(.135, 1.385, .85, .515), at(.135, .325, .37, .54), at(.625, .325, .36, .54)
    x = np.linspace(-5.4, 5.4, 2161); B = basis(x)
    a.axvspan(-2, 2, color="#E8F1F8", lw=0, zorder=0); a.axvspan(-4.4, -2, color="#F4F4F4", lw=0, zorder=0); a.axvspan(2, 4.4, color="#F4F4F4", lw=0, zorder=0)
    for i in range(8):
        a.plot(x, B[i], color="#8A8A8A", lw=.8, zorder=2, label="Basis functions $B_1$ to $B_8$" if i == 0 else None)
    a.plot(x, B.sum(0), color=BLUE, lw=1.6, zorder=3, label="Sum of the bases")
    a.set_xlim(-5.4, 5.4); a.set_ylim(0, 1.45); a.set_yticks([0, .5, 1.0]); a.set_xticks([-4.4, -2, 0, 2, 4.4]); a.set_xticklabels(["−4.4", "−2", "0", "2", "4.4"])
    a.set_ylabel("Basis value"); a.set_xlabel("KAN input $x$", labelpad=1)
    for xc, t in ((0, "grid range"), (-3.2, "padded band"), (3.2, "padded band")):
        a.text(xc, 1.07, t, ha="center", va="bottom", fontsize=7, color="#444444")
    a.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=2, handlelength=1.6, columnspacing=1.6, borderaxespad=0, borderpad=.2)
    c.axvspan(-2, 2, color="#E8F1F8", lw=0, zorder=0); c.axhline(0, color="#BBBBBB", lw=.6, zorder=1)
    for layer, col, name in (("kan1", BLUE, "Layer 1"), ("out", ORANGE, "Layer 2")):
        c.plot(gx, edge(layer, .95), color=col, lw=1.3, label=name, zorder=3); c.plot(gx, edge(layer, .5), color=col, lw=1.0, ls=(0, (3, 1.6)), zorder=3)
    c.set_xlim(-5.4, 5.4); c.set_xticks([-4, -2, 0, 2, 4]); c.set_xticklabels(["−4", "−2", "0", "2", "4"]); c.set_xlabel("KAN input $x$", labelpad=1); c.set_ylabel("Function $\\phi$", labelpad=2.5)
    c.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncols=2, handlelength=1.2, handletextpad=.4, columnspacing=.9, borderaxespad=0)
    d.axvspan(-2, 2, color="#E8F1F8", lw=0, zorder=0)
    for q, col, ls, name in (("projected", GREY, (0, (3, 1.6)), "Before LN"), ("normalised", BLUE, "-", "After LN")):
        d.plot(*density(q), color=col, lw=1.3, ls=ls, label=name, zorder=3)
    d.set_xlim(-8, 8); d.set_xticks([-6, -2, 0, 2, 6]); d.set_xticklabels(["−6", "−2", "0", "2", "6"]); d.set_ylim(0, None); d.set_xlabel("Feature value", labelpad=1); d.set_ylabel("Density", labelpad=1)
    d.legend(loc="lower center", bbox_to_anchor=(.44, 1.0), ncols=2, handlelength=1.2, handletextpad=.4, columnspacing=.9, borderaxespad=0)
    for ax, l, x0 in ((a, "(a)", .008), (c, "(b)", .008), (d, "(c)", .520)):
        fig.text(x0, ax.get_position().y1 + .018, l, fontsize=8, fontweight="bold", va="bottom")
    for q in ("projected", "normalised"):
        print(f"outside [-2, 2], {q}: {100 * Q['inputs'][q]['outside_2']:.1f}%")
    save(fig, "figS1_bspline_boundary")


if __name__ == "__main__":
    figure_s1(); figure_convergence(); figure_4()
