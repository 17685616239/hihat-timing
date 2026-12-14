"""Generate all report plots from saved out-of-fold results."""

from pathlib import Path
import csv, numpy as np, matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm

R = Path(__file__).resolve().parent
O = R / "report/figs"
O.mkdir(exist_ok=True, parents=True)
font = (
    "Noto Sans CJK JP"
    if any(f.name == "Noto Sans CJK JP" for f in fm.fontManager.ttflist)
    else "Microsoft YaHei"
)
mpl.rcParams.update(
    {
        "font.family": font,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#939fa6",
        "axes.linewidth": 0.6,
        "ytick.major.size": 0,
        "xtick.major.size": 0,
        "xtick.color": "#304453",
        "ytick.color": "#304453",
        "axes.labelcolor": "#202c38",
        "axes.titlecolor": "#172e40",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 10,
    }
)


def read(name):
    with (R / f"results/{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def vals(rows, k):
    return np.array([float(r[k]) for r in rows])


def out(name):
    plt.savefig(
        O / (name + ".png"),
        dpi=360,
        bbox_inches="tight",
        pad_inches=0.035,
        facecolor="white",
    )
    plt.close()


red = "#aa3c28"
teal = "#006e71"
blue = "#315677"
gray = "#687883"
light = "#dfe6e9"


def grid(a):
    a.grid(axis="y", color=light, lw=0.6)
    a.set_axisbelow(True)


fig, ax = plt.subplots(
    1, 2, figsize=(7.0, 2.12), gridspec_kw={"wspace": 0.23}, sharey=True
)
for a, r, lab in zip(
    ax, [read("cases")[0], read("cases")[2]], ["(a)  修正有效", "(b)  修正过度"]
):
    x = list(map(float, r["history"].split()))[-8:]
    y = float(r["target_ms"])
    m = float(r["median"])
    p = float(r["net"])
    a.plot(range(-7, 1), x, "o-", lw=1.3, color=blue, ms=3.3)
    a.axvline(0.5, color=gray, ls=":", lw=0.9)
    a.plot([0, 1], [x[-1], y], ls="--", lw=1, color=gray)
    a.scatter([1], [y], color="k", marker="*", s=53, zorder=4)
    for val, c, mark, dy in [(m, red, "x", 0), (p, teal, "s", 0)]:
        a.scatter([1], [val], color=c, marker=mark, s=24, zorder=3, linewidths=1.4)
    coords = [(m, red, "中位数"), (p, teal, "网络"), (y, "#202428", "实际")]
    final = []
    for val, c, name in sorted(coords):
        yp = max([val] + [k + 68 for k in final])
        final.append(yp)
        a.annotate(
            f"{name} {val:.0f}",
            (1, val),
            xytext=(1.55, yp),
            va="center",
            ha="left",
            fontsize=8.25,
            color=c,
            arrowprops=dict(arrowstyle="-", color=c, lw=0.65),
        )
    a.set_xlim(-7.4, 5)
    a.set_ylim(100, 655)
    a.set_xticks([-7, -5, -3, -1, 1], ["−7", "−5", "−3", "−1", "下一次"])
    a.set_yticks([150, 250, 350, 450, 550, 650])
    grid(a)
    a.set_title(lab, pad=6)
    a.set_xlabel("相对序号（0 为最近一次）", fontsize=8.5)
ax[0].set_ylabel("敲击间隔（ms）")
out("cases")
v = read("tolerance")
g = read("gate_tolerance")
t = vals(v, "t_ms")
fig, a = plt.subplots(figsize=(3.4, 2.14))
grid(a)
for vv, k, c, lab, sty in [
    (v, "full", red, "周期网络", "--"),
    (v, "med16", blue, "16 项中位数", ":"),
    (g, "gate", teal, "组合方法", "-"),
]:
    a.plot(t, vals(vv, k), color=c, label=lab, lw=1.55, ls=sty)
a.axvline(40, lw=0.7, ls="--", color=gray)
a.set_xlim(10, 120)
a.set_ylim(30, 85)
a.set_xticks([10, 20, 40, 60, 80, 100, 120])
a.set_xlabel("允许的绝对误差（ms）")
a.set_ylabel("命中率（%）")
a.legend(loc="lower right", handlelength=2.3, labelspacing=0.17)
out("tolerance")
v = read("gate_groups")[:10]
diff = vals(v, "diff")
fig, a = plt.subplots(figsize=(3.4, 2.35))
a.axvline(0, lw=0.7, color=gray)
y = np.arange(10)
a.barh(y, diff, height=0.55, color=[teal if d < 0 else red for d in diff])
a.set_yticks(y, [f"D{i}" for i in range(1, 11)])
a.set_xlim(-23.7, 6.0)
a.set_ylim(9.65, -0.65)
a.set_xticks([-20, -15, -10, -5, 0, 5])
a.set_xlabel("组合方法 MAE − 中位数 MAE（ms）")
a.set_axisbelow(True)
a.grid(axis="x", color=light, lw=0.5)
for j, k in enumerate(diff):
    (
        a.text(
            k + (0.45 if k >= 0 else -0.45),
            j,
            f"{k:+.2f}",
            ha="left" if k < -17 or k >= 0 else "right",
            va="center",
            fontsize=8,
            color="#253747" if k >= -17 else "white",
        )
        if k >= -17
        else a.text(
            k + 0.5, j, f"{k:+.2f}", ha="left", va="center", fontsize=8, color="white"
        )
    )
out("drummer")
z = np.load(R / "data/windows.npz")
v = z["y"]
fig, a = plt.subplots(figsize=(3.4, 1.85))
grid(a)
bins = [40, 125, 250, 500, 1000, 2000, np.inf]
p = np.histogram(v, bins=bins)[0] / len(v) * 100
a.bar(np.arange(6), p, color=[blue] * 4 + [red, red], width=0.72)
a.set_ylim(0, 51)
a.set_yticks([0, 10, 20, 30, 40])
a.set_xticks(
    np.arange(6),
    ["40–125", "125–250", "250–500", "500–1k", "1k–2k", "≥2k"],
    fontsize=7.3,
)
a.set_ylabel("样本占比（%）")
a.set_xlabel("下一次敲击间隔（ms，1k = 1,000）", fontsize=8.5)
for j, k in enumerate(p):
    a.text(j, k + 1, f"{k:.1f}", ha="center", fontsize=8.5)
out("gaps")
