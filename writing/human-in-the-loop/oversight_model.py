"""
Signal-detection model of human oversight of AI recommendations.

Reproduces every number and figure in the essay
"When is a human actually in the loop?" (Kritika Pandey, 2026).

Model (equal-variance signal detection):
  - The AI is right with probability a.
  - For each case the reviewer forms an impression: N(0, 1) if the AI is right,
    N(d', 1) if the AI is wrong. d' is the reviewer's sensitivity.
  - The reviewer overrides the AI when the impression exceeds a threshold c (caution).
  - catch rate          H = 1 - Phi(c - d')
  - false-override rate F = 1 - Phi(c)
  - team accuracy       a * (1 - F) + (1 - a) * H   (yes/no decisions)

Calibration: group means from the abstract of Dratsch et al. (2023), Radiology,
https://doi.org/10.1148/radiol.222176 (27 readers, 40 test cases, AI suggestion wrong in 12).
The study's outcomes are multi-category (BI-RADS), so reading them as catches and false
overrides is a simplification: outcome-based illustrations, not measured detection ability.

Run:  python oversight_model.py      (needs numpy, scipy, matplotlib)
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261216
H = lambda d, c: 1 - norm.cdf(c - d)          # catch rate
F = lambda c: 1 - norm.cdf(c)                 # false-override rate
acc = lambda a, h, f: a * (1 - f) + (1 - a) * h
agree = lambda a, h, f: a * (1 - f) + (1 - a) * (1 - h)

# ---- Calibration to Dratsch et al. (2023): (share correct when AI right, when AI wrong)
GROUPS = {
    "Inexperienced": (0.797, 0.198),
    "Moderately experienced": (0.813, 0.248),
    "Very experienced": (0.823, 0.455),
}
A_STUDY = 28 / 40  # the study's "AI" was right on 28 of 40 test cases

def calibrate():
    out = {}
    for g, (ok, wrong) in GROUPS.items():
        h, f = wrong, 1 - ok
        d = norm.ppf(h) - norm.ppf(f)
        c = norm.ppf(1 - f)
        out[g] = dict(h=h, f=f, d=d, c=c)
    return out

def main():
    rng = np.random.default_rng(SEED)
    cal = calibrate()
    print(f"AI accuracy in the study: {A_STUDY:.2f}\n")
    for g, v in cal.items():
        be = v["h"] / (v["h"] + v["f"])
        print(f"{g:24s} catch {v['h']:.3f}  false-override {v['f']:.3f}  d' {v['d']:.2f}  c {v['c']:.2f}"
              f"  team acc {acc(A_STUDY, v['h'], v['f']):.3f}  agree {agree(A_STUDY, v['h'], v['f']):.3f}"
              f"  break-even AI accuracy {be:.3f}")

    ve = cal["Very experienced"]
    h, f, d, c = ve["h"], ve["f"], ve["d"], ve["c"]

    # Scepticism vs discrimination: two ways to reach a 70% catch rate
    c_scep = d + norm.ppf(0.30)          # same d', lower threshold
    d_disc = c - norm.ppf(0.30)          # same threshold, higher d'
    f_scep = F(c_scep)
    print(f"\nMore sceptical:        catch 0.70, false-override {f_scep:.3f}, team acc {acc(A_STUDY, .70, f_scep):.3f}")
    print(f"Better discrimination: d' {d_disc:.2f}, catch 0.70, false-override {f:.3f}, team acc {acc(A_STUDY, .70, f):.3f}")
    print(f"Very experienced vs a 90%-accurate AI: team acc {acc(0.9, h, f):.3f}")

    # Agreement rate cannot identify skill
    g0 = agree(A_STUDY, h, f)
    x = brentq(lambda x: agree(A_STUDY, x, x) - g0, 0, 1)
    print(f"\nZero-skill reviewer with the same agreement ({g0:.3f}): overrides {x:.3f}, team acc {acc(A_STUDY, x, x):.3f}")

    # Cost: missed error k times as costly as a false override
    k = 5
    cost_ai = (1 - A_STUDY) * k
    cost_team = (1 - A_STUDY) * (1 - h) * k + A_STUDY * f
    print(f"Missed error {k}x costlier: very experienced review cuts expected cost by {100 * (1 - cost_team / cost_ai):.1f}%")

    # Measurement precision for one reader with the very experienced group's rates
    def est(hh, ff, ne, no):
        hh = (hh * ne + 0.5) / (ne + 1); ff = (ff * no + 0.5) / (no + 1)   # log-linear correction
        return norm.ppf(hh) - norm.ppf(ff)
    rows = []
    print()
    for ne, no in ((12, 28), (25, 2000), (50, 2000), (100, 2000), (200, 2000), (400, 2000)):
        e = np.array([est(rng.binomial(ne, h) / ne, rng.binomial(no, f) / no, ne, no) for _ in range(20000)])
        lo, hi = np.percentile(e, [2.5, 97.5]); rows.append((ne, lo, hi))
        print(f"{ne:4d} known errors, {no:4d} correct cases: 95% of estimates in [{lo:.2f}, {hi:.2f}] (true {d:.2f})")

    draw_figures(cal, d_disc, f_scep, rows, d)

THEMES = {
    # colours match the website: light uses its ink colours, dark its dark-mode colours
    "light": dict(INK="#1b1b3a", MUTED="#5d5d7a", OK="#2f7d5b", PINK="#c8305a", ORANGE="#c75a00", GRID="#d6d4e8", BASE="#8f8db0"),
    "dark":  dict(INK="#ecebf7", MUTED="#a6a5c4", OK="#6fcf9f", PINK="#f06a8f", ORANGE="#ffa24c", GRID="#34345a", BASE="#6e6c93"),
}

def draw_figures(cal, d_disc, f_scep, rows, d_true):
    """Draws every figure twice (light and dark), with transparent backgrounds."""
    for theme, T in THEMES.items():
        suffix = "" if theme == "light" else "_dark"
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": T["INK"],
                             "axes.edgecolor": T["INK"], "axes.labelcolor": T["INK"], "xtick.color": T["INK"],
                             "ytick.color": T["INK"], "axes.spines.top": False, "axes.spines.right": False,
                             "axes.linewidth": 1.2, "savefig.dpi": 200, "savefig.bbox": "tight",
                             "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True})
        _roc(cal, d_disc, f_scep, T, suffix)
        _bars(cal, f_scep, T, suffix)
        _breakeven(cal, T, suffix)
        _measurement(rows, d_true, T, suffix)

def _pct(ax, axis="both"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    if axis in ("x", "both"): ax.xaxis.set_major_formatter(fmt)
    if axis in ("y", "both"): ax.yaxis.set_major_formatter(fmt)

def _roc(cal, d_disc, f_scep, T, suffix):
    ve = cal["Very experienced"]; h, f, d = ve["h"], ve["f"], ve["d"]
    cols = {"Inexperienced": T["PINK"], "Moderately experienced": T["ORANGE"], "Very experienced": T["OK"]}
    cc = np.linspace(-4, 6, 400)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], ls=":", color=T["MUTED"], lw=1)
    ax.text(0.86, 0.80, "no skill", color=T["MUTED"], fontsize=9, rotation=41)
    ax.plot(F(cc), H(d, cc), color=T["OK"], lw=1.6, alpha=0.6)
    ax.plot(F(cc), H(d_disc, cc), color=T["INK"], lw=1.6, ls="--", alpha=0.7)
    for xy in ((f_scep, 0.70), (f, 0.70)):
        ax.annotate("", xy=xy, xytext=(f, h), arrowprops=dict(arrowstyle="->", color=T["MUTED"], lw=1.2))
    for g, v in cal.items():
        ax.scatter([v["f"]], [v["h"]], s=80, color=cols[g], zorder=5)
    ax.scatter([f_scep], [0.70], s=80, facecolor="none", edgecolor=T["OK"], linewidth=2, zorder=5)
    ax.scatter([f], [0.70], s=80, facecolor="none", edgecolor=T["INK"], linewidth=2, zorder=5)
    entries = [("f", T["PINK"], "Inexperienced readers (reported)"), ("f", T["ORANGE"], "Moderately experienced (reported)"),
               ("f", T["OK"], "Very experienced (reported)"),
               ("h", T["OK"], f"Very experienced, more sceptical: 70% caught,\n   {f_scep*100:.0f}% false overrides (model)"),
               ("h", T["INK"], f"Very experienced, better discrimination: 70%\n   caught, {f*100:.0f}% false overrides (model)")]
    y = 0.43
    for kind, col, t in entries:
        if kind == "f": ax.scatter([0.45], [y], s=60, color=col)
        else: ax.scatter([0.45], [y], s=60, facecolor="none", edgecolor=col, linewidth=2)
        ax.text(0.48, y, t, fontsize=8.5, color=T["INK"] if kind == "h" else col, va="top" if "\n" in t else "center")
        y -= 0.10 if "\n" in t else 0.06
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False-override rate\n(wrong when the AI's suggestion was right)")
    ax.set_ylabel("Catch rate\n(right when the AI's suggestion was wrong)")
    for setter in (ax.set_xticks, ax.set_yticks): setter([0, .25, .5, .75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    fig.savefig(f"fig_readers_roc{suffix}.png"); plt.close(fig)

def _bars(cal, f_scep, T, suffix):
    ve = cal["Very experienced"]; h, f = ve["h"], ve["f"]
    labels = ["AI\nalone", "Baseline\nreview", "More\nsceptical", "Better\ndiscrimination"]
    cols = [T["BASE"], T["INK"], T["PINK"], T["OK"]]
    panels = (("Catch rate (AI's errors corrected)", [0, h, .70, .70]),
              ("False-override rate", [0, f, f_scep, f]),
              ("Combined accuracy", [A_STUDY, acc(A_STUDY, h, f), acc(A_STUDY, .70, f_scep), acc(A_STUDY, .70, f)]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(wspace=0.3))
    for ax, (title, vals) in zip(axes, panels):
        bars = ax.bar(range(4), [v * 100 for v in vals], color=cols, width=0.62)
        for i, (bb, v) in enumerate(zip(bars, vals)):
            txt = "–" if (i == 0 and title != "Combined accuracy") else f"{v * 100:.0f}%"
            ax.text(bb.get_x() + bb.get_width() / 2, v * 100 + 1.5, txt, ha="center", fontsize=10, color=T["INK"])
        ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(0, 100); ax.set_title(title, loc="left", fontsize=11, color=T["INK"]); _pct(ax, "y")
        ax.grid(axis="y", color=T["GRID"], lw=0.8); ax.set_axisbelow(True)
    axes[2].axhline(A_STUDY * 100, color=T["MUTED"], ls=":", lw=1)
    fig.savefig(f"fig_scepticism_vs_discrimination_bars{suffix}.png"); plt.close(fig)

def _breakeven(cal, T, suffix):
    cols = {"Inexperienced": T["PINK"], "Moderately experienced": T["ORANGE"], "Very experienced": T["OK"]}
    aa = np.linspace(0.4, 0.99, 300)
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.axhline(0, color=T["INK"], lw=1)
    for g, v in cal.items():
        be = v["h"] / (v["h"] + v["f"])
        ax.plot(aa * 100, (acc(aa, v["h"], v["f"]) - aa) * 100, color=cols[g], lw=2,
                label=f"{g} readers: break even at {be * 100:.0f}%")
        ax.scatter([be * 100], [0], color=cols[g], s=35, zorder=5)
    ax.axvline(70, color=T["MUTED"], ls=":", lw=1); ax.text(70.6, 14, "AI accuracy in\nthe study (70%)", fontsize=8.5, color=T["MUTED"])
    ax.text(99, 1.0, "review improves on the AI", fontsize=8.5, color=T["MUTED"], ha="right")
    ax.text(99, -2.4, "review makes it worse", fontsize=8.5, color=T["MUTED"], ha="right")
    leg = ax.legend(loc="lower left", frameon=False, fontsize=8.8)
    for t in leg.get_texts(): t.set_color(T["INK"])
    ax.set_xlabel("AI accuracy"); ax.set_ylabel("Change in accuracy from the reader's review\n(percentage points)")
    _pct(ax, "x"); ax.set_xlim(40, 100); ax.set_ylim(-24, 22); ax.grid(axis="y", color=T["GRID"], lw=0.8)
    fig.savefig(f"fig_readers_breakeven{suffix}.png"); plt.close(fig)

def _measurement(rows, d_true, T, suffix):
    ns = [r[0] for r in rows]; lo = [r[1] for r in rows]; hi = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.fill_between(ns[1:], lo[1:], hi[1:], color=T["OK"], alpha=0.2, lw=0)
    ax.plot(ns[1:], lo[1:], color=T["OK"], lw=1.5); ax.plot(ns[1:], hi[1:], color=T["OK"], lw=1.5)
    ax.errorbar([12], [d_true], yerr=[[d_true - lo[0]], [hi[0] - d_true]], fmt="o", color=T["PINK"], capsize=5, lw=2)
    ax.text(13.5, hi[0] - 0.03, "the study's design:\n12 errors, 28 correct\ncases per reader", fontsize=8.5, color=T["PINK"], va="top")
    ax.text(110, 1.12, "with 2,000 audited\ncorrect cases", fontsize=8.5, color=T["OK"])
    ax.axhline(d_true, color=T["INK"], ls="--", lw=1); ax.text(250, d_true + 0.04, "true value", fontsize=9, color=T["INK"])
    ax.axhline(0, color=T["MUTED"], lw=0.8); ax.text(250, 0.03, "no skill", fontsize=8.5, color=T["MUTED"])
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([12, 25, 50, 100, 200, 400]); ax.set_xticklabels(["12", "25", "50", "100", "200", "400"])
    ax.set_xlabel("Known-error cases per reader"); ax.set_ylabel("Estimated sensitivity (d′)")
    ax.grid(axis="y", color=T["GRID"], lw=0.8)
    fig.savefig(f"fig_readers_measurement{suffix}.png"); plt.close(fig)

if __name__ == "__main__":
    main()
