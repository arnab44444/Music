"""Figures for the manuscript (reads tahc/outputs only; writes paper/figs/*.pdf).

Fig1: per-bar token block of each conditioning variant (schematic).
Fig2: boundary transition behaviour (pre vs post progress) per variant and plan set.
Fig3: model size vs adherence / timing / early-EOS for static, section, lookahead.
Fig4: CFG weight selection on validation cases.
Numbers: case values averaged over seeds, then over cases (same as analyze.py).
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "src"))
from analyze import case_transition_table  # noqa: E402

OUT = Path(__file__).resolve().parent / "figs"; OUT.mkdir(exist_ok=True)
MM = 1 / 25.4
# validated categorical palette (dataviz reference instance, light mode), fixed order
C = {"static": "#257de0", "section": "#f47230", "lookahead": "#00b894", "btc": "#f2a600",
     "gated": "#ee7fac", "fullplan": "#008a17", "cfg": "#6a4ce2", "real": "#4d4d4d"}
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})


def load(eval_dir):
    rows = []
    for d in sorted(Path(eval_dir).iterdir()):
        if not (d / "pieces.csv").exists():
            continue
        if d.name == "real_reference":
            cfg, seed = "real", 0
        else:
            m = re.match(r"(transformer|lstm)_([a-z][a-z0-9]*)_s(\d+)(_w[\d.]+)?$", d.name)
            if not m:
                continue
            cfg = f"{m.group(1)}_{m.group(2)}" + (m.group(4) or ""); seed = int(m.group(3))
        p = pd.read_csv(d / "pieces.csv"); p["cfg"] = cfg; p["seed"] = seed
        t = d / "transitions.csv"
        if t.exists() and t.stat().st_size > 2:
            p = p.merge(case_transition_table(pd.read_csv(t)), on=["set", "case"], how="left")
        rows.append(p)
    df = pd.concat(rows, ignore_index=True)
    num = df.select_dtypes("number").columns.difference(["case", "seed"])
    return df.groupby(["set", "cfg", "case"])[list(num)].mean().reset_index()


def means(case):
    return case.groupby(["set", "cfg"]).mean(numeric_only=True)


def seed_sd(eval_dir, metrics):
    """SD over training seeds of the per-seed means over cases (for error bars)."""
    rows = []
    for d in sorted(Path(eval_dir).iterdir()):
        m = re.match(r"transformer_([a-z]+)_s(\d+)$", d.name)
        if not m or not (d / "pieces.csv").exists():
            continue
        p = pd.read_csv(d / "pieces.csv")
        t = d / "transitions.csv"
        if t.exists() and t.stat().st_size > 2:
            p = p.merge(case_transition_table(pd.read_csv(t)), on=["set", "case"], how="left")
        g = p.groupby("set")[[k for k in metrics if k in p.columns]].mean()
        g["cfg"] = "transformer_" + m.group(1); g["seed"] = int(m.group(2))
        rows.append(g.reset_index())
    df = pd.concat(rows)
    return df.groupby(["set", "cfg"])[metrics].std(ddof=1)


# ---------------------------------------------------------------- Fig 1
def fig1():
    rows = [
        ("C0 static", [("hdr", "global G×4")], []),
        ("C1 section", [], [("C", "C×4")]),
        ("C2 lookahead", [], [("C", "C×4"), ("N", "N×4"), ("B", "BTC")]),
        ("btc", [], [("C", "C×4"), ("B", "BTC")]),
        ("gated", [], [("C", "C×4"), ("N", "N×4*"), ("B", "BTC*")]),
        ("fullplan", [("hdr", "plan: 8×(N×4, len)")], [("C", "C×4"), ("B", "BTC")]),
    ]
    col = {"C": C["section"], "N": C["lookahead"], "B": C["btc"], "hdr": C["static"], "bar": "#bdbdbd", "note": "#ededed"}
    fig, ax = plt.subplots(figsize=(174 * MM, 52 * MM))
    ax.set_xlim(0, 100); ax.set_ylim(-1.1, len(rows) - 0.4); ax.axis("off")

    def box(x, y, w, kind, text, txtcol=INK):
        ax.add_patch(FancyBboxPatch((x, y - 0.3), w, 0.6, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=col[kind], ec="white", lw=1.2))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=6, color=txtcol)

    for i, (name, hdr, blk) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.text(0, y, name, ha="left", va="center", fontsize=6.8, color=INK, fontweight="bold")
        x = 13
        w_hdr = 18
        if hdr:
            box(x, y, w_hdr, "hdr", hdr[0][1], "white")
        else:
            ax.text(x + w_hdr / 2, y, "(window header =\nfirst bar's block)", ha="center", va="center", fontsize=5.5, color=INK2)
        x += w_hdr + 1.5
        box(x, y, 6, "bar", "Bar"); x += 6
        for kind, txt in blk:
            w = 10 if kind != "B" else 8
            box(x, y, w, kind, txt, "white" if kind in ("C", "N") else INK); x += w
        box(x, y, 22, "note", "note events of the bar", INK2); x += 22 + 1.0
        ax.text(x, y, "Bar …", ha="left", va="center", fontsize=6.5, color=INK2)
    ax.text(0, -0.75, "C×4: current-section controls (instrument set, density, polyphony, register).  N×4: next-section controls.  "
            "BTC: bars until the section changes (1–8, ≥9).\n*: next controls hidden (C×4 repeated) and BTC = '>2' unless the change is ≤ 2 bars away.",
            ha="left", va="center", fontsize=5.6, color=INK2, wrap=True)
    fig.savefig(OUT / "fig1_variants.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---------------------------------------------------------------- Fig 2
def fig2(m):
    order = [("transformer_static", "C0 static", "static"), ("transformer_section", "C1 section", "section"),
             ("transformer_btc", "btc", "btc"), ("transformer_lookahead", "C2 lookahead", "lookahead"),
             ("transformer_gated", "gated", "gated"), ("transformer_fullplan", "fullplan", "fullplan"),
             ("transformer_lookaheadcfg_w2", "C2 + CFG (w=2)", "cfg"), ("real", "real excerpt", "real")]
    sets = [("real", "Real plans"), ("swap", "Swap plans"), ("contrast", "Contrast plans")]
    fig, axs = plt.subplots(1, 3, figsize=(174 * MM, 56 * MM), sharey=True)
    for ax, (s, title) in zip(axs, sets):
        ys = []
        for k, (cfg, lab, ck) in enumerate(order):
            if (s, cfg) not in m.index:
                continue
            pre, post = m.loc[(s, cfg), "tr_pre"], m.loc[(s, cfg), "tr_post"]
            y = len(order) - 1 - k; ys.append((y, lab))
            ax.plot([pre, post], [y, y], color=C[ck], lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([pre], [y], s=22, facecolor="white", edgecolor=C[ck], lw=1.3, zorder=3)
            ax.scatter([post], [y], s=22, color=C[ck], edgecolor="white", lw=0.8, zorder=4)
        ax.axvline(0, color=INK2, lw=0.5, ls=(0, (2, 2))); ax.axvline(1, color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.set_xlim(-0.08, 1.08); ax.set_title(title, color=INK, loc="left")
        ax.set_xlabel("progress toward new target")
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks([len(order) - 1 - k for k in range(len(order))]); axs[0].set_yticklabels([o[1] for o in order])
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig2_transitions.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---------------------------------------------------------------- Fig 3
def fig3():
    sizes = [("eval_small", 3.24), ("eval_medium", 10.77), ("eval", 25.38), ("eval_large", 59.28)]
    ms = {n: means(load(R / "outputs" / n)) for n, _ in sizes}
    sds = {n: seed_sd(R / "outputs" / n, ["den_acc1", "tr_sharp", "entry_early", "eos_suppressed"]) for n, _ in sizes}
    panels = [("real", "den_acc1", "Density accuracy (±1 bin), real"),
              ("swap", "tr_sharp", "Transition sharpness, swap"),
              ("real", "entry_early", "Early instrument entry, real"),
              ("swap", "eos_suppressed", "Early-EOS attempts per case, swap")]
    vs = [("transformer_static", "C0 static", "static", "o"), ("transformer_section", "C1 section", "section", "s"),
          ("transformer_lookahead", "C2 lookahead", "lookahead", "^")]
    fig, axs = plt.subplots(1, 4, figsize=(174 * MM, 46 * MM))
    for ax, (s, met, title) in zip(axs, panels):
        for cfg, lab, ck, mk in vs:
            xs = [p for n, p in sizes if (s, cfg) in ms[n].index]
            yv = [ms[n].loc[(s, cfg), met] for n, p in sizes if (s, cfg) in ms[n].index]
            ev = [sds[n].loc[(s, cfg), met] for n, p in sizes if (s, cfg) in ms[n].index]
            ax.errorbar(xs, yv, yerr=ev, color=C[ck], lw=1.6, marker=mk, ms=4, mec="white", mew=0.6, label=lab,
                        capsize=2, elinewidth=0.8)
        ax.set_xscale("log"); ax.set_xticks([p for _, p in sizes]); ax.set_xticklabels(["3M", "11M", "25M", "59M"])
        ax.minorticks_off(); ax.set_title(title, loc="left", color=INK); ax.set_xlabel("parameters")
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), handlelength=1.8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig3_scale.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ---------------------------------------------------------------- Fig 4
def fig4():
    j = json.load(open(R / "outputs" / "cfg_choice.json"))
    g = pd.DataFrame(j["grid"])
    fig, axs = plt.subplots(1, 2, figsize=(84 * MM, 40 * MM))
    for col_, lab, ck, mk in [("score", "selection criterion", "cfg", "o"), ("contrast_den_acc1", "contrast density acc.", "lookahead", "s"),
                              ("real_den_acc1", "real density acc.", "section", "^")]:
        axs[0].plot(g.w, g[col_], color=C[ck], marker=mk, ms=3.5, lw=1.4, mec="white", mew=0.5, label=lab)
    axs[0].set_xlabel("guidance weight w"); axs[0].set_title("Adherence (validation)", loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=5.8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1), handlelength=1.4, columnspacing=0.8)
    axs[1].plot(g.w, g.eos_suppressed, color=C["cfg"], marker="o", ms=3.5, lw=1.4, mec="white", mew=0.5)
    axs[1].set_xlabel("guidance weight w"); axs[1].set_title("Early-EOS attempts / case", loc="left")
    for ax in axs:
        ax.set_xticks(g.w); ax.axvline(j["w_star"], color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig4_cfg.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2(means(load(R / "outputs" / "eval")))
    fig3()
    fig4()
    print("figures written to", OUT)
