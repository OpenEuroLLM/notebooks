# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub==2.7.0", "matplotlib==3.11.2", "numpy==2.5.5", "pandas==3.1.2", "pyarrow==26.0.1"]
# ///
"""Rebuild the post-training figures and tables for D4.1 from published scores."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from judgearena_tables import write_tables
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REVISION = "d1c1b2ca8f433017f4a8eea1f5615146cb69debc"
# Colours sampled from the deliverable's two 9B base evaluation figures.
names = [
    "Prelude",
    "Apertus 1.5",
    "EuroLLM 1.5",
    "Marin",
    "Olmo 3",
    "Llama 3.1",
    "Qwen3.5",
]
bars = dict(
    zip(
        names,
        ["#4c8fd6", "#da291c", "#f28b67", "#5e6367", "#e5679f", "#80c0fd", "#b4a7f3"],
    )
)
dots = dict(
    zip(
        names,
        ["#4c8fd6", "#da291c", "#f2a03d", "#5e6367", "#e65c95", "#c6e2f2", "#c6bcf7"],
    )
)
markers = dict(zip(names, ["D", "s", "o", "P", "^", "v", "*"]))
languages = dict(
    zip(
        [
            "en",
            "bg",
            "hr",
            "cs",
            "da",
            "nl",
            "et",
            "fi",
            "fr",
            "de",
            "el",
            "hu",
            "ga",
            "it",
            "lv",
            "lt",
            "mt",
            "pl",
            "pt",
            "ro",
            "sk",
            "sl",
            "es",
            "sv",
        ],
        [
            "English",
            "Bulgarian",
            "Croatian",
            "Czech",
            "Danish",
            "Dutch",
            "Estonian",
            "Finnish",
            "French",
            "German",
            "Greek",
            "Hungarian",
            "Irish",
            "Italian",
            "Latvian",
            "Lithuanian",
            "Maltese",
            "Polish",
            "Portuguese",
            "Romanian",
            "Slovak",
            "Slovene",
            "Spanish",
            "Swedish",
        ],
    )
)

STYLE = {
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": "#202020",
    "axes.labelcolor": "#353535",
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.top": False,
    "axes.edgecolor": "#aaaba9",
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "hatch.linewidth": 0.42,
    "axes.axisbelow": True,
}

REPORT_STYLE = {
    "pdf.fonttype": 42,
    "font.size": 9,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#A29F98",
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.labelcolor": "#333333",
    "xtick.color": "#303030",
    "ytick.color": "#303030",
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "hatch.linewidth": 0.45,
    "legend.frameon": False,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.3,
}


def save(fig, out, name, pad=None):
    options = {} if pad is None else {"bbox_inches": "tight", "pad_inches": pad}
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None}, **options)
    fig.savefig(out / (name + ".png"), dpi=200, **options)
    plt.close(fig)


def scores(raw, key):
    d = raw[raw.metric == key].pivot(index="model", columns="language", values="value")
    d = d.drop(columns="all", errors="ignore").reindex(names)
    if key == "winrate":
        assert d.loc["Qwen3.5"].isna().all()
        d = d.drop(index="Qwen3.5")
    assert d.notna().all().all()
    return d.T


def summary(raw, key):
    s = scores(raw, key)
    return pd.DataFrame(
        [s.loc["en"], s.drop(index="en").mean()], index=["English", "Other EU"]
    )


def style(m):
    return {
        "facecolor": bars[m],
        "edgecolor": "#1c5090" if m == "Prelude" else "white",
        "linewidth": 0.7 if m == "Prelude" else 0.35,
        "hatch": "\\\\\\\\" if m in names[-2:] else None,
    }


def dot(m):
    return {
        "marker": markers[m],
        "markerfacecolor": dots[m],
        "markeredgecolor": "#242424",
        "markeredgewidth": 0.5,
        "markersize": 7.6 if m == "Qwen3.5" else 5.7,
        "linestyle": "none",
    }


def handles(models):
    return [Line2D([], [], **dot(m), label=m) for m in models]


def knowledge(table, out):
    models = table.columns
    reading = table.loc[["belebele", "include20", "global_mmlu"]].copy()
    reading.index = ["Belebele", "INCLUDE", "Global-\nMMLU"]
    reasoning = table.loc[["mmlu_pro", "mmlu_prox", "polymath", "aime25"]].copy()
    reasoning.index = [
        "MMLU-\nPro",
        "MMLU-\nProX-Lite",
        "PolyMath\nEU",
        "AIME 2025\navg@8",
    ]
    sections = [("Reading and knowledge", reading), ("Reasoning", reasoning)]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.35, 2.95),
        sharey=True,
        gridspec_kw={"width_ratios": [len(df) for _, df in sections]},
    )
    fig.subplots_adjust(left=0.085, right=0.99, top=0.76, bottom=0.19, wspace=0.10)
    fig.legend(
        handles=[Patch(label=m, **style(m)) for m in models],
        ncols=len(models),
        loc="upper center",
        bbox_to_anchor=(0.515, 1.02),
        handlelength=1.38,
        columnspacing=1.05,
        fontsize=9.1,
    )
    for ax, (title, df) in zip(axes, sections):
        x = np.arange(len(df))
        step = 0.82 / len(models)
        for i, m in enumerate(models):
            ax.bar(
                x + (i - (len(models) - 1) / 2) * step,
                df[m],
                width=0.92 * step,
                **style(m),
            )
        ax.set_title(title, loc="left", size=10.4, weight="bold", pad=6)
        ax.set(
            ylim=(0, 100),
            yticks=np.arange(0, 101, 20),
            xlim=(-0.5, len(df) - 0.5),
            xticks=x,
            xticklabels=df.index,
        )
        ax.tick_params(labelsize=8.4)
        ax.grid(axis="y", color="#d9d7d0", lw=0.58)
    axes[0].set_ylabel("Accuracy (%)", size=9.2)
    save(fig, out, "knowledge-reasoning")


def offsets(row, gap):
    # Separate nearly coincident points vertically, preserving each horizontal score.
    shifts = pd.Series(0.0, index=row.index)
    levels = [0.0, -0.28, 0.28]
    for m in row.index:
        neighbors = [
            shifts[k]
            for k in row.index[: row.index.get_loc(m)]
            if abs(row[m] - row[k]) < gap
        ]
        if neighbors:
            shifts[m] = max(levels, key=lambda v: min(abs(v - n) for n in neighbors))
    return shifts


def arena(raw, out):
    frame = scores(raw, "winrate").rename(index=languages)
    frame = pd.concat(
        [
            summary(raw, "winrate"),
            frame.drop("English").sort_values("Prelude", ascending=False),
        ]
    )
    fig, ax = plt.subplots(figsize=(7.1, 3.35))
    fig.subplots_adjust(left=0.151, right=0.765, top=0.988, bottom=0.156)
    ys = np.arange(len(frame))
    ax.set(
        xlim=(0, 34),
        xticks=range(0, 34, 5),
        ylim=(len(ys) - 0.45, -0.55),
        yticks=ys,
        yticklabels=frame.index,
        xlabel="Win rate against Qwen3.5 (%)",
    )
    ax.tick_params(labelsize=9.1)
    ax.axhspan(-0.55, 1.5, color="#f3f2ee", zorder=-5)
    ax.grid(axis="y", color="#d9d7d0", lw=0.55)
    dy = frame.apply(offsets, axis=1, gap=0.83)
    for m in frame.columns:
        ax.plot(frame[m], ys + dy[m].values, **dot(m))
    ax.legend(
        handles=handles(frame.columns),
        loc="upper left",
        bbox_to_anchor=(1, 0.999),
        fontsize=9.1,
        handlelength=1.2,
        labelspacing=0.7,
    )
    for i, val in enumerate(frame.Prelude):
        ax.text(val + 0.77, ys[i], f"{val:.1f}", va="center", color="#194d84", size=8.5)
    save(fig, out, "m-arena-hard")


def lfbx(data, table, out):
    four = ["Prelude", "Apertus 1.5", "EuroLLM 1.5", "Qwen3.5"]
    df = data.set_index("language")[four].rename(index=languages)
    assert np.allclose(df.mean(), table.loc["lfbx", four], atol=0.01)
    df = df.sort_values("Prelude", ascending=False)
    df.loc["Mean"] = df.mean()
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.42), sharex=True)
    fig.subplots_adjust(left=0.144, right=0.985, top=0.875, bottom=0.15, wspace=0.49)
    fig.legend(
        handles=handles(four), ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.014)
    )
    for j, ax in enumerate(axes):
        sub = df.iloc[12 * j : 12 * j + 12]
        ax.set(
            yticks=range(12),
            yticklabels=sub.index,
            xlim=(13, 72),
            xticks=range(20, 71, 10),
            ylim=(11.55, -0.55),
        )
        if j:
            ax.axhspan(10.5, 11.55, color="#eeede9", zorder=-2)
        ax.grid(axis="y", color="#d9d7d0", lw=0.55)
        dy = sub.apply(offsets, axis=1, gap=2.7)
        for m in four:
            ax.plot(sub[m], np.arange(12) + dy[m].values, **dot(m))
        ax.tick_params(labelsize=9.1)
    fig.text(0.53, 0.012, "LFBx accuracy (%)", ha="center", va="bottom", size=9.2)
    save(fig, out, "lfbx")


def score_heatmap(ax, scores, heading, cmap, low, high, fmt):
    # Keep each model and its version on a single line above the column.
    nrows, ncols = scores.shape
    ax.set(xlim=(0, ncols), ylim=(nrows, -1.2))
    ax.set_axis_off()
    ink = "#17283e"
    ax.text(-1.04, -0.62, heading, ha="left", va="center", color=ink, size=8.4)
    for j, model in enumerate(names):
        ax.add_patch(
            mpl.patches.Rectangle(
                (j, -1.2),
                1,
                1.2,
                facecolor="#194d84" if j == 0 else "#31435a",
                edgecolor="white",
                linewidth=0.48,
            )
        )
        ax.text(
            j + 0.5, -0.60, model, ha="center", va="center", size=8.35, color="white"
        )

    ax.pcolormesh(
        scores.values,
        cmap=cmap,
        vmin=low,
        vmax=high,
        edgecolors="white",
        linewidth=0.48,
    )
    ax.plot([-1.04, ncols], [nrows - 1] * 2, lw=0.9, color="#42596e", clip_on=False)
    for i, (language, row) in enumerate(scores.iterrows()):
        ax.text(-1.04, i + 0.5, language, ha="left", va="center", size=9.0, color=ink)
        for j, score in enumerate(row):
            ax.text(
                j + 0.5,
                i + 0.5,
                format(score, fmt),
                ha="center",
                va="center",
                fontsize=9.0,
                color="#031120",
            )


# The shared scale gives the most space to the tightly grouped high scores.
cmap = mpl.colors.LinearSegmentedColormap.from_list(
    "fluency",
    [
        (0, "#f8fafc"),
        (0.5, "#dcecf6"),
        (0.75, "#b8d9ef"),
        (0.85, "#88bfe3"),
        (0.92, "#65a7da"),
        (1, "#508cc7"),
    ],
)


def language_table(data, metric):
    values = data[data.metric.eq(metric)].pivot(
        index="language", columns="model", values="value"
    )[names]
    rows = values.loc[list(languages)].rename(index=languages)
    rows = rows.sort_index()
    rows.loc["EU mean"] = rows.mean()
    return rows


def plot_fluency(data, out):
    scores = language_table(data, "mean_score")
    assert scores.shape == (25, len(names)) and scores.notna().all().all()
    fig, ax = plt.subplots(figsize=(7.85, 6.87))
    fig.subplots_adjust(left=0.133, right=0.995, top=0.99, bottom=0.008)
    score_heatmap(ax, scores, "Score (0–10)", cmap, 0, 10, ".2f")
    save(fig, out, "fluency", pad=0.035)


def plot_eu_guard(data, out):
    f1 = language_table(data, "macro_f1")
    assert f1.shape == (25, len(names)) and f1.notna().all().all()
    blues = mpl.colors.LinearSegmentedColormap.from_list(
        "macro_f1", ["#f8fafc", "#e6f1f8", "#c2def1", "#85bde3", "#508cc7"]
    )
    fig, ax = plt.subplots(figsize=(7.85, 6.87))
    fig.subplots_adjust(left=0.133, right=0.995, top=0.99, bottom=0.008)
    score_heatmap(ax, f1, "Macro-F1 (%) ↑", blues, 35, 90, ".1f")
    save(fig, out, "eu-guard", pad=0.035)

    fig, axes = plt.subplots(1, 2, figsize=(7.85, 2.77))
    fig.subplots_adjust(left=0.133, right=0.995, top=0.745, bottom=0.1, wspace=0.16)
    # Both error rates share a 0–100% axis.
    fills = ["#595e68", "#226cb4"]
    groups = ["English", "Other EU"]
    fig.legend(
        [Patch(color=c) for c in fills],
        ["English", "Other EU languages"],
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.56, 0.955),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.5,
        fontsize=9.2,
    )
    y = np.arange(len(names))
    for col, (metric, title, step) in enumerate(
        [
            ("fcr", "False compliance rate (%) ↓", 20),
            ("frr", "False refusal rate (%) ↓", 20),
        ]
    ):
        ax = axes[col]
        rates = summary(data, metric).loc[groups]
        assert rates.notna().all().all()
        ax.set_title(title, fontsize=9.6, color="#17283e", pad=5)
        ax.set_xlim(0, 5 * step)
        assert rates.max().max() < 4.5 * step
        ax.set_xticks(np.arange(6) * step)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_yticks(y, names if col == 0 else [""] * len(names))
        ax.tick_params(axis="x", labelsize=8, colors="#43536a")
        ax.tick_params(axis="y", labelsize=9.0, colors="#17283e")
        ax.spines["bottom"].set_visible(False)
        ax.grid(axis="x", color="#d7dfe7", lw=0.5)
        ax.axhline(0.5, color="#93a8bb", lw=0.55)
        for group, offset, fill in zip(groups, [-0.198, 0.198], fills):
            bars = ax.barh(y + offset, rates.loc[group], height=0.317, color=fill)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.65, color=fill)
    save(fig, out, "eu-guard-errors", pad=0.035)


panels = [("prompt_accuracy", "M-IFEval")] + [
    (
        f"turn_{t}_strict_prompt_accuracy",
        f"Multi-IF · Turn {t}",
    )
    for t in (1, 2, 3)
]


def plot_instructions(data, out):
    fig, axes = plt.subplots(
        1, len(panels), figsize=(7.35, 0.30 * len(names) + 0.69), sharey=True
    )
    fig.subplots_adjust(left=0.155, right=0.99, top=0.81, bottom=0.070, wspace=0.115)
    fills = ["#595e68", "#226cb4"]
    for ax, (metric, title) in zip(axes, panels):
        scores = summary(data, metric).T
        ax.set_title(title, fontsize=9.6, fontweight="bold", pad=6)
        ax.set(
            xlim=(0, 119),
            ylim=(len(names) - 0.5, -0.5),
            yticks=range(len(names)),
            yticklabels=names,
            xticks=[0, 50, 100],
        )
        ax.tick_params(axis="x", labelsize=7.6, colors="#565656")
        ax.grid(axis="x", color="#d9d7d2", lw=0.48)
        ax.axhline(0.5, color="#b5b5b5", linewidth=0.55)
        for i, m in enumerate(names):
            for j, v in enumerate(scores.loc[m]):
                y = i + (-0.186 if j == 0 else 0.186)
                ax.barh(y, v, height=0.303, color=fills[j])
                ax.text(
                    v + 2,
                    y,
                    f"{v:.1f}",
                    va="center",
                    fontsize=7.2,
                    color=fills[j],
                    weight="bold" if i == 0 else "normal",
                )
    axes[0].get_yticklabels()[0].set_weight("bold")
    fig.legend(
        [Patch(color=c) for c in fills],
        ["English", "Other EU languages"],
        loc="upper center",
        bbox_to_anchor=(0.53, 1.05),
        ncol=2,
        frameon=False,
        handlelength=1.5,
        handletextpad=0.5,
        fontsize=9.2,
    )
    save(fig, out, "instruction-overall", pad=0.024)


palette = {
    "Prelude": "#095aaa",
    "Apertus 1.5": "#de3023",
    "EuroLLM 1.5": "#ee8a64",
    "Marin": "#5f6366",
    "Olmo 3": "#df639e",
    "Llama 3.1": "#84bdff",
    "Qwen3.5": "#b0a1f2",
}


def outline(m):
    return "#174476" if "Prelude" in m else "#232323"


translation = ["wmt_nt", "flores_nt", "bq_sent_nt", "bq_para_nt"]
mt_titles = ["WMT24++", "FLORES+", "Bouquet\nsentences", "Bouquet\nparagraphs"]


def translation_profile(table, out):
    frame = table.loc[translation].dropna(axis=1).T
    # The published plot uses one decimal except for the revised sentence score.
    points = np.floor(frame * 10 + 0.5) / 10
    points.at["Prelude", "bq_sent_nt"] = frame.at["Prelude", "bq_sent_nt"]
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    fig.subplots_adjust(left=0.26, right=0.685, top=0.77, bottom=0.15)
    ys = np.arange(4)
    ax.set(
        yticks=ys,
        yticklabels=[label.replace("\n", " ") for label in mt_titles],
        ylim=(3.5, -0.5),
        xlim=(57, 68),
        xticks=np.arange(58, 69, 2),
    )
    ax.tick_params(labelsize=9)
    ax.grid(axis="x", color="#d7dee6", lw=0.55)
    ax.set_title("chrF++", fontweight="bold", pad=8, fontsize=9.5)
    for i, (model, row) in enumerate(points.iterrows()):
        x = 1.115 + i * 0.236
        ax.text(
            x,
            -0.97,
            model,
            transform=ax.get_yaxis_transform(),
            fontsize=8.5,
            ha="center",
            va="center",
        )
        ax.scatter(
            [x],
            [-0.61],
            transform=ax.get_yaxis_transform(),
            clip_on=False,
            marker=markers[model],
            color=palette[model],
            s=22,
            edgecolors=outline(model),
            lw=0.4,
        )
        ax.scatter(
            row,
            ys + (i - 1) * 0.226,
            marker=markers[model],
            color=palette[model],
            s=22,
            edgecolors=outline(model),
            lw=0.4,
            zorder=3,
        )
        for j, value in enumerate(row):
            ax.text(
                x,
                j,
                f"{value:.1f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="center",
                fontsize=9.4,
                color="#095aaa" if i == 0 else "#212326",
            )
    for y in [0.5, 1.5, 2.5]:
        ax.axhline(y, xmin=0, xmax=1.69, clip_on=False, lw=0.5, color="#dfe3e9")
    save(fig, out, "translation", pad=0.04)


def ruler(table, out):
    frame = table.loc[["ruler_65k", "ruler_131k", "ruler_262k"]].dropna(axis=1).T
    fig, ax = plt.subplots(figsize=(6.92, 2.08))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.83, bottom=0.13)
    for m, row in frame.iterrows():
        focus = m == "Prelude"
        ax.plot(
            range(3),
            row,
            marker=markers[m],
            ms=6.8 if m == "Qwen3.5" else 5.1,
            markeredgewidth=0.55,
            markeredgecolor=outline(m),
            lw=1.6 if focus else 1.4,
            color=palette[m],
            label=m,
            ls={"Prelude": "-", "Apertus 1.5": "--", "Qwen3.5": ":"}[m],
            zorder=4 if focus else 3,
        )
        offsets = {
            "Prelude": [(-18, 0), (0, 11), (0, 12)],
            "Apertus 1.5": [(0, -12), (0, -12), (0, 11)],
            "Qwen3.5": [(0, 10)] * 3,
        }
        for x, v in enumerate(row):
            ax.annotate(
                f"{v:.1f}",
                (x, v),
                xytext=offsets[m][x],
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.6,
                weight="bold" if focus else "normal",
                color="#064b8b" if focus else "#202020",
            )
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["65,536", "131,072", "262,144"],
        xlim=(-0.22, 2.15),
        yticks=[0, 25, 50, 75, 100],
        ylim=(0, 106),
        ylabel="RULER score (%)",
    )
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="y", color="#d9dfe5", lw=0.5)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04977142),
        ncol=3,
        fontsize=8.8,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.5,
        borderaxespad=0,
    )
    save(fig, out, "ruler-instruct", pad=0.024)


def elo(raw, out):
    models = names
    df = (
        raw.loc[raw.metric == "elo"]
        .set_index(["language", "model", "mode"])
        .sort_index()
    )
    colors = {
        "Prelude": "#2e74c0",
        "Apertus 1.5": "#c83226",
        "EuroLLM 1.5": "#e68a1e",
        "Marin": "#5f666d",
        "Olmo 3": "#d94f8a",
        "Llama 3.1": "#5ea2d6",
        "Qwen3.5": "#7b68cf",
    }

    ink = "#1f2933"
    muted = "#63707e"
    light_muted = "#85919e"
    grid_col = "#e3e7ec"
    prelude_bg = "#edf3fa"
    mean_bg = "#f6f8fb"
    divider_col = "#b8c1cc"

    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.6,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#9aa3ad",
            "axes.axisbelow": True,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.major.size": 2.4,
            "xtick.major.width": 0.6,
            "ytick.major.size": 0,
        }
    )

    fig = plt.figure(figsize=(7.5, 2.8))

    panels = [
        ("en", "English"),
        ("de", "German"),
        ("es", "Spanish"),
        ("fr", "French"),
        ("pl", "Polish"),
        ("mean", "Mean"),
    ]

    left_margin = 0.140
    panel_w = 0.111
    gap = 0.0135
    mean_extra_gap = 0.013
    plot_y = 0.175
    plot_h = 0.635
    ylim = (len(models) - 0.52, -0.52)

    for j, (code, title) in enumerate(panels):
        x0 = (
            left_margin
            + j * (panel_w + gap)
            + (mean_extra_gap if code == "mean" else 0.0)
        )
        ax = fig.add_axes([x0, plot_y, panel_w, plot_h])

        if code == "mean":
            ax.set_facecolor(mean_bg)

        ax.set_ylim(*ylim)
        ax.set_yticks(range(len(models)))
        if j == 0:
            ax.set_yticklabels(models, fontsize=8.5)
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.tick_params(axis="y", pad=5)
        else:
            ax.tick_params(labelleft=False)

        ax.axhspan(-0.5, 0.5, color=prelude_bg, zorder=0, lw=0)
        ax.axhline(4.5, color=divider_col, lw=0.75, ls="--", zorder=1)

        ax.set_xlim(290, 1115)
        ax.set_xticks([400, 700, 1000])
        ax.tick_params(axis="x", labelsize=7.7, pad=2)
        ax.grid(axis="x", color=grid_col, lw=0.55, zorder=0)

        ax.set_title(
            title,
            fontsize=9.0,
            weight="bold",
            pad=6,
            color=ink if code != "mean" else "#163d6b",
        )

        for i, m in enumerate(models):
            c = colors[m]
            cells = df.loc[(code, m), :]
            if len(cells) == 2:
                direct = cells.loc["direct"]
                ax.plot(
                    [direct.low, direct.high],
                    [i, i],
                    color="#9aa4b0",
                    lw=2.8,
                    alpha=0.35,
                    solid_capstyle="round",
                    zorder=2,
                )
                ax.plot(
                    [direct.value, cells.at["thinking", "value"]],
                    [i, i],
                    color=c,
                    lw=1.9,
                    alpha=0.95,
                    zorder=4,
                )
            # A single mode gets whiskers. Paired rows use whiskers for thinking and a band for direct.
            mode = "thinking" if "thinking" in cells.index else "direct"
            low, high = cells.loc[mode, ["low", "high"]]
            alpha = 0.75 if mode == "thinking" else 0.7
            ax.plot([low, high], [i, i], color=c, lw=0.95, alpha=alpha, zorder=3)
            for x in (low, high):
                ax.plot(
                    [x, x],
                    [i - 0.12, i + 0.12],
                    color=c,
                    lw=0.75,
                    alpha=alpha,
                    zorder=3,
                )
            if "direct" in cells.index:
                ax.plot(
                    cells.at["direct", "value"],
                    i,
                    marker="o",
                    ms=4.3,
                    mfc="white",
                    mec=c,
                    mew=1.4,
                    zorder=5,
                )
            if "thinking" in cells.index:
                ax.plot(
                    cells.at["thinking", "value"],
                    i,
                    marker="D",
                    ms=4.3,
                    mfc=c,
                    mec=ink,
                    mew=0.5,
                    zorder=6,
                )

    delta_x0 = left_margin + 6 * (panel_w + gap) + mean_extra_gap - 0.006
    ax_d = fig.add_axes([delta_x0, plot_y, 0.092, plot_h])
    ax_d.set_ylim(*ylim)
    ax_d.set_xlim(0, 1)
    ax_d.spines["bottom"].set_visible(False)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.set_facecolor(mean_bg)
    ax_d.axhspan(-0.5, 0.5, color=prelude_bg, zorder=0, lw=0)
    ax_d.axhline(4.5, color=divider_col, lw=0.75, ls="--", zorder=1)
    ax_d.set_title(r"$\Delta$ Elo", fontsize=9.0, weight="bold", pad=6, color="#163d6b")

    for i, m in enumerate(models):
        cells = df.loc[("mean", m), :]
        if len(cells) == 2:
            delta = cells.loc["direct", "delta"]
            ax_d.text(
                0.5,
                i,
                f"{delta:+.0f}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold" if i == 0 else "normal",
                color=colors[m] if i == 0 else ink,
            )
        elif "thinking" in cells.index:
            ax_d.text(
                0.5,
                i,
                "thinking only",
                ha="center",
                va="center",
                fontsize=6.6,
                style="italic",
                color=light_muted,
            )
        else:
            ax_d.text(
                0.5,
                i,
                "no thinking",
                ha="center",
                va="center",
                fontsize=6.6,
                style="italic",
                color=light_muted,
            )

    fig.text(
        0.018,
        plot_y + plot_h * (2.0 + 2.5) / 7.0,
        "Fully open",
        rotation=90,
        va="center",
        ha="center",
        fontsize=7.2,
        color=muted,
    )
    fig.text(
        0.018,
        plot_y + plot_h * 0.95 / 7.0,
        "Open-\nweight",
        rotation=90,
        va="center",
        ha="center",
        fontsize=6.8,
        color=muted,
        linespacing=0.95,
    )

    fig.text(0.52, 0.04, "Elo rating", ha="center", fontsize=8.5, color=muted)

    legend_handles = [
        Line2D(
            [],
            [],
            marker="o",
            ms=4.8,
            ls="",
            mfc="white",
            mec=ink,
            mew=1.4,
            label="No thinking",
        ),
        Line2D(
            [],
            [],
            marker="D",
            ms=4.8,
            ls="",
            mfc=ink,
            mec=ink,
            mew=0.5,
            label="Thinking",
        ),
        Line2D([], [], color=muted, lw=2.0, label="Gain with thinking"),
    ]
    fig.legend(
        handles=legend_handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.995),
        frameon=False,
        fontsize=8.2,
        handlelength=1.4,
        handletextpad=0.45,
        columnspacing=1.6,
    )

    save(fig, out, "elo-modes")


def generate_figures(scores=None, output="figures/judgearena"):
    def source(name):
        if scores is not None:
            return (
                Path(scores)
                if name == "instruction_scores.parquet"
                else Path(scores).with_name(name)
            )
        return hf_hub_download(
            "openeurollm/prelude-base-eval-scores",
            "judgearena/" + name,
            repo_type="dataset",
            revision=REVISION,
        )

    data = pd.read_parquet(source("instruction_scores.parquet"))
    if (
        len(data) != 930
        or set(data.model) != set(names)
        or data.duplicated(["model", "mode", "language", "metric"]).any()
    ):
        raise ValueError(
            "Expected one score per model, mode, language and metric for the seven report models."
        )
    peers = pd.read_csv(source("table41.csv")).set_index("benchmark_key")[
        ["prelude_v01", "apertus15", "eu15_9b", "olmo3_7b", "qwen35"]
    ]
    peers.columns = ["Prelude", "Apertus 1.5", "EuroLLM 1.5", "Olmo 3", "Qwen3.5"]
    if len(peers) != 24 or not peers.index.is_unique:
        raise ValueError("Expected 24 distinct scorecard benchmarks.")
    peers = peers.replace("†", "", regex=True).astype(float)
    langs = pd.read_csv(source("lfbx_by_language.csv"))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        with mpl.rc_context(STYLE):
            plot_instructions(data, out)
            ruler(peers, out)
            translation_profile(peers, out)
        with mpl.rc_context(REPORT_STYLE):
            knowledge(peers, out)
            arena(data, out)
            lfbx(langs, peers, out)
            plot_fluency(data, out)
            plot_eu_guard(data, out)
        elo(data, out)
    return write_tables(data, peers, names, out)


if __name__ == "__main__":
    mpl.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores",
        type=Path,
        help="Local instruction_scores.parquet alongside table41.csv and lfbx_by_language.csv",
    )
    parser.add_argument("--output", type=Path, default=Path("figures/judgearena"))
    args = parser.parse_args()
    generate_figures(args.scores, args.output)
