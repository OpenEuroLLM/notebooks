#!/usr/bin/env python
"""Plot style for the eval-framework figures in Deliverable 4.1.

PLOT_STYLE.md, beside this file, is the guide: names, colours, layout and
caption rules. This module holds the same names and colours as values, plus
the figures already drawn with them. Each figure is written beside its
original as ``<name>_d41.pdf``; the originals and ``report.tex`` are untouched.

Usage:
  python3 d41_style.py --data-dir DIR --out-dir DIR   # build the *_d41.pdf figures
  python3 d41_style.py --check                        # colour-vision and guide checks
``make_report.py`` also builds the figures as part of a full run. ``--check``
needs the ``colorspacious`` package.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

# --- colours -----------------------------------------------------------------
# Seven hues, each with a strong primary and a light secondary shade.
HUES = {
    #          primary    secondary
    "blue":   ("#4c8fd6", "#a6c7eb"),
    "amber":  ("#f2a03d", "#f9d09e"),
    "red":    ("#da291c", "#ed948e"),
    "pink":   ("#e65c95", "#f3aeca"),
    "violet": ("#5a3a9e", "#c6bcf7"),
    "green":  ("#2f8552", "#84d4a2"),
    "grey":   ("#5e6367", "#afb1b3"),
}
BLUE_DEEP = "#1d4f8c"   # Prelude's outline, and a second Prelude series
LLAMA_BLUE = "#c6e2f2"   # Light blue that stays distinct from Qwen's lavender
ALEPH_ACCENT = "#c9dc55"  # Muted Aleph Alpha chartreuse for the harness comparison

INK = "#1f1f1e"         # axis labels, category labels, key text
MUTED = "#6b6a64"       # tick numbers, key headers, baseline, a second y-axis
GRID = "#e4e3dd"        # horizontal grid lines
BAND = "#f3f2ee"        # shaded band behind a summary group or a run stage

SEQUENTIAL = ["#dcebfa", "#a6c7eb", "#4c8fd6", "#1d4f8c", "#102a4c"]   # low to high
DIVERGING = ["#da291c", "#ed948e", "#eeeeea", "#a6c7eb", "#4c8fd6"]    # below, zero, above

# --- names -------------------------------------------------------------------
# Keyed by the label the score files use. Fully open models are drawn solid in
# their hue's primary shade; open-weight models in the secondary shade, hatched.
MODELS = {
    # data label:       name in plots       LaTeX macro         hue       open-weight  marker
    # This is also the order of the models in every bar group and key.
    "Prelude 9B":     ("Prelude-9B-base", r"\preludebase",   "blue",   False, "D"),
    "EuroLLM 1.5 9B": ("EuroLLM 1.5 9B",  r"\eurollm",       "amber",  False, "o"),
    "Apertus 1.5 8B": ("Apertus 1.5 8B",  r"\apertus",       "red",    False, "s"),
    "OLMo 3 7B":      ("Olmo 3 7B",       r"\olmothree",     "pink",   False, "^"),
    "Marin 8B":       ("Marin 8B",        r"\marin",         "grey",   False, "P"),
    "Llama 3.1 8B":   ("Llama 3.1 8B",    r"\llama",         "blue",   True,  "v"),
    "Qwen 3.5 9B":    ("Qwen3.5 9B",      r"\qwenthreefive", "violet", True,  "*"),
}
PRELUDE = "Prelude 9B"
GROUPS = {False: "Fully open", True: "Open-weight"}

# Metric as logged by eval-framework -> name in plots and prose.
METRICS = {
    "Accuracy Normalized Loglikelihood": "accuracy",
    "Accuracy Bayesian Loglikelihood": "Bayesian accuracy",
    "BitsPerByte": "mean-of-ratios BPB",
    "Corpus BPB": "corpus BPB",
    "Prior BPB": "prior BPB",
    "Distributional Correctness Score": "DCS",
}
TOKENS_LABEL = "Training tokens (T)"

# --- type and size -----------------------------------------------------------
# Figures are drawn at the width they are included at, so a point here is a
# point on the page. Text is Computer Modern, the deliverable's body font, as
# bundled with matplotlib. The family has no bold weight; bold names FONT_BOLD.
TEXT_WIDTH_IN = 6.69    # \linewidth in the deliverable: A4 with 2 cm margins
LABEL_PT = 12           # axis labels
TICK_PT = 11            # tick labels
TEXT_PT = 10            # keys and annotations; nothing is set smaller
FONT = "cmr10"
FONT_BOLD = "cmb10"
HATCH = "////"


def name(model: str) -> str:
    return MODELS[model][0]


def is_open_weight(model: str) -> bool:
    return MODELS[model][3]


def color(model: str) -> str:
    if model == "Llama 3.1 8B":
        return LLAMA_BLUE
    primary, secondary = HUES[MODELS[model][2]]
    return secondary if is_open_weight(model) else primary


def axis_label(metric: str, mean: bool = False) -> str:
    text = METRICS[metric]
    return f"Mean {text}" if mean else text[0].upper() + text[1:]


def bar_kwargs(model: str) -> dict:
    """``ax.bar`` / ``Rectangle`` keywords for one model's bar."""
    if is_open_weight(model):
        return dict(facecolor=color(model), edgecolor="white", hatch=HATCH, linewidth=0)
    if model == PRELUDE:
        return dict(facecolor=color(model), edgecolor=BLUE_DEEP, linewidth=0.6)
    return dict(facecolor=color(model), edgecolor="white", linewidth=0.6)


def rc() -> dict:
    """rcParams for one figure; apply with ``plt.rc_context``."""
    return {
        "font.family": "serif",
        "font.serif": [FONT],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,   # cmr10 has no Unicode minus
        "font.size": TEXT_PT,
        "axes.labelsize": LABEL_PT,
        "axes.titlesize": LABEL_PT,            # panel letters only
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": TEXT_PT,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "xtick.labelcolor": MUTED,
        "ytick.labelcolor": MUTED,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "hatch.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "lines.markersize": 3.5,
        "legend.frameon": False,
        "axes.titlelocation": "left",
        "axes.titlepad": 6.0,
    }


def panel_letter(ax, letter: str) -> None:
    """The only text above a panel: its letter, for the caption to refer to."""
    ax.set_title(f"({letter})", fontfamily=FONT_BOLD)


def save(fig, figdir: Path, filename: str) -> str:
    """Write the figure at its drawn size, so type sizes hold on the page."""
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / filename)
    plt.close(fig)
    return f"figures/{filename}"


# --- shared marks for figures that compare the seven models ------------------
def _in_order(models) -> list:
    """The models of a figure in the one order every bar group and key uses: that of ``MODELS``."""
    return [m for m in MODELS if m in set(models)]


def _bars(ax, table, models) -> None:
    """Grouped bars: one group per row of ``table``, one bar per model."""
    import numpy as np

    slots = len(models) + 0.5   # half a bar of gap between the two openness groups
    width = 0.8 / slots
    x = np.arange(len(table))
    for i, model in enumerate(models):
        slot = i + 0.5 * is_open_weight(model)
        ax.bar(x + (slot - (slots - 1) / 2) * width, table[model], width=width, **bar_kwargs(model))
    ax.set_xticks(x, labels=list(table.index), color=INK)
    ax.set_xlim(-0.5, len(table) - 0.5)
    ax.grid(axis="y")


def _dots(ax, table, models) -> None:
    """Dot plot: one row per row of ``table``, one marker per model, no vertical offsets."""
    import numpy as np
    from matplotlib.colors import to_rgba
    from matplotlib.markers import MarkerStyle

    rows = np.arange(len(table))
    for model in models:
        is_prelude = model == PRELUDE
        shape = MODELS[model][4]
        marker = MarkerStyle(shape)
        # Matplotlib shapes have different extents at the same nominal size.
        bounds = marker.get_path().get_extents(marker.get_transform())
        size = 12 if is_prelude else 11 if shape == "*" else 9
        ax.plot(table[model], rows, linestyle="none", marker=marker,
                markersize=size / max(bounds.width, bounds.height), color=color(model), label=name(model),
                markerfacecolor=to_rgba(color(model), 0.88 if is_prelude else 0.72),
                markeredgecolor=BLUE_DEEP if is_prelude else INK, markeredgewidth=0.4,
                zorder=2 if is_prelude or shape == "s" else 3)
    ax.set_yticks(rows, labels=list(table.index), color=INK)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.grid(axis="y")


def _model_key(fig, models, handles=None) -> None:
    """Key below the panels, in plotted order, with Prelude's name in bold."""
    from matplotlib.patches import Patch

    handles = handles or [Patch(label=name(m), **bar_kwargs(m)) for m in models]
    key = fig.legend(handles=handles, loc="outside lower center", ncol=4,
                     columnspacing=1.2, handlelength=1.5, handletextpad=0.5)
    for text, model in zip(key.get_texts(), models):
        if model == PRELUDE:
            text.set_fontfamily(FONT_BOLD)


def fig_hero(data: dict | None, figdir: Path) -> str | None:
    """Overview figure, from ``make_report._hero_data``.

    Top: Prelude's mean English and German accuracy and mean prior BPB across
    training. Below: the final checkpoint beside its peers, one model per row,
    with aligned multilingual and English score columns.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import MultipleLocator

    if data is None:
        return None
    en, de, prior_tok, panel_b = (data[k] for k in ("en", "de", "prior_tok", "panel_b"))

    with plt.rc_context(rc()):
        if panel_b:
            # Keep the trajectory full-width and give the model rows room at 11 pt.
            fig = plt.figure(figsize=(TEXT_WIDTH_IN, 5.2), layout="constrained")
            grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.4])
            ax_a = fig.add_subplot(grid[0])
            comparison = grid[1].subgridspec(1, 2)
            ax_ml = fig.add_subplot(comparison[0])
            ax_en = fig.add_subplot(comparison[1], sharey=ax_ml)
            panel_letter(ax_a, "a")
        else:
            fig = plt.figure(figsize=(TEXT_WIDTH_IN, 2.4), layout="constrained")
            ax_a = fig.add_subplot()

        # --- (a) trajectory: two Prelude series in blue, the second axis in grey ---
        blue = color(PRELUDE)
        if not en.empty:
            ax_a.plot(en.index, en.values, color=blue, marker="o", label="English")
        if not de.empty:
            ax_a.plot(de.index, de.values, color=BLUE_DEEP, marker="s", ls="--", label="German")
        ax_a.set_xlabel(TOKENS_LABEL)
        ax_a.set_ylabel(axis_label("Accuracy Normalized Loglikelihood", mean=True), color=BLUE_DEEP)
        ax_a.tick_params(axis="y", labelcolor=BLUE_DEEP)
        ax_a.set_ylim(0, 1.0)
        ax_a.xaxis.set_major_locator(MultipleLocator(1))
        ax_a.grid(axis="y")
        handles, labels = ax_a.get_legend_handles_labels()
        if prior_tok is not None and not prior_tok.empty:
            ax_p = ax_a.twinx()
            ax_p.plot(prior_tok.index, prior_tok.values, color=MUTED, marker="^",
                      label="Prior BPB (right axis, lower is better)")
            ax_p.set_ylabel(axis_label("Prior BPB", mean=True), color=MUTED)
            ax_p.yaxis.set_major_locator(MultipleLocator(0.1))
            h2, l2 = ax_p.get_legend_handles_labels()
            handles += h2
            labels += l2
        ax_a.legend(handles, labels, loc="lower left", ncol=3, handlelength=1.8,
                    columnspacing=1.6, borderaxespad=0.2)

        if panel_b:
            # Open-weight models first; rank each group by descending English score.
            rows = []
            for open_weight in (True, False):
                models = sorted(
                    (m for m in panel_b["models"] if is_open_weight(m) == open_weight),
                    key=panel_b["en"].get, reverse=True,
                )
                if models:
                    rows.append((GROUPS[open_weight], None))
                    rows.extend((name(m), m) for m in models)

            # Share a zero-based scale, with only enough headroom for value labels.
            score_limit = 1.22 * max(0.1, panel_b["en"].max(), panel_b["ml"].max())
            for ax, label, series in ((ax_ml, "Multilingual", panel_b["ml"]),
                                      (ax_en, "English", panel_b["en"])):
                for y, (_, m) in enumerate(rows):
                    if m is not None:
                        bar = ax.barh(y, series.get(m, np.nan), height=0.68, **bar_kwargs(m))
                        ax.bar_label(bar, fmt="%.2f", padding=4)
                ax.text(0, -1, label, transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=LABEL_PT)
                ax.set_xlim(0, score_limit)
                ax.set_xticks([])
                ax.spines["bottom"].set_visible(False)

            model_rows = []
            for y, (label, m) in enumerate(rows):
                if m is None:
                    ax_ml.text(0, y, label, transform=ax_ml.get_yaxis_transform(),
                               ha="left", va="center", color=MUTED)
                else:
                    model_rows.append((y, label, m))
            ax_ml.set_yticks([y for y, _, _ in model_rows],
                             labels=[label for _, label, _ in model_rows], color=INK)
            ax_ml.set_ylim(len(rows) - 0.4, -1.65)
            for tick, (_, _, m) in zip(ax_ml.get_yticklabels(), model_rows):
                if m == PRELUDE:
                    tick.set_fontfamily(FONT_BOLD)
            ax_en.tick_params(axis="y", labelleft=False)

        return save(fig, figdir, "hero_d41.pdf")


HARNESS_TASKS = {
    "arc_challenge": "ARC-Challenge",
    "arc_easy": "ARC-Easy",
    "commonsenseqa": "CommonsenseQA",
    "gpqa": "GPQA",
    "mmlu_humanities": "MMLU (Humanities)",
    "mmlu_other": "MMLU (Other)",
    "mmlu_social_sciences": "MMLU (Social sciences)",
    "mmlu_stem": "MMLU (STEM)",
    "piqa": "PIQA",
    "socialiqa": "SocialIQA",
}


def fig_harness_agreement(rows, figdir: Path) -> str | None:
    """Pair the matched final-checkpoint scores and show their signed difference."""
    import matplotlib.pyplot as plt
    import numpy as np

    if rows.empty:
        return None

    y = np.arange(len(rows))
    heading_pt = 14
    with plt.rc_context(rc()):
        fig, (ax, ax_diff) = plt.subplots(
            1, 2, sharey=True, width_ratios=(4, 1),
            figsize=(TEXT_WIDTH_IN, 3.2), layout="constrained",
        )
        for offset, label, scores, fill in (
            (-0.22, "eval-framework", rows["ef_score"], ALEPH_ACCENT),
            (0.22, "oellm-eval", rows["pub_score"], HUES["blue"][0]),
        ):
            bars = ax.barh(y + offset, scores, height=0.36, label=label,
                           color=fill, edgecolor=MUTED, linewidth=0.6)
            ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.legend(loc="center left", bbox_to_anchor=(0, -0.95),
                  bbox_transform=ax.get_yaxis_transform(), borderaxespad=0,
                  ncol=2, handlelength=1.1, columnspacing=1.05,
                  prop={"family": "cmtt10", "size": heading_pt})
        ax.set_xlim(0, 1.19 * max(0.1, rows["ef_score"].max(), rows["pub_score"].max()))
        ax.set_ylim(len(rows) - 0.5, -1.4)
        ax.set_yticks(y, labels=[HARNESS_TASKS[family] for family in rows["family"]], color=INK)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)

        ax_diff.set_axis_off()
        # Let the column use the existing gutter without the layout widening it.
        text_style = dict(ha="right", va="center", fontfamily=FONT_BOLD, fontsize=heading_pt,
                          in_layout=False)
        position = ax_diff.get_yaxis_transform()
        diff_x = 0.60
        ax_diff.text(diff_x, -0.95, "Difference", transform=position, **text_style)
        # Bold only the differences the caption singles out: more than 2.5 points.
        for i, diff in enumerate(rows["ef_score"] - rows["pub_score"]):
            value = f"{diff:+.3f}" if round(diff, 3) else "0.000"
            # Maths mode gives the plain rows a true minus sign; it cannot set bold digits.
            ax_diff.text(diff_x, i, value if abs(diff) > 0.025 else f"${value}$",
                         transform=position, **{**text_style, "fontsize": LABEL_PT})
        return save(fig, figdir, "harness_agreement_d41.pdf")


def fig_bpb_variants(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """Plot the three BPB means on the same task intersection as the appendix."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.patches import Patch
    from report_comparison_section import _prepare

    if not cmp_path.is_file():
        return None

    data = _prepare(pd.read_parquet(cmp_path), keep_task, fs_headline)
    variants = [
        ("mor_bpb", "Mean-of-ratios BPB", "///"),
        ("corpus_bpb", "Corpus BPB", "..."),
        ("prior_bpb", "Prior BPB", ""),
    ]
    if any(data[key].empty for key, _, _ in variants):
        return None
    means = {key: data[key].groupby("model_label")["score"].mean() for key, _, _ in variants}
    models = means["prior_bpb"].sort_values(kind="stable").index.tolist()

    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.5), layout="constrained")
        for i, model in enumerate(models):
            edge = BLUE_DEEP if model == PRELUDE else MUTED
            solid = color(model)
            patterned = solid if is_open_weight(model) else HUES[MODELS[model][2]][1]
            for offset, (key, _, hatch) in zip((-0.31, 0, 0.31), variants):
                bar = ax.barh(i + offset, means[key][model], height=0.25, hatch=hatch,
                              color=patterned if hatch else solid, edgecolor=edge, linewidth=0.6)
                ax.bar_label(bar, fmt="%.3f", padding=4)
        handles = [Patch(facecolor=HUES["grey"][1], edgecolor=MUTED, hatch=hatch,
                         linewidth=0.6, label=label) for _, label, hatch in variants]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0, -0.85),
                  bbox_transform=ax.get_yaxis_transform(), borderaxespad=0,
                  ncol=3, columnspacing=1.2, handlelength=1.5)
        ax.set_xlim(0, 1.16 * max(scores.max() for scores in means.values()))
        ax.set_ylim(len(models) - 0.5, -1.15)
        ax.set_yticks(range(len(models)), labels=[name(model) for model in models], color=INK)
        for tick, model in zip(ax.get_yticklabels(), models):
            if model == PRELUDE:
                tick.set_fontfamily(FONT_BOLD)
        ax.set_xlabel(r"Bits per byte (BPB $\downarrow$)", labelpad=2)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        return save(fig, figdir, "bpb_variants_d41.pdf")


def fig_multilingual_prior_bpb(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """Plot prior BPB for evaluated pre-training languages other than English and German."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from report_multilingual_section import LANG_NAMES, _common_prior_bpb, _load_non_ende

    if not cmp_path.is_file():
        return None

    sub, _, models = _load_non_ende(cmp_path, keep_task, fs_headline)
    scores = _common_prior_bpb(sub, models)
    scores = scores[~scores["language"].isin(("ar", "ru"))]
    means = scores.pivot_table(index="language", columns="model_label", values="score")
    if PRELUDE not in means:
        return None
    means = means.sort_values(PRELUDE, kind="stable")
    # Key order: lowest to highest mean over the languages shown.
    models = means[[m for m in MODELS if m in means]].mean().sort_values(kind="stable").index

    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.45), layout="constrained")
        _dots(ax, means.rename(index=lambda lang: LANG_NAMES.get(lang, lang.upper())), models)
        ax.set_xlabel(r"Mean prior BPB $\downarrow$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
        # The rows are sorted by Prelude's score, which leaves the upper right empty.
        key = ax.legend(loc="upper right", handletextpad=0.45, borderaxespad=0.2,
                        frameon=True, facecolor="white", edgecolor="none", framealpha=1)
        key.get_texts()[list(models).index(PRELUDE)].set_fontfamily(FONT_BOLD)
        return save(fig, figdir, "multilingual_prior_bpb_d41.pdf")


# --- figures that show only Prelude-9B-base -----------------------------------
BPB_TASKS = {
    "csqa_ellamind_mc_hard_de": "CommonsenseQA DE (hard)", "piqa_ellamind_mc_hard_de": "PIQA DE (hard)",
    "arc_olmes": "ARC", "arc_ellamind_mc_de": "ARC DE", "HumanEvalDE_BPB_OLMES_V2": "HumanEval DE",
    "HumanEvalBPB_V2": "HumanEval", "piqa_olmes": "PIQA", "GSM8KBPB": "GSM8K", "MATHMinervaBPB": "MATH",
    "SocialIQAMC_OLMES": "SocialIQA", "GSM8K_Ellamind_DE_BPB_Platinum": "GSM8K DE (Platinum)",
    "mmlu_social_sciences": "MMLU (Social sciences)", "MATHMinervaDE_BPB_OLMES": "MATH DE",
    "MBPP_BPB_EvalPlus": "MBPP (EvalPlus)", "mmlu_humanities": "MMLU (Humanities)",
    "MBPPDE_BPB_EvalPlus": "MBPP DE (EvalPlus)", "CommonsenseQAMC_OLMES": "CommonsenseQA",
    "mmlu_other": "MMLU (Other)", "globalmmlu_german": "GlobalMMLU DE", "mmlu_stem": "MMLU (STEM)",
    "MMLUProX_LiLab_DE_BPB": "MMLU-ProX DE (BPB)", "simpleqa_ellamind_mc_hard_de": "SimpleQA DE (hard)",
    "mmlu_pro_olmes": "MMLU-Pro", "MMLUProX_LiLab_DE_MC": "MMLU-ProX DE", "GPQA_OLMES": "GPQA",
    "gpqa_ellamind_mc_de": "GPQA DE",
}
# Row one: the option costs accuracy. Row two: it does not. GoldenSwag has no curve without the option.
IDK_PAIRS = {"PIQA_IDK": "piqa_olmes", "ARC_IDK": "arc_olmes",
             "MMLU_IDK": "mmlu_olmes", "MMLU_PRO_IDK": "mmlu_pro_olmes"}
# Categories that are not models: hue, marker and dash pattern, in the guide's order.
SERIES = [("blue", "o", "-"), ("amber", "s", "--"), ("red", "^", "-."), ("pink", "D", ":"),
          ("violet", "v", (0, (5, 1)))]


def _training_curves(ef, metric: str, tasks):
    """Scores over training, one column per task, without the re-exported release checkpoint."""
    rows = ef[(ef["metric"] == metric) & ef["task"].isin(tasks) & (ef["phase"] != "release")]
    return rows.pivot_table(index="tok_T", columns="task", values="score")


def fig_bpb_ranks(values, figdir: Path) -> str | None:
    """Task ranks at the final checkpoint under the three BPB variants, where they differ.

    ``values`` has one row per task and one column per variant, in the order
    mean-of-ratios, corpus, prior. Rank 1 is the lowest BPB.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ranks = values.rank(method="first").astype(int)
    moved = ranks.nunique(axis=1) > 1
    if not moved.any():
        return None
    # Ranks are a permutation, so the tasks inside the span that changes are the same in every column.
    first, last = ranks[moved].min().min(), ranks[moved].max().max()
    shown = ranks[ranks.iloc[:, 0].between(first, last)]
    x = range(shown.shape[1])

    # A step between two variants is grey if the rank holds, light blue if it rises, deep blue if it falls.
    steps = {"Rank rises": HUES["blue"][0], "Rank holds": HUES["grey"][1], "Rank falls": BLUE_DEEP}
    rises, holds, falls = steps.values()

    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 0.19 * len(shown) + 0.75), layout="constrained")
        for task, row in shown.iterrows():
            for i in x[:-1]:
                change = row.iloc[i + 1] - row.iloc[i]
                ax.plot([i, i + 1], row.iloc[i:i + 2], linewidth=2.0, solid_capstyle="round",
                        color=holds if change == 0 else falls if change > 0 else rises,
                        zorder=2 if change == 0 else 3)
            ax.plot(x, row, ls="none", marker="o", markersize=4.5, color=HUES["grey"][0], zorder=4)
            label = BPB_TASKS[task]
            ax.text(-0.08, row.iloc[0], f"{label}  {row.iloc[0]}", ha="right", va="center", fontsize=TICK_PT)
            ax.text(x[-1] + 0.08, row.iloc[-1], f"{row.iloc[-1]}  {label}", ha="left", va="center",
                    fontsize=TICK_PT)
        ax.set_xticks(x, labels=[axis_label(metric) for metric in shown.columns], color=INK)
        ax.set_xlim(-1.3, x[-1] + 1.3)
        ax.set_ylim(last + 0.6, first - 0.6)   # the lowest BPB at the top
        ax.set_yticks([])
        ax.spines["bottom"].set_visible(False)
        fig.legend(handles=[Line2D([], [], color=c, linewidth=2.0, label=l) for l, c in steps.items()],
                   loc="outside lower center", ncol=3, handlelength=1.8, columnspacing=1.6)
        return save(fig, figdir, "bpb_rank_slope_d41.pdf")


def fig_dcs_training(ef, figdir: Path) -> str | None:
    """DCS on each abstention task across training. ``ef`` is the frame from ``make_report.load_ef``."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    curves = _training_curves(ef, "Distributional Correctness Score", IDK_TASKS)
    if curves.empty:
        return None

    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.6), layout="constrained")
        for task, (hue, marker, dash) in zip([t for t in IDK_TASKS if t in curves], SERIES):
            ax.plot(curves.index, curves[task], color=HUES[hue][0], marker=marker, ls=dash,
                    label=IDK_TASKS[task])
        ax.axhline(0, color=MUTED, linewidth=0.6, zorder=1)
        ax.set_xlabel(TOKENS_LABEL)
        ax.set_ylabel("DCS (higher is better)")
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.grid(axis="y")
        fig.legend(loc="outside lower center", ncol=len(SERIES), handlelength=2.6, columnspacing=1.4)
        return save(fig, figdir, "dcs_curves_d41.pdf")


def fig_abstention_pairs(ef, figdir: Path) -> str | None:
    """Accuracy with the IDK option against accuracy without it, one point per checkpoint."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    scores = _training_curves(ef, "Accuracy Normalized Loglikelihood", [*IDK_PAIRS, *IDK_PAIRS.values()])
    pairs = {idk: base for idk, base in IDK_PAIRS.items() if idk in scores and base in scores}
    if not pairs:
        return None
    tokens = LinearSegmentedColormap.from_list("tokens", SEQUENTIAL)

    with plt.rc_context(rc()):
        # Square panels: drawn 5 in wide and included at 0.75 of the text width.
        fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.5), layout="constrained")
        for ax, letter, (idk, base) in zip(axes.flat, "abcd", pairs.items()):
            both = scores[[base, idk]].dropna()
            low, high = both.min().min() - 0.02, both.max().max() + 0.02
            ax.plot([low, high], [low, high], color=HUES["grey"][0], ls="--", linewidth=1.0, zorder=1)
            points = ax.scatter(both[base], both[idk], c=both.index, cmap=tokens, s=28,
                                edgecolors=INK, linewidths=0.4, zorder=2)
            ax.set(xlim=(low, high), ylim=(low, high), aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y")
            ax.text(0.05, 0.95, IDK_TASKS[idk], transform=ax.transAxes, ha="left", va="top")
            panel_letter(ax, letter)
        fig.supxlabel("Accuracy without the IDK option", fontsize=LABEL_PT)
        fig.supylabel("Accuracy with the IDK option", fontsize=LABEL_PT)
        bar = fig.colorbar(points, ax=axes, label=TOKENS_LABEL, aspect=24, shrink=0.6, pad=0.03)
        bar.outline.set_visible(False)
        return save(fig, figdir, "idk_scatter_d41.pdf")


def fig_harness_audit(audit: dict | None, rows, figdir: Path) -> str | None:
    """eval-framework minus oellm-eval, in points: by benchmark (a) and by MMLU subject (b).

    ``rows`` is ``make_report.compare_rows``; ``audit`` is ``sample_audit_summary.json``.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if not audit or rows is None or rows.empty:
        return None
    lm_eval = {r["family"]: r for r in audit["ef_vs_lm"]["lm_summary"]}
    arc = audit["ef_vs_lm"]["arc_numeric_audit"]
    arc = {"arc_easy": arc["ARC-Easy"], "arc_challenge": arc["ARC-Challenge"]}
    subjects = sorted(audit["ef_vs_lm"]["mmlu_subjects"], key=lambda s: s["delta_ef_minus_lm"])
    categories = {"mmlu_humanities": ("Humanities", "blue"), "mmlu_social_sciences": ("Social sciences", "amber"),
                  "mmlu_stem": ("STEM", "red"), "mmlu_other": ("Other", "grey")}
    blue, grey = HUES["blue"][0], HUES["grey"][0]

    with plt.rc_context(rc()):
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 4.1), layout="constrained")
        # (a) the matched benchmarks, with the two effects the audit could isolate
        y = np.arange(len(rows))
        axa.barh(y, 100 * (rows["ef_score"] - rows["pub_score"]), height=0.7,
                 color=blue, edgecolor="white", linewidth=0.6)
        axa.plot([100 * (lm_eval.get(f, {}).get("bos_delta") or 0) for f in rows["family"]], y,
                 ls="none", marker="D", markersize=5, markerfacecolor="white",
                 markeredgecolor=grey, markeredgewidth=1.0)
        for i, family in enumerate(rows["family"]):
            if family in arc:
                a = arc[family]
                span = [100 * (a["ef_acc_total"] - a[k])
                        for k in ("pred_lm_if_numeric_chance", "pred_lm_if_numeric_zero")]
                axa.plot(span, [i + 0.47] * 2, color=BLUE_DEEP, linewidth=2.5, solid_capstyle="butt")
        axa.set_yticks(y, labels=[HARNESS_TASKS[f] for f in rows["family"]], color=INK)
        axa.set_ylim(len(rows) - 0.3, -0.7)
        axa.legend(handles=[
            Patch(facecolor=blue, edgecolor="white", linewidth=0.6, label="eval-framework minus oellm-eval"),
            Line2D([], [], ls="none", marker="D", markersize=5, markerfacecolor="white",
                   markeredgecolor=grey, markeredgewidth=1.0, label="oellm-eval with BOS minus without"),
            Line2D([], [], color=BLUE_DEEP, linewidth=2.5, label="Predicted from numeric ARC labels"),
        ], loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0, handlelength=1.5)

        # (b) every MMLU subject both harnesses score, sorted by the difference
        delta = [100 * s["delta_ef_minus_lm"] for s in subjects]
        axb.barh(range(len(subjects)), delta, height=0.9, linewidth=0,
                 color=[HUES[categories[s["category"]][1]][0] for s in subjects])
        # Notes sit on the empty side of the zero line: the two extremes by name, and the median.
        notes = [(i, subjects[i]["subject"].replace("_", " ").capitalize(), delta[i])
                 for i in (0, len(subjects) - 1)]
        notes.append(((len(subjects) - 1) / 2, f"Median ${np.median(delta):+.2f}$", np.median(delta)))
        for row, text, value in notes:
            axb.text(0.3 if value < 0 else -0.3, row, text, ha="left" if value < 0 else "right",
                     va="center_baseline")
        limit = 1.25 * max(abs(d) for d in delta)   # room for the two names
        axb.set_xlim(-limit, limit)
        axb.set_ylim(-2.4, len(subjects) + 1.4)   # the same margin as panel (a), in rows
        axb.set_yticks([])
        axb.set_ylabel(f"MMLU subjects ({len(subjects)}, sorted)")
        axb.legend(handles=[Patch(facecolor=HUES[hue][0], label=label) for label, hue in categories.values()],
                   loc="upper left", bbox_to_anchor=(0, -0.2), borderaxespad=0, ncol=2,
                   handlelength=1.5, columnspacing=1.2)

        for ax, letter in ((axa, "a"), (axb, "b")):
            ax.axvline(0, color=MUTED, linewidth=0.6, zorder=1)
            ax.set_xlabel("Accuracy difference (points)")
            ax.grid(False)
            panel_letter(ax, letter)
        return save(fig, figdir, "ef_vs_lm_audit_d41.pdf")


def fig_bayesian_flips(audit: dict | None, figdir: Path) -> str | None:
    """Samples where accuracy and Bayesian accuracy disagree: the sign law (a) and the outcomes (b)."""
    import matplotlib.pyplot as plt
    import numpy as np

    audits = (audit or {}).get("bayesian_audits", {})
    tasks = [t for t in IDK_TASKS if audits.get(t, {}).get("flips_bayes_vs_norm")]
    if not tasks:
        return None

    with plt.rc_context(rc()):
        fig, (axa, axb) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 5.0), layout="constrained",
                                       height_ratios=[2.6, 1.0])
        # (a) inspected flips: length difference against surprisal above the task's fitted rate
        for task, (hue, marker, _) in zip(tasks, SERIES):
            a = audits[task]
            flips = a["sampled_flips"]
            axa.plot([f["delta_bytes"] for f in flips],
                     [f["norm_surprisal_per_byte"] - abs(a["lambda_nats_per_byte"]) for f in flips],
                     ls="none", marker=marker, markersize=5.5, color=HUES[hue][0], alpha=0.75,
                     markeredgecolor=INK, markeredgewidth=0.3, label=f"{IDK_TASKS[task]} ({len(flips)})")
        axa.axhline(0, color=MUTED, linewidth=0.6, zorder=1)
        axa.axvline(0, color=MUTED, linewidth=0.6, zorder=1)
        # ARC answers differ by a few bytes and PIQA answers by hundreds: linear to 10 bytes, log beyond.
        axa.set_xscale("symlog", linthresh=10)
        axa.set_xticks([-100, -10, -5, 0, 5, 10, 100],
                       labels=["$-100$", "$-10$", "$-5$", "0", "5", "10", "100"])
        # Tick marks, which no other figure has: evenly spaced up to 10 bytes, bunching beyond.
        steps = [*range(1, 10), *range(20, 100, 10), *range(200, 1000, 100)]
        axa.set_xticks([sign * step for sign in (-1, 1) for step in steps], minor=True)
        axa.tick_params(axis="x", which="major", length=5, color=MUTED)
        axa.tick_params(axis="x", which="minor", length=2.5, color=MUTED)
        axa.set_xlim(-1000, 300)
        axa.set_ylim(-0.5, 1.0)
        axa.grid(axis="y")
        axa.set_xlabel(r"Length difference $b_{\mathrm{Bayes}} - b_{\mathrm{norm}}$ (bytes, log scale beyond 10)")
        axa.set_ylabel("Excess surprisal (nats/byte)")
        # One note in each quadrant that holds points; the key sits in an empty one.
        axa.text(0.015, 0.97, "Harder than average:\nBayesian picks shorter", transform=axa.transAxes,
                 ha="left", va="top", color=MUTED)
        axa.text(0.985, 0.03, "Easier than average:\nBayesian picks longer", transform=axa.transAxes,
                 ha="right", va="bottom", color=MUTED)
        axa.legend(loc="lower left", borderaxespad=0.3, handletextpad=0.2)

        # (b) every flip in the task, by which accuracy was right and what the Bayesian one picked
        counts = {}
        for task in tasks:
            a = audits[task]
            # IDK is never the gold answer on these tasks, so a Bayesian IDK pick is always a loss.
            to_idk = min(a["n_norm_wins"], a["n_bayes_idk"])
            rest = a["n_norm_wins"] - to_idk
            # The summary does not split the remaining losses by length; share them out in proportion.
            shorter, longer = max(0, a["n_bayes_shorter"] - a["n_bayes_idk"]), a["n_bayes_longer"]
            to_shorter = round(rest * shorter / (shorter + longer)) if shorter + longer else rest
            counts[task] = (to_idk, to_shorter, rest - to_shorter, a["n_bayes_wins"])
        outcomes = [("Accuracy right, Bayesian picks IDK", HUES["red"][0]),
                    ("Accuracy right, Bayesian picks shorter", HUES["red"][1]),
                    ("Accuracy right, Bayesian picks longer", HUES["amber"][1]),
                    ("Bayesian right, accuracy wrong", HUES["blue"][0])]
        y = np.arange(len(tasks))
        left = np.zeros(len(tasks))
        for i, (label, fill) in enumerate(outcomes):
            width = np.array([counts[t][i] for t in tasks])
            axb.barh(y, width, left=left, height=0.62, color=fill, edgecolor="white", linewidth=0.6, label=label)
            left += width
        axb.set_yticks(y, labels=[IDK_TASKS[t] for t in tasks], color=INK)
        axb.set_ylim(len(tasks) - 0.4, -0.6)
        axb.set_xlabel("Samples that disagree")
        axb.grid(False)
        fig.legend(*axb.get_legend_handles_labels(), loc="outside lower center", ncol=2, handlelength=1.5,
                   columnspacing=1.6)

        panel_letter(axa, "a")
        panel_letter(axb, "b")
        return save(fig, figdir, "bayesian_flip_mechanics_d41.pdf")


# --- checks ------------------------------------------------------------------
# Smallest allowed distance between two colours that share a figure, in
# CAM02-UCS, for full colour vision and for each simulated deficiency.
MIN_DISTANCE = {"normal": 15.0, "deuteranomaly": 12.0, "protanomaly": 12.0, "tritanomaly": 10.0}


IDK_TASKS = {"PIQA_IDK": "PIQA", "MMLU_IDK": "MMLU", "ARC_IDK": "ARC",
             "GoldenSwag_IDK": "GoldenSwag", "MMLU_PRO_IDK": "MMLU-Pro"}


def fig_dcs_models(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """DCS of each model on the abstention tasks: panel (b) of the appendix figure, alone."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from report_comparison_section import _prepare

    if not cmp_path.is_file():
        return None
    cal = _prepare(pd.read_parquet(cmp_path), keep_task, fs_headline)["cal"]
    if cal.empty:
        return None
    tasks = IDK_TASKS
    scores = cal.pivot_table(index="task", columns="model_label", values="score").loc[list(tasks)]
    models = _in_order(scores.columns)

    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.0), layout="constrained")
        _bars(ax, scores.rename(index=tasks), models)
        ax.axhline(0, color=MUTED, linewidth=0.6)
        ax.set_xlabel("Task with an abstention (IDK) option")
        ax.set_ylabel("DCS (higher is better)")
        ax.spines["bottom"].set_visible(False)
        _model_key(fig, models)
        return save(fig, figdir, "dcs_models_d41.pdf")


def fig_capabilities(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """Mean accuracy of each model by capability (a) and by language (b)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from report_comparison_section import _prepare

    if not cmp_path.is_file():
        return None
    acc = _prepare(pd.read_parquet(cmp_path), keep_task, fs_headline)["acc"]
    if acc.empty:
        return None

    def means(column, keys, names):
        table = acc.pivot_table(index=column, columns="model_label", values="score").loc[keys]
        count = acc.groupby(column)["task"].nunique()
        return table.rename(index={k: f"{n}\n({count[k]})" for k, n in zip(keys, names)})

    # The English and Multilingual means are in the overview comparison already.
    caps = means("task_type", ["knowledge", "commonsense", "reasoning", "code", "math"],
                 ["Knowledge", "Commonsense", "Reasoning", "Code", "Math"])
    codes = [c for c in ("en", "de", "fr", "it", "es", "uk", "ru", "pl") if c in set(acc["language"])]
    langs = means("language", codes, [c.upper() for c in codes])
    models = _in_order(caps.columns)

    with plt.rc_context(rc()):
        fig, (axa, axb) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 5.3), layout="constrained", sharey=True)
        _bars(axa, caps, models)
        _bars(axb, langs, models)
        for ax, letter in ((axa, "a"), (axb, "b")):
            ax.set_ylabel("Mean accuracy")
            panel_letter(ax, letter)
        _model_key(fig, models)
        return save(fig, figdir, "model_comparison_capabilities_d41.pdf")


def fig_multilingual_accuracy(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """Accuracy by language on GlobalMMLU (a), MMLU-ProX (b) and GSM8K Platinum (c)."""
    import matplotlib.pyplot as plt
    from report_multilingual_section import _load_non_ende

    if not cmp_path.is_file():
        return None
    _, hl, _ = _load_non_ende(cmp_path, keep_task, fs_headline)
    task = hl["task"].str
    families = [
        (task.startswith("GlobalMMLU_Cohere_") & task.endswith("_MC"), "Accuracy"),
        (task.startswith("MMLUProX_LiLab_") & task.endswith("_MC_OLMES"), "Accuracy"),
        (task.startswith("GSM8K_Ellamind_") & task.endswith("_Platinum") & ~task.contains("_BPB_"), "Exact match"),
    ]
    tables = []
    for mask, _ in families:
        table = hl[mask].pivot(index="language", columns="model_label", values="score")
        table = table.sort_values(PRELUDE, ascending=False, kind="stable")
        tables.append(table.rename(index=str.upper))
    if any(table.empty for table in tables):
        return None
    models = _in_order(tables[0].columns)

    with plt.rc_context(rc()):
        fig, axes = plt.subplot_mosaic([["a", "a"], ["b", "c"]], figsize=(TEXT_WIDTH_IN, 5.2),
                                       layout="constrained")
        for (letter, ax), table, (_, label) in zip(axes.items(), tables, families):
            _bars(ax, table, models)
            ax.set_ylabel(label)
            panel_letter(ax, letter)
        _model_key(fig, models)
        return save(fig, figdir, "non_ende_benchmarks_d41.pdf")


FRENCH_TASKS = {
    "PIQA_ELLAMIND_MC_EASY_FR": "PIQA (easy)", "PIQA_ELLAMIND_MC_HARD_FR": "PIQA (hard)",
    "ARC_ELLAMIND_MC_FR": "ARC", "PIQA_ELLAMIND_CLOZE_EASY_FR": "PIQA cloze (easy)",
    "PIQA_ELLAMIND_CLOZE_HARD_FR": "PIQA cloze (hard)", "ARC_ELLAMIND_CLOZE_FR": "ARC cloze",
    "MBPPFR_EvalPlus": "MBPP (EvalPlus)", "MBPPFR_OLMES": "MBPP",
    "MBPPFREvalPlusInstruct": "MBPP (Instruct)", "HumanEvalFR_OLMES_V2": "HumanEval",
    "MATHMinervaFR_OLMES_NONL": "MATH (no newline)", "MATHMinervaFR_OLMES": "MATH",
}


def fig_french_profile(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """French tasks beyond GlobalMMLU, MMLU-ProX and GSM8K: panel (b) of the appendix figure, alone."""
    import matplotlib.pyplot as plt
    from report_multilingual_section import _load_non_ende

    if not cmp_path.is_file():
        return None
    _, hl, _ = _load_non_ende(cmp_path, keep_task, fs_headline)
    french = hl[(hl["language"] == "fr") & hl["task"].isin(FRENCH_TASKS)]
    scores = french.pivot(index="task", columns="model_label", values="score")
    scores = scores.loc[[t for t in FRENCH_TASKS if t in scores.index]].rename(index=FRENCH_TASKS)
    if scores.empty:
        return None
    models = _in_order(scores.columns)

    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 3.3), layout="constrained")
        _dots(ax, scores, models)
        ax.set_xlabel("Score (higher is better)")
        ax.set_xlim(-0.03, 1.03)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), borderaxespad=0, handletextpad=0.45)
        ax.get_legend().get_texts()[list(models).index(PRELUDE)].set_fontfamily(FONT_BOLD)
        return save(fig, figdir, "french_profile_d41.pdf")


CODE_PYTHON = {   # task -> name, grouped by prompt language
    "en": {"HumanEval_OLMES_V2": "HumanEval", "HumanEvalPlus": "HumanEval+", "MBPP_OLMES": "MBPP",
           "MBPP_EvalPlus": "MBPP (EvalPlus)", "LBPP_Cohere_EN": "LBPP"},
    "de": {"HumanEvalDE_OLMES_V2": "HumanEval DE", "HumanEvalDEInstruct": "HumanEval DE (Instruct)",
           "MBPPDE_OLMES": "MBPP DE", "MBPPDE_EvalPlus": "MBPP DE (EvalPlus)",
           "MBPPDEEvalPlusInstruct": "MBPP DE (Instruct)"},
    "fr": {"HumanEvalFR_OLMES_V2": "HumanEval FR", "MBPPFR_OLMES": "MBPP FR",
           "MBPPFR_EvalPlus": "MBPP FR (EvalPlus)", "MBPPFREvalPlusInstruct": "MBPP FR (Instruct)"},
}
CODE_BPB = {
    "LBPP_Cohere_EN_BPB_Java": "LBPP Java", "LBPP_Cohere_EN_BPB_Cpp": "LBPP C++",
    "LBPP_Cohere_EN_BPB_Rust": "LBPP Rust", "HumanEvalPlusBPB": "HumanEval+",
    "LBPP_Cohere_EN_BPB": "LBPP Python", "LBPP_Cohere_EN_BPB_JS": "LBPP JavaScript",
    "LBPP_Cohere_EN_BPB_Go": "LBPP Go", "HumanEvalFR_BPB_OLMES_V2": "HumanEval FR",
    "MBPPFR_BPB_EvalPlus": "MBPP FR (EvalPlus)", "MBPPBPB": "MBPP", "MBPPFR_BPB_OLMES": "MBPP FR",
    "MBPPDE_BPB_OLMES": "MBPP DE",
}
MULTIPLE_LANGS = {"Js": "JS", "Cpp": "C++", "Java": "Java", "Php": "PHP", "Rs": "Rust", "Sh": "Bash"}


def _code_scores(cmp_path: Path, keep_task, fs_headline):
    """pass@1 and prior BPB of each model on the code tasks, one row per task."""
    from report_code_section import _load_code

    sub, hl, models = _load_code(cmp_path, keep_task, fs_headline)
    acc = hl[hl["higher_is_better"] & ~hl["metric"].str.contains("BPB|BitsPerByte", case=False, na=False)]
    prior = sub[sub["metric"] == "Prior BPB"]
    shared = prior.groupby("task")["model_label"].nunique()
    prior = prior[prior["task"].isin(shared[shared == len(models)].index)]
    return (acc.pivot(index="task", columns="model_label", values="score"),
            prior.pivot(index="task", columns="model_label", values="score"))


def fig_code_execution(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """Mean pass@1 by code suite (a) and by MultiPL-E target language (b)."""
    import matplotlib.pyplot as plt
    import pandas as pd

    if not cmp_path.is_file():
        return None
    passed, _ = _code_scores(cmp_path, keep_task, fs_headline)
    if passed.empty:
        return None
    multiple = [t for t in passed.index if t.startswith("MultiPLE")]
    suites = {f"Python {lang.upper()} ({len(tasks)})": [t for t in tasks if t in passed.index]
              for lang, tasks in CODE_PYTHON.items()}
    suites[f"MultiPL-E ({len(multiple)})"] = multiple
    suites[f"All ({len(passed)})"] = list(passed.index)
    by_suite = pd.DataFrame({label: passed.loc[tasks].mean() for label, tasks in suites.items()}).T
    by_lang = pd.DataFrame({
        label: passed.loc[[t for t in multiple if t.endswith(suffix)]].mean()
        for suffix, label in MULTIPLE_LANGS.items()}).T
    models = _in_order(by_suite.columns)

    with plt.rc_context(rc()):
        fig, (axa, axb) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 4.7), layout="constrained", sharey=True)
        _bars(axa, by_suite, models)
        axa.axvspan(len(by_suite) - 1.5, len(by_suite) - 0.5, color=BAND, zorder=0)   # the summary group
        _bars(axb, by_lang, models)
        for ax, letter in ((axa, "a"), (axb, "b")):
            ax.set_ylabel("Mean pass@1")
            panel_letter(ax, letter)
        _model_key(fig, models)
        return save(fig, figdir, "code_execution_breakdown_d41.pdf")


def fig_code_bpb_exec(cmp_path: Path, keep_task, fs_headline, figdir: Path) -> str | None:
    """Prior BPB on reference code (a) beside pass@1 on the Python tasks (b)."""
    import matplotlib.pyplot as plt

    if not cmp_path.is_file():
        return None
    passed, prior = _code_scores(cmp_path, keep_task, fs_headline)
    python = {t: n for tasks in CODE_PYTHON.values() for t, n in tasks.items()}
    python["BigCodeBench_OLMES"] = "BigCodeBench"
    prior = prior.loc[[t for t in CODE_BPB if t in prior.index]].rename(index=CODE_BPB)
    passed = passed.loc[[t for t in python if t in passed.index]].rename(index=python)
    if prior.empty or passed.empty:
        return None
    prior = prior.sort_values(PRELUDE, kind="stable")
    passed = passed.sort_values(PRELUDE, ascending=False, kind="stable")
    models = _in_order(prior.columns)

    with plt.rc_context(rc()):
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 4.6), layout="constrained")
        _dots(axa, prior, models)
        axa.set_xlabel(r"Prior BPB $\downarrow$")
        _dots(axb, passed, models)
        axb.set_xlabel("pass@1")
        panel_letter(axa, "a")
        panel_letter(axb, "b")
        _model_key(fig, models, handles=axa.get_legend_handles_labels()[0])
        return save(fig, figdir, "code_bpb_vs_exec_d41.pdf")


def _min_distances(colors: dict) -> dict:
    """Smallest pairwise CAM02-UCS distance per vision type, with the pair."""
    import numpy as np
    from colorspacious import cspace_convert

    rgb = {k: np.array([int(v[i:i + 2], 16) for i in (1, 3, 5)]) / 255 for k, v in colors.items()}
    out = {}
    for vision in MIN_DISTANCE:
        seen = {}
        for k, v in rgb.items():
            if vision != "normal":
                cvd = {"name": "sRGB1+CVD", "cvd_type": vision, "severity": 100}
                v = np.clip(cspace_convert(v, cvd, "sRGB1"), 0, 1)
            seen[k] = cspace_convert(v, "sRGB1", "CAM02-UCS")
        out[vision] = min(
            (float(np.linalg.norm(seen[a] - seen[b])), a, b)
            for a, b in itertools.combinations(seen, 2)
        )
    return out


def check() -> int:
    """Colour sets stay apart under colour-vision deficiency, and the guide
    lists every colour defined here."""
    sets = {
        "models": {name(m): color(m) for m in MODELS},
        "primaries": {hue: shades[0] for hue, shades in HUES.items()},
        "harnesses": {"eval-framework": ALEPH_ACCENT, "oellm-eval": HUES["blue"][0]},
    }
    failed = False
    for label, colors in sets.items():
        for vision, (d, a, b) in _min_distances(colors).items():
            ok = d >= MIN_DISTANCE[vision]
            failed |= not ok
            print(f"{'ok  ' if ok else 'FAIL'} {label:9s} {vision:13s} "
                  f"min {d:4.1f} (need {MIN_DISTANCE[vision]:.0f})  {a} / {b}")
    guide = (Path(__file__).resolve().parent / "PLOT_STYLE.md").read_text().lower()
    used = [c for shades in HUES.values() for c in shades]
    used += [BLUE_DEEP, LLAMA_BLUE, ALEPH_ACCENT, INK, MUTED, GRID, BAND, *SEQUENTIAL, *DIVERGING]
    missing = sorted({c for c in used if c not in guide})
    print(f"{'FAIL' if missing else 'ok  '} PLOT_STYLE.md lists every colour"
          + (f"; missing {missing}" if missing else ""))
    return 1 if failed or missing else 0


def main() -> int:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, help="directory holding the eval-framework input files")
    p.add_argument("--out-dir", type=Path, default=here,
                   help="directory whose figures/ receives the *_d41.pdf files")
    p.add_argument("--check", action="store_true", help="run the style checks and exit")
    args = p.parse_args()
    if args.check:
        return check()
    if args.data_dir is None:
        p.error("--data-dir is required to build figures")

    import matplotlib

    matplotlib.use("Agg")
    import make_report as mr

    curve = args.data_dir / "eval_framework_scores.parquet"
    if not curve.exists():
        print(f"missing {curve}", file=sys.stderr)
        return 1
    ef_raw = mr.load_ef(curve)
    ef = mr.expand_mmlu_categories(ef_raw)
    cmp_path = args.data_dir / "comparison_full_suite_scores.parquet"
    data = mr._hero_data(ef, cmp_path)
    figdir = args.out_dir / "figures"
    out = fig_hero(data, figdir)
    print(f"Wrote {out}" if out else "no trajectory data; nothing written")
    written = [fig_bpb_ranks(mr._bpb_final_values(ef), figdir), fig_dcs_training(ef_raw, figdir),
               fig_abstention_pairs(ef_raw, figdir)]
    if (args.data_dir / "scores.parquet").is_file():
        import report_audit_sections as ras

        matched = mr.compare_rows(ef, mr.load_published(args.data_dir))
        audit = ras.load_sample_audit(args.data_dir / "sample_audit_summary.json")
        written += [fig_harness_agreement(matched, figdir), fig_harness_audit(audit, matched, figdir),
                    fig_bayesian_flips(audit, figdir)]
    for out in filter(None, written):
        print(f"Wrote {out}")
    out = fig_bpb_variants(cmp_path, mr._keep_report_task, mr._fs_headline, figdir)
    if out:
        print(f"Wrote {out}")
    out = fig_multilingual_prior_bpb(cmp_path, mr._keep_report_task, mr._fs_headline, figdir)
    if out:
        print(f"Wrote {out}")
    for draw in (fig_dcs_models, fig_capabilities, fig_multilingual_accuracy, fig_french_profile,
                 fig_code_execution, fig_code_bpb_exec):
        out = draw(cmp_path, mr._keep_report_task, mr._fs_headline, figdir)
        if out:
            print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
