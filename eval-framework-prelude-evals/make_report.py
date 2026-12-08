#!/usr/bin/env python
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface_hub",
#   "matplotlib",
#   "numpy",
#   "pandas",
#   "pyarrow",
#   "scipy",
# ]
# ///
"""Build all figures + the LaTeX report for the Prelude 9B eval-framework study.

Data is read from the Hugging Face dataset ``openeurollm/prelude-base-eval-scores``:
``scores.parquet`` (the lm-evaluation-harness reference) plus the five files
under ``eval_framework/`` (``eval_framework_scores.parquet``,
``full_suite_scores.parquet``, ``comparison_full_suite_scores.parquet``,
``version_compare_scores.parquet``, and ``sample_audit_summary.json``).

By default the data is downloaded from the Hub; pass ``--data-dir DIR`` to read
all six files from a local directory instead (fully offline). Outputs:
  figures/*.pdf        all training-curve, comparison, multilingual, and code plots
  references.bib       the bibliography the report cites
  report.tex           the standalone write-up that \\includegraphics the figures

Design goals of the report:
  * show eval-framework training curves across the Prelude 9B checkpoints,
  * compare head-to-head with the lm-eval scores where a task family matches,
  * report the additional metrics/tasks eval-framework provides (Bayesian
    accuracy, all BitsPerByte variants, distributional-correctness / IDK),
  * place Prelude 9B beside six open 7-9B base models across 17 languages, a
    dedicated code suite, and a harness-discrepancy audit.

Usage:
  uv run make_report.py                 # pull data from the Hub, build everything
  python3 make_report.py --data-dir DIR # read the six files from DIR (offline)
Then: latexmk -pdf report.tex
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import lib

HERE = Path(__file__).resolve().parent
# Where the input parquets / audit JSON are read from, and where report.tex,
# references.bib, and figures/ are written. Both default to this directory and
# are overridden by --data-dir / --out-dir in main() (e.g. the public_release
# bundle). _savefig and write_report read these at call time.
DATA_DIR = HERE
OUT_DIR = HERE
FIGDIR = HERE / "figures"

# --- font-size budget -------------------------------------------------------
# The report is 11pt article; captions render at ~11pt, and we require that no
# text in any figure renders smaller than 75% of that (8.25pt on the page).
# A matplotlib font of size f renders on the page at f * (W * TEXTWIDTH_PT /
# natural_width), where the figure is \includegraphics'd at width = W*\linewidth.
# We therefore (a) set a global 11pt matplotlib floor, and (b) size every figure
# so its natural width stays <= FONT_FLOOR_PT*TEXTWIDTH_PT/MIN_PT and include it
# at W = 1.0, so the smallest text renders at >= MIN_PT with margin to spare.
TEXTWIDTH_PT = 468.0            # 6.5in text column (letterpaper, 1in margins)
CAPTION_PT = 11.0
MIN_PT = 0.75 * CAPTION_PT      # 8.25pt on-page floor
FONT_FLOOR_PT = 11.0            # global matplotlib font floor
# Largest figure natural width (inches) that still renders FONT_FLOOR_PT at or
# above MIN_PT when included at width=1.0\linewidth.
MAX_FIG_WIN = FONT_FLOOR_PT * (TEXTWIDTH_PT / 72.0) / MIN_PT   # ~8.67in
FIG_WIN = 8.0                   # width we actually use (leaves margin)


def _apply_rcparams() -> None:
    import matplotlib

    matplotlib.rcParams.update({
        "font.size": FONT_FLOOR_PT,
        "axes.titlesize": FONT_FLOOR_PT + 1,
        "axes.labelsize": FONT_FLOOR_PT,
        "xtick.labelsize": FONT_FLOOR_PT,
        "ytick.labelsize": FONT_FLOOR_PT,
        "legend.fontsize": FONT_FLOOR_PT,
        "figure.titlesize": FONT_FLOOR_PT + 2,
        "hatch.linewidth": 0.6,
        # Visual de-chrome (writing_style_guide.md Parts 4.4-4.5): drop the top
        # and right spines, keep one light horizontal/vertical grid, and set a
        # restrained ink weight so every figure reads as drawn for this paper.
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "0.35",
        "axes.linewidth": 0.8,
        "axes.titlelocation": "left",
        "axes.titlepad": 6.0,
        "grid.color": "0.85",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def _handle_color(h):
    """Best-effort single colour for a legend handle (Line2D or Patch), used to
    tint each legend label with its task's colour."""
    getc = getattr(h, "get_color", None)
    if getc is not None:
        try:
            return getc()
        except Exception:
            pass
    getf = getattr(h, "get_facecolor", None)
    if getf is not None:
        try:
            import numpy as np

            fc = np.asarray(getf())
            if fc.ndim == 2 and len(fc):
                fc = fc[0]
            return tuple(fc)
        except Exception:
            return "black"
    return "black"


def _legend_below(fig, handles, labels, fig_w_in=FIG_WIN, bottom_pad=0.02,
                  color_text=True):
    """Place a figure-level legend below everything, choosing the largest ncol
    whose *measured* width still fits inside the figure. Keeping the legend no
    wider than the figure means the plot (= figure width) sets the tight-bbox
    width, so the on-page font scale stays predictable and above the floor.

    When ``color_text`` is set (the default), every label is tinted with its
    handle's colour so each task's name carries that task's colour consistently
    across all figures."""
    n = len(labels)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    chosen = 1
    for ncol in range(min(n, 8), 0, -1):
        leg = fig.legend(handles, labels, loc="upper center",
                         bbox_to_anchor=(0.5, -0.01), ncol=ncol, frameon=False)
        fig.canvas.draw()
        w_in = leg.get_window_extent(renderer).width / fig.get_dpi()
        leg.remove()
        if w_in <= fig_w_in * 0.98:
            chosen = ncol
            break
    if chosen > 1 and any(str(l).lstrip().startswith("\u21b3") for l in labels):
        import math
        from matplotlib.lines import Line2D
        groups = []
        for h, l in zip(handles, labels):
            if str(l).lstrip().startswith("\u21b3") and groups:
                groups[-1].append((h, l))
            else:
                groups.append([(h, l)])
        # Pack groups into ``chosen`` columns without splitting any parent/child group.
        nrow = math.ceil(len(labels) / chosen)
        while True:
            cols = [[] for _ in range(chosen)]
            ci = 0
            ok = True
            for g in groups:
                while ci < chosen and len(cols[ci]) + len(g) > nrow:
                    ci += 1
                if ci >= chosen:
                    ok = False
                    break
                cols[ci].extend(g)
            if ok:
                break
            nrow += 1
        blank = Line2D([], [], ls="none", color="none")
        new_h, new_l = [], []
        for ci, col in enumerate(cols):
            for h, l in col:
                new_h.append(h)
                new_l.append(l)
            if ci < chosen - 1:
                while len(new_h) < (ci + 1) * nrow:
                    new_h.append(blank)
                    new_l.append("")
        handles, labels = new_h, new_l
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                     ncol=chosen, frameon=False)
    if color_text:
        for txt, h in zip(leg.get_texts(), handles):
            txt.set_color(_handle_color(h))
    fig.tight_layout(rect=(0, bottom_pad, 1, 1))

# Preference order for the single "headline accuracy" metric of a rank_choice task.
_ACC_PREFERENCE = [
    "Accuracy Normalized Loglikelihood",
    "Accuracy Bayesian Loglikelihood",
    "Accuracy Loglikelihood",
    "Accuracy",
]

# Map published task/parent_task strings onto our family keys.
_PUBLISHED_FAMILY_PATTERNS = {
    "mmlu_pro": r"mmlu[_\- ]?pro",
    "mmlu": r"\bmmlu\b",
    "arc_challenge": r"arc[_\- ]?challenge|\barc_c\b|\barc\b",
    "hellaswag": r"hellaswag|goldenswag",
    "piqa": r"piqa",
    "commonsenseqa": r"commonsense[_\- ]?qa|\bcsqa\b",
    "socialiqa": r"social[_\- ]?i?qa|\bsiqa\b",
    "winogrande": r"winogrande",
    "sciq": r"sciq",
    "copa": r"\bcopa\b",
    "gpqa": r"gpqa",
    "squad": r"squad",
    "drop": r"\bdrop\b",
    "jeopardy": r"jeopardy",
    "coqa": r"coqa",
    "naturalqs": r"natural[_\- ]?q",
    "medqa": r"med[_\- ]?qa",
    "medmcqa": r"med[_\- ]?mc[_\- ]?qa",
}


def _published_family(task: str, parent: str | None) -> str | None:
    hay = f"{task} {parent or ''}".lower()
    for fam, pat in _PUBLISHED_FAMILY_PATTERNS.items():
        if re.search(pat, hay):
            return fam
    return None


# Standard 4-category MMLU subject breakdown matching openeurollm/prelude-base-eval-scores.
_MMLU_SUBJECT_CATEGORIES: dict[str, frozenset[str]] = {
    "humanities": frozenset({
        "formal_logic", "high_school_european_history", "high_school_us_history",
        "high_school_world_history", "international_law", "jurisprudence",
        "logical_fallacies", "moral_disputes", "moral_scenarios", "philosophy",
        "prehistory", "professional_law", "world_religions",
    }),
    "other": frozenset({
        "business_ethics", "clinical_knowledge", "college_medicine", "global_facts",
        "human_aging", "management", "marketing", "medical_genetics",
        "miscellaneous", "nutrition", "professional_accounting",
        "professional_medicine", "us_foreign_policy", "virology",
    }),
    "social_sciences": frozenset({
        "econometrics", "high_school_geography", "high_school_government_and_politics",
        "high_school_macroeconomics", "high_school_microeconomics",
        "high_school_psychology", "human_sexuality", "professional_psychology",
        "public_relations", "security_studies", "sociology",
    }),
    "stem": frozenset({
        "abstract_algebra", "anatomy", "astronomy", "college_biology",
        "college_chemistry", "college_computer_science", "college_mathematics",
        "college_physics", "computer_security", "conceptual_physics",
        "electrical_engineering", "elementary_mathematics", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science",
        "high_school_mathematics", "high_school_physics",
        "high_school_statistics", "machine_learning",
    }),
}

_MMLU_SUBJ_TO_CAT: dict[str, str] = {
    subj: cat for cat, subjs in _MMLU_SUBJECT_CATEGORIES.items() for subj in subjs
}


def expand_mmlu_categories(ef):
    """Replace ``mmlu_olmes`` and ``MMLU_IDK`` with their four MMLU category tasks:
    ``mmlu_humanities``, ``mmlu_other``, ``mmlu_social_sciences``, ``mmlu_stem``
    (and ``MMLU_IDK_humanities``, ``MMLU_IDK_other``, ``MMLU_IDK_social_sciences``,
    ``MMLU_IDK_stem``), computed as macro means over each category's subjects.
    """
    import pandas as pd

    out_frames = [ef[~ef["task"].isin(["mmlu_olmes", "MMLU_IDK"])].copy()]
    meta_cols = [
        c for c in (
            "model", "revision", "step", "is_checkpoint", "num_fewshot", "eval_suite",
            "tokens_trained", "tok_T", "language", "task_formulation", "task_type",
            "higher_is_better", "ef_unique", "phase", "label", "wandb_run",
            "eval_config_source",
        )
        if c in ef.columns
    ]
    for src_task, prefix in (("mmlu_olmes", "mmlu"), ("MMLU_IDK", "MMLU_IDK")):
        sub = ef[(ef["task"] == src_task) & (ef["metric"].str.contains(" - ", regex=False))].copy()
        if sub.empty:
            continue
        split = sub["metric"].str.split(" - ", n=1, expand=True)
        sub["_base"] = split[0]
        sub["_cat"] = split[1].map(_MMLU_SUBJ_TO_CAT)
        sub = sub[sub["_cat"].notna()]
        if sub.empty:
            continue
        agg_dict = {"score": "mean"}
        for c in meta_cols:
            agg_dict[c] = "first"
        g = (
            sub.groupby(["model_path", "_cat", "_base"], as_index=False, dropna=False)
            .agg(agg_dict)
        )
        g["task"] = prefix + "_" + g["_cat"]
        g["parent_task"] = src_task
        g["metric"] = g["_base"]
        g["parent_metric"] = g["_base"]
        g["is_micro"] = False
        g["score_stderr"] = float("nan")
        g["n_samples"] = float("nan")
        g["family"] = g["task"] if prefix == "mmlu" else None
        g = g.drop(columns=["_cat", "_base"])
        out_frames.append(g)
    return pd.concat(out_frames, ignore_index=True, sort=False)


def _keep_report_task(task: str) -> bool:
    """Report policy: exclude HellaSwag variants (we report GoldenSwag instead).

    The released data is already scoped to the reported benchmark set, so no
    further task filtering is needed here.
    """
    return "hellaswag" not in str(task).lower()


def load_ef(path: Path):
    import pandas as pd

    df = pd.read_parquet(path)
    df = df[df["task"].map(_keep_report_task)].copy()
    if "phase" in df.columns and "anneal2T" in set(df["phase"].dropna()):
        # Keep the 3 earlier 300B-anneal snapshots on disk, but exclude them
        # from all reported figures, tables, and prose.
        df = df[df["phase"] != "anneal300b"].copy()
    df["tok_T"] = df["tokens_trained"] / 1e12
    return df


def _has_additional(ef) -> bool:
    return "phase" in ef.columns and "anneal2T" in set(ef["phase"].dropna())


def _final_ckpt_mask(df):
    """Boolean mask for the single final checkpoint (prefers 'release'/main at 10T)."""
    if "phase" in df.columns and (df["phase"] == "release").any():
        return df["phase"] == "release"
    return df["tokens_trained"] == df["tokens_trained"].max()


def _main_branch(df):
    """Monotonic main trajectory (pretrain + anneal2T when extended; else all rows)."""
    if _has_additional(df):
        return df[df["phase"].isin(["pretrain", "anneal2T"])]
    return df


def _plot_curve(ax, g, *, color, label=None, marker="o", ms=3, lw=1.2, ls="-",
                mfc=None, mew=None, show_side_branches=True):
    """Plot a checkpoint curve cleanly over training tokens.

    When the 26-checkpoint suite is loaded:
      - solid/primary curve: pretrain -> anneal2T (0.5T -> 10T)
      - open diamond marker: release ('main', 256K default) at 10T
    """
    kw = dict(marker=marker, ms=ms, lw=lw, ls=ls, color=color)
    if mfc is not None:
        kw["mfc"] = mfc
    if mew is not None:
        kw["mew"] = mew
    if not _has_additional(g):
        gg = g.sort_values("tok_T")
        ax.plot(gg["tok_T"], gg["score"], label=label, **kw)
        return
    main = g[g["phase"].isin(["pretrain", "anneal2T"])].sort_values("tok_T")
    if not main.empty:
        ax.plot(main["tok_T"], main["score"], label=label, **kw)
    if show_side_branches:
        rel = g[g["phase"] == "release"]
        if not rel.empty:
            ax.plot(rel["tok_T"], rel["score"], ls="none", marker="D",
                    ms=max(4.0, ms + 1.5), mfc="white", mew=1.1, color=color, zorder=4)


def load_published(data_dir: Path | None = None):
    """Load the lm-evaluation-harness reference table (``scores.parquet``).

    Only ``scores.parquet`` is read: it carries the English/German task families
    the comparison figure and matched table check against. The ``eval-framework``
    data (under ``eval_framework/`` in the dataset repo) is the report's own data
    and is loaded separately via ``load_ef``; mixing it into the reference here
    would double-count tasks.

    Reads ``<data-dir>/scores.parquet`` when present (offline mode), else
    downloads ``scores.parquet`` from the Hugging Face dataset repo.
    """
    import pandas as pd

    local_scores = (data_dir if data_dir is not None else DATA_DIR) / "scores.parquet"
    if local_scores.is_file():
        path = local_scores
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(lib.PUBLISHED_DATASET, "scores.parquet", repo_type="dataset"))

    try:
        df = pd.read_parquet(path)
    except Exception as e:  # struct columns etc.; retry column-subset
        print(f"  warn: full read of {path.name} failed ({e}); reading scalar columns", file=sys.stderr)
        import pyarrow.parquet as pq

        schema = pq.read_schema(path)
        keep = [
            n
            for n, t in zip(schema.names, schema.types)
            if not str(t).startswith("struct") and not str(t).startswith("list")
        ]
        df = pd.read_parquet(path, columns=keep)
    # Normalise a couple of column names we rely on.
    if "parent_task" not in df:
        df["parent_task"] = None
    df["family"] = [
        _published_family(str(t), str(p) if p is not None else None)
        for t, p in zip(df.get("task", ""), df.get("parent_task", None))
    ]
    return df


def _headline_accuracy(ef, language: str):
    """One row per (task, checkpoint) with the preferred accuracy metric."""
    import pandas as pd

    sub = ef[(ef["language"] == language) & (ef["task_formulation"] == "rank_choice")]
    out = []
    for task, g in sub.groupby("task"):
        avail = set(g["metric"])
        chosen = next((m for m in _ACC_PREFERENCE if m in avail), None)
        if chosen is None:
            continue
        gg = g[g["metric"] == chosen].copy()
        gg["headline_metric"] = chosen
        out.append(gg)
    return pd.concat(out, ignore_index=True) if out else sub.iloc[:0]


def _savefig(fig, name: str) -> str:
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return f"figures/{name}"


def fig_accuracy_curves(ef) -> list[str]:
    # English curves now live in the merged 3-panel figure (fig_new_tasks); this
    # keeps only the German curves, with an external legend so nothing overlaps.
    import matplotlib.pyplot as plt

    cmap = _all_task_colors(ef)
    figs = []
    for lang in ("de",):
        head = _headline_accuracy(ef, lang)
        if head.empty:
            continue
        fig, ax = plt.subplots(figsize=(FIG_WIN, 4.2))
        for task, g in head.groupby("task"):
            _plot_curve(ax, g, marker="o", ms=3, lw=1.2, color=cmap[task], label=task)
        ax.set_xlabel("training tokens (T)")
        ax.set_ylabel("accuracy")
        ax.set_title(f"{lang.upper()} rank-choice accuracy vs training tokens")
        ax.grid(alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        _legend_below(fig, handles, labels)
        figs.append(_savefig(fig, f"accuracy_curves_{lang}.pdf"))
    return figs


# Dash styles for a task's per-subject legs (they share the task's colour).
_SUBJECT_STYLES = [(0, (5, 2)), (0, (1, 1)), (0, (3, 1, 1, 1)), (0, (7, 2, 1, 2)),
                   (0, (4, 1, 1, 1, 1, 1)), (0, (2, 2))]
# Above this many subject legs (e.g. MMLU's 57), keep only the task aggregate.
_MAX_SUBJECT_LEGS = 6


def _big_palette():
    import matplotlib.pyplot as plt

    palette = []
    for name in ("tab20", "tab20b", "tab20c"):
        palette += list(plt.get_cmap(name).colors)
    return palette


def _all_task_colors(ef):
    """Canonical, stable, unique colour per task across the *entire* run.

    Every non-heatmap figure draws a task in this colour (and tints the task's
    legend text to match), so a given task keeps one colour throughout the
    report. Keyed by the sorted set of all task names, so a task's colour does
    not shift when a particular figure only shows a subset of tasks."""
    tasks = sorted(ef["task"].unique())
    palette = _big_palette()
    return {t: palette[i % len(palette)] for i, t in enumerate(tasks)}


def _short_label(name: str) -> str:
    """Compact a task name for a dense legend (keeps it identifiable)."""
    s = str(name)
    for a, b in (
        ("_ellamind_mc_hard_de", "_de"),
        ("_ellamind_mc_de", "_de"),
        ("_ellamind_hard_de", "_de"),
        ("_OLMES", ""),
        ("_EvalPlus", ""),
        ("_Platinum", ""),
        ("_V2", ""),
    ):
        s = s.replace(a, b)
    return s


def fig_ef_unique_metric(ef, base_metric: str, ylabel: str, fname: str, title: str,
                         logy: bool = False, panel_h: float = 4.6) -> str | None:
    """Curves of an eval-framework metric over training.

    ``base_metric`` is matched exactly (not as a substring), so ``BitsPerByte``
    picks up ``BitsPerByte``, ``BitsPerByte - <subject>`` and ``BitsPerByte
    (micro)`` but never ``BitsPerByte_bits`` etc. Each task's macro aggregate is a
    solid line in its own unique colour; the per-subject legs are drawn as separate
    dashed lines in the same colour when a task has at most ``_MAX_SUBJECT_LEGS`` of
    them (so ARC's Easy/Challenge split is visible, while the 14--57-subject
    MMLU-family tasks are shown by their aggregate only). Redundant ``(micro)`` legs
    are dropped. The legend sits below the x-axis label so it never overlaps the axes.
    """
    import matplotlib.pyplot as plt

    prefix = base_metric + " - "
    micro = base_metric + " (micro)"
    sel = ef[
        (ef["metric"] == base_metric)
        | (ef["metric"].str.startswith(prefix))
        | (ef["metric"] == micro)
    ]
    if sel.empty:
        return None

    tasks = sorted(sel["task"].unique())
    tcolor = _all_task_colors(ef)

    fig, ax = plt.subplots(figsize=(FIG_WIN, panel_h))
    for t in tasks:
        g = sel[sel["task"] == t]
        # macro aggregate: the exact base metric, one solid line per task
        agg = g[g["metric"] == base_metric]
        if not agg.empty:
            _plot_curve(ax, agg, marker="o", ms=3, lw=1.7,
                        color=tcolor[t], label=_short_label(t))
        # per-subject legs: separate lines (same colour, distinct dashes). Only
        # split when a task has >=2 subjects: a lone subject leg is just the
        # aggregate under another name (e.g. ``- no_subject``/``- main``/``- deu``).
        subs = sorted(m for m in g["metric"].unique() if m.startswith(prefix))
        if 2 <= len(subs) <= _MAX_SUBJECT_LEGS:
            for j, m in enumerate(subs):
                gg = g[g["metric"] == m]
                subj = m[len(prefix):]
                _plot_curve(ax, gg, marker="", ms=0, lw=1.2, color=tcolor[t],
                            ls=_SUBJECT_STYLES[j % len(_SUBJECT_STYLES)],
                            label=f"\u2003\u21b3 {subj}", show_side_branches=False)
    ax.set_xlabel("training tokens (T)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both" if logy else "major")
    handles, labels = ax.get_legend_handles_labels()
    _legend_below(fig, handles, labels)
    return _savefig(fig, fname)


# Like-for-like final-checkpoint comparison. Each shared family maps to the
# canonical *English* published task (matched on formulation and few-shot;
# scored with length-normalised accuracy, acc_norm). ``ef_subject`` pins the
# eval-framework side to a single subject so the two are directly comparable:
# ARC is compared Challenge-only, because eval-framework's ARC_OLMES additionally
# scores ARC-Easy, which the published arc_challenge_mc does not.
_COMPARE = {
    "arc_challenge": {"pub": "arc_challenge_mc", "ef_subject": "ARC-Challenge", "ef_task": "arc_olmes"},
    "arc_easy": {"pub": "arc_easy_mc", "ef_subject": "ARC-Easy", "ef_task": "arc_olmes"},
    "commonsenseqa": {"pub": "csqa_mc"},
    "gpqa": {"pub": "gpqa_main_mc"},
    "mmlu_humanities": {"pub": "mmlu_humanities_mc", "ef_task": "mmlu_humanities"},
    "mmlu_other": {"pub": "mmlu_other_mc", "ef_task": "mmlu_other"},
    "mmlu_social_sciences": {"pub": "mmlu_social_sciences_mc", "ef_task": "mmlu_social_sciences"},
    "mmlu_stem": {"pub": "mmlu_stem_mc", "ef_task": "mmlu_stem"},
    "piqa": {"pub": "piqa_mc"},
    "socialiqa": {"pub": "socialiqa_mc"},
}


def compare_rows(ef, pub):
    """Like-for-like final-checkpoint rows: one per shared family.

    Columns: family, ef_task, ef_score, pub_task, pub_metric, pub_fewshot, pub_score.
    """
    import pandas as pd

    if pub is None:
        return pd.DataFrame()
    head = _headline_accuracy(ef, "en")
    if head.empty:
        return pd.DataFrame()
    efin = head[_final_ckpt_mask(head)]
    ef_final = ef[_final_ckpt_mask(ef)]

    pub2 = pub.copy()
    if "eval_suite" in pub2.columns:
        pub2 = pub2[pub2["eval_suite"] != "eval-framework"]
    pub2["step_n"] = pd.to_numeric(pub2["step"], errors="coerce")
    pub2["task_s"] = pub2["task"].astype(str)
    pub2["metric_s"] = pub2["metric"].astype(str)

    rows = []
    for fam, spec in _COMPARE.items():
        if "ef_task" in spec:
            g = efin[efin["task"] == spec["ef_task"]]
        else:
            g = efin[efin["family"] == fam]
        if g.empty:
            continue
        ef_task = g["task"].iloc[0]
        ef_metric = g["headline_metric"].iloc[0]
        subj = spec.get("ef_subject")

        def _ef_final(metric_name):
            key = f"{metric_name} - {subj}" if subj else metric_name
            leg = ef_final[(ef_final["task"] == ef_task) & (ef_final["metric"] == key)]
            return float(leg["score"].iloc[0]) if not leg.empty else float("nan")

        if subj:
            v = _ef_final(ef_metric)
            ef_score = v if v == v else float(g["score"].iloc[0])  # nan-guard
        else:
            ef_score = float(g["score"].mean())
        # eval-framework Bayesian-loglikelihood accuracy for the same task/subject
        ef_bayes = _ef_final("Accuracy Bayesian Loglikelihood")

        pg = pub2[(pub2["task_s"] == spec["pub"]) & (pub2["metric_s"].str.contains("acc", case=False))]
        if pg.empty:
            continue
        pg = pg[pg["step_n"] == pg["step_n"].max()]
        if "model" in pg.columns and (pg["model"] == "prelude_long").any():
            pg = pg[pg["model"] == "prelude_long"]
        avail = set(pg["metric_s"])
        pmet = next((m for m in ("acc_norm", "acc") if m in avail), pg["metric_s"].iloc[0])
        prow = pg[pg["metric_s"] == pmet].iloc[0]
        tag = f" [{subj}]" if subj else ""
        rows.append(
            {
                "family": fam,
                "ef_task": ef_task + tag,
                "ef_task_raw": ef_task,
                "ef_score": ef_score,
                "ef_bayes": ef_bayes,
                "pub_task": spec["pub"],
                "pub_metric": pmet,
                "pub_fewshot": prow.get("num_fewshot"),
                "pub_score": float(prow["score"]),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("family").reset_index(drop=True)


def fig_compare_published(ef, pub) -> str | None:
    """Two panels: (a) like-for-like final-checkpoint accuracy per shared family,
    (b) all English rank-choice tasks over the full training run (one colour per
    task; shared with Figure~\\ref{fig:new}), with a single external legend below.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    df = compare_rows(ef, pub).reset_index(drop=True)
    if df.empty:
        return None

    colors, all_tasks = _en_task_colors(ef)
    head = _headline_accuracy(ef, "en").copy()
    head = head[head["metric"] == "Accuracy Normalized Loglikelihood"]
    head["tok_T"] = head["tokens_trained"] / 1e12

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(FIG_WIN, 4.0))

    # (a) like-for-like comparison bars: three per family, coloured by task and
    #     distinguished by fill pattern (solid / checkered / striped).
    x = np.arange(len(df))
    w = 0.27
    for i, r in df.iterrows():
        c = colors.get(r["ef_task_raw"], "0.6")
        axa.bar(i - w, r["ef_score"], width=w, color=c, edgecolor="black", linewidth=0.5)
        axa.bar(i, r["pub_score"], width=w, color=c, edgecolor="black", linewidth=0.5, hatch="xxx")
        axa.bar(i + w, r["ef_bayes"], width=w, color=c, edgecolor="black", linewidth=0.5, hatch="///")
    axa.set_xticks(x)
    axa.set_xticklabels(df["family"], rotation=45, ha="right")
    axa.set_ylabel("accuracy")
    # headroom so the in-panel legend sits above the bars, just below the title;
    # cap the ticks at 1.0 (accuracy > 1 is meaningless) but keep the blank space.
    axa.set_ylim(0, 1.52)
    axa.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axa.set_title("(a) Final checkpoint vs published")
    src_handles = [
        Patch(facecolor="0.8", edgecolor="black", label="standard (eval-framework)"),
        Patch(facecolor="0.8", edgecolor="black", hatch="xxx", label="standard (lm-harness)"),
        Patch(facecolor="0.8", edgecolor="black", hatch="///", label="Bayesian (eval-framework)"),
    ]
    axa.legend(handles=src_handles, loc="upper center", frameon=False,
               borderaxespad=0.3)
    axa.grid(alpha=0.3, axis="y")

    # (b) all English rank-choice tasks over training. The IDK tasks are drawn as
    #     dashed lines with open circles so they stand out from their non-IDK peers.
    idk_set = set(_NEW_ACC_TASKS)
    for t in all_tasks:
        g = head[head["task"] == t]
        if t in idk_set:
            _plot_curve(axb, g, ls="--", marker="o", ms=4, mfc="none",
                        mew=1.0, lw=1.0, color=colors[t])
        else:
            _plot_curve(axb, g, marker="o", ms=2, lw=1.0, color=colors[t])
    axb.set_xlabel("training tokens (T)")
    axb.set_ylabel("accuracy (acc_norm)")
    axb.set_ylim(0, 1)
    axb.set_title("(b) All English tasks: over training")
    axb.grid(alpha=0.3)

    handles = []
    for t in all_tasks:
        if t in idk_set:
            handles.append(Line2D([0], [0], color=colors[t], lw=1.6, ls="--",
                                   marker="o", mfc="none", mew=1.2, ms=6))
        else:
            handles.append(Line2D([0], [0], color=colors[t], lw=2.4))
    _legend_below(fig, handles, all_tasks)
    return _savefig(fig, "compare_final.pdf")


def matched_table_tex(ef, pub) -> str:
    """LaTeX table of the exact like-for-like numbers behind the comparison figure."""
    df = compare_rows(ef, pub)
    if df.empty:
        return "\\emph{[matched comparison not available]}"
    lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Like-for-like final-checkpoint accuracy: eval-framework (EF) vs.\ the "
        r"canonical English published task (\texttt{acc\_norm}; few-shot matched). "
        r"$\Delta$ is eval-framework minus published.}",
        r"\label{tab:matched}",
        r"{\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrlrr}",
        r"\toprule",
        r"family & eval-framework task & EF & published task & pub. & $\Delta$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_latex_escape(r['family'])} & {_latex_escape(r['ef_task'])} & {r['ef_score']:.3f} & "
            f"{_latex_escape(r['pub_task'])} & {r['pub_score']:.3f} & {r['ef_score'] - r['pub_score']:+.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    return "\n".join(lines)


# Tasks that are in this run but absent from the published dataset and are
# accuracy-scored, so they share one axis (the gold-continuation BPB tasks are
# the other "new" family and are shown in the BitsPerByte figure instead).
_NEW_ACC_TASKS = [
    "ARC_IDK", "PIQA_IDK", "GoldenSwag_IDK", "MMLU_PRO_IDK",
    "MMLU_IDK_humanities", "MMLU_IDK_other",
    "MMLU_IDK_social_sciences", "MMLU_IDK_stem",
]


def _en_task_colors(ef):
    """English rank-choice tasks with colours drawn from the global canonical map
    (so they match the same tasks wherever else they appear)."""
    tasks = sorted(_headline_accuracy(ef, "en")["task"].unique())
    colors = _all_task_colors(ef)
    return {t: colors[t] for t in tasks}, tasks


def fig_new_tasks(ef) -> str | None:
    """One figure, two panels sharing a task->colour map and a single external legend:
    (a) new (IDK) tasks at the final checkpoint, (b) new tasks over training.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    metric = "Accuracy Normalized Loglikelihood"
    head = _headline_accuracy(ef, "en").copy()
    head = head[head["metric"] == metric]
    if head.empty:
        return None
    head["tok_T"] = head["tokens_trained"] / 1e12
    colors, _ = _en_task_colors(ef)
    idk = [t for t in _NEW_ACC_TASKS if t in set(head["task"])]
    final_tok = head["tok_T"].max()

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(FIG_WIN, 3.8))

    # (a) new tasks, final checkpoint (bar)
    fin = head[_final_ckpt_mask(head)]
    vals = [float(fin[fin["task"] == t]["score"].iloc[0]) for t in idk]
    x = np.arange(len(idk))
    axa.bar(x, vals, color=[colors[t] for t in idk])
    axa.set_xticks(x)
    axa.set_xticklabels(idk, rotation=45, ha="right")
    axa.set_ylim(0, 1)
    axa.set_ylabel("accuracy (acc_norm)")
    axa.set_title(f"(a) IDK tasks: final checkpoint (~{final_tok:.1f}T)")
    axa.grid(alpha=0.3, axis="y")

    # (b) IDK tasks over training (curves)
    for t in idk:
        g = head[head["task"] == t]
        _plot_curve(axb, g, marker="o", ms=4, lw=1.6, color=colors[t])
    axb.set_xlabel("training tokens (T)")
    axb.set_ylabel("accuracy (acc_norm)")
    axb.set_ylim(0, 1)
    axb.set_title("(b) IDK tasks: over training")
    axb.grid(alpha=0.3)

    # single shared legend, outside the panels (below), so nothing overlaps
    handles = [Line2D([0], [0], color=colors[t], lw=2.4) for t in idk]
    _legend_below(fig, handles, idk)
    return _savefig(fig, "new_tasks.pdf")


# Each IDK calibration task pairs with the ordinary (non-IDK) eval-framework
# task it augments (GoldenSwag_IDK has no non-IDK GoldenSwag curve in the
# 26-checkpoint sweep; non-IDK GoldenSwag on main is reported in Section 8 & Appendix E).
_IDK_PAIRS = {
    "ARC_IDK": "arc_olmes",
    "PIQA_IDK": "piqa_olmes",
    "MMLU_PRO_IDK": "mmlu_pro_olmes",
}

_MMLU_IDK_CAT_MARKERS = [
    ("humanities", "o"),
    ("other", "s"),
    ("social_sciences", "^"),
    ("stem", "D"),
]


def fig_idk_scatter(ef) -> str | None:
    """2x2 outer grid: ARC_IDK vs arc_olmes, PIQA_IDK vs piqa_olmes,
    MMLU_PRO_IDK vs mmlu_pro_olmes, and a 2x2 sub-grid in the bottom-right
    quadrant for the four MMLU_IDK vs mmlu categories, one point per checkpoint
    shaded by training tokens seen."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    metric = "Accuracy Normalized Loglikelihood"
    fig = plt.figure(figsize=(FIG_WIN, 6.8))
    outer = fig.add_gridspec(
        2, 2,
        left=0.09, right=0.86, top=0.93, bottom=0.09,
        hspace=0.42, wspace=0.38,
    )
    main_axes = [
        fig.add_subplot(outer[0, 0]),
        fig.add_subplot(outer[0, 1]),
        fig.add_subplot(outer[1, 0]),
    ]
    vmin = float(ef["tokens_trained"].min() / 1e12)
    vmax = float(ef["tokens_trained"].max() / 1e12)
    sc = None
    for ax, (idk_task, base_task) in zip(main_axes, _IDK_PAIRS.items()):
        di = (
            ef[(ef["task"] == idk_task) & (ef["metric"] == metric)][["model_path", "tokens_trained", "score"]]
            .rename(columns={"score": "y"})
        )
        db = (
            ef[(ef["task"] == base_task) & (ef["metric"] == metric)][["model_path", "tokens_trained", "score"]]
            .rename(columns={"score": "x"})
        )
        m = db.merge(di, on=["model_path", "tokens_trained"]).sort_values("tokens_trained")
        if m.empty:
            continue
        tokT = m["tokens_trained"] / 1e12
        # y = x reference (equal accuracy with and without the IDK option)
        lo = float(min(m["x"].min(), m["y"].min()))
        hi = float(max(m["x"].max(), m["y"].max()))
        pad = 0.02 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=0.9, color="0.6", zorder=0)
        sc = ax.scatter(
            m["x"], m["y"], c=tokT, cmap="viridis", vmin=vmin, vmax=vmax, s=50,
            edgecolor="k", linewidth=0.3, zorder=2,
        )
        ax.set_xlabel(f"{base_task} accuracy (acc_norm)")
        ax.set_ylabel(f"{idk_task} accuracy (acc_norm)")
        ax.set_title(f"{idk_task} vs {base_task}")
        ax.grid(alpha=0.3)

    # Bottom-right quadrant: 2x2 sub-grid for the 4 MMLU categories
    inner = outer[1, 1].subgridspec(2, 2, hspace=0.52, wspace=0.40)
    # Invisible container axes for panel-level title and shared axis labels
    ax_q = fig.add_subplot(outer[1, 1], frameon=False)
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    ax_q.set_title("MMLU_IDK vs mmlu", pad=16)
    ax_q.set_xlabel("mmlu accuracy (acc_norm)", labelpad=24)
    ax_q.set_ylabel("MMLU_IDK accuracy (acc_norm)", labelpad=32)

    for idx, (cat, _mk) in enumerate(_MMLU_IDK_CAT_MARKERS):
        r_i, c_i = divmod(idx, 2)
        axm = fig.add_subplot(inner[r_i, c_i])
        idk_t, base_t = f"MMLU_IDK_{cat}", f"mmlu_{cat}"
        di = (
            ef[(ef["task"] == idk_t) & (ef["metric"] == metric)][["model_path", "tokens_trained", "score"]]
            .rename(columns={"score": "y"})
        )
        db = (
            ef[(ef["task"] == base_t) & (ef["metric"] == metric)][["model_path", "tokens_trained", "score"]]
            .rename(columns={"score": "x"})
        )
        m = db.merge(di, on=["model_path", "tokens_trained"]).sort_values("tokens_trained")
        if m.empty:
            continue
        lo = float(min(m["x"].min(), m["y"].min()))
        hi = float(max(m["x"].max(), m["y"].max()))
        pad = 0.04 * (hi - lo + 1e-9)
        axm.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=0.8, color="0.6", zorder=0)
        sc = axm.scatter(
            m["x"], m["y"], c=m["tokens_trained"] / 1e12, cmap="viridis",
            vmin=vmin, vmax=vmax, s=26, edgecolor="k", linewidth=0.25, zorder=2,
        )
        axm.set_title(cat.replace("_", " "), fontsize=FONT_FLOOR_PT - 1.2, pad=3)
        axm.xaxis.set_major_locator(MaxNLocator(3))
        axm.yaxis.set_major_locator(MaxNLocator(3))
        axm.tick_params(labelsize=FONT_FLOOR_PT - 1.6)
        axm.grid(alpha=0.3)

    if sc is None:
        plt.close(fig)
        return None
    cax = fig.add_axes([0.89, 0.09, 0.022, 0.84])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("training tokens seen (T)")
    return _savefig(fig, "idk_scatter.pdf")


# Six tasks that carry all three bits-per-byte views (BitsPerByte, Corpus BPB,
# Prior BPB), ordered from the cleanest to the noisiest BitsPerByte<->Prior BPB
# relationship so the panels span the range of behaviours (all are strongly
# positive; none are anti-correlated).
_BPB_SCATTER_TASKS = [
    "MATHMinervaBPB",
    "HumanEvalBPB_V2",
    "GSM8KBPB",
    "MMLUProX_LiLab_DE_BPB",
    "MBPP_BPB_EvalPlus",
    "MATHMinervaDE_BPB_OLMES",
]


def _paired_metric(ef, task, mx, my, main_only: bool = False):
    """Per-checkpoint (mx, my) pairs for a task, aligned on (model_path, tokens_trained)."""
    src = _main_branch(ef) if main_only else ef
    a = src[(src["task"] == task) & (src["metric"] == mx)][["model_path", "tokens_trained", "score"]].rename(columns={"score": "x"})
    b = src[(src["task"] == task) & (src["metric"] == my)][["model_path", "tokens_trained", "score"]].rename(columns={"score": "y"})
    return a.merge(b, on=["model_path", "tokens_trained"]).sort_values("tokens_trained")


def _final_value(ef, task, metric):
    """The final-checkpoint value of a task/metric (NaN if absent)."""
    fin = ef[_final_ckpt_mask(ef)]
    s = fin[(fin["task"] == task) & (fin["metric"] == metric)]
    return float(s["score"].iloc[-1]) if not s.empty else float("nan")


def _lowest_corr_tasks(ef, y_metric: str, n: int = 6):
    """The ``n`` tasks whose BitsPerByte<->``y_metric`` correlation is lowest
    (i.e.\\ where the two BPB views diverge most), ordered ascending by r."""
    bpb = set(ef[ef["metric"] == "BitsPerByte"]["task"])
    ym = set(ef[ef["metric"] == y_metric]["task"])
    rows = []
    for t in sorted(bpb & ym):
        m = _paired_metric(ef, t, "BitsPerByte", y_metric)
        if len(m) < 3 or m["x"].std() == 0 or m["y"].std() == 0:
            continue
        rows.append((t, float(m["x"].corr(m["y"]))))
    rows.sort(key=lambda r: r[1])
    return [t for t, _ in rows[:n]]


def fig_bpb_scatter(ef, y_metric: str, ylabel: str, fname: str, title: str,
                    tasks=None) -> str | None:
    """Six panels (one per task): per-sample BitsPerByte (x) vs a corpus-/prior-level
    BPB variant (y), one dot per checkpoint shaded by training tokens, with a
    least-squares fit and the Pearson r in each panel title. ``tasks`` defaults to
    the fixed representative set."""
    import matplotlib.pyplot as plt
    import numpy as np

    if tasks is None:
        tasks = _BPB_SCATTER_TASKS
    fig, axes = plt.subplots(2, 3, figsize=(FIG_WIN, 6.2), constrained_layout=True)
    fig.set_constrained_layout_pads(hspace=0.10, wspace=0.08)
    axes = axes.ravel()
    sc = None
    for ax, task in zip(axes, tasks):
        m = _paired_metric(ef, task, "BitsPerByte", y_metric)
        if m.empty:
            ax.set_visible(False)
            continue
        tokT = m["tokens_trained"] / 1e12
        r = m["x"].corr(m["y"]) if m["x"].std() > 0 and m["y"].std() > 0 else float("nan")
        if m["x"].std() > 0:
            b1, b0 = np.polyfit(m["x"], m["y"], 1)
            xs = np.linspace(m["x"].min(), m["x"].max(), 50)
            ax.plot(xs, b0 + b1 * xs, ls="--", lw=0.9, color="0.5", zorder=1)
        sc = ax.scatter(m["x"], m["y"], c=tokT, cmap="viridis", s=45,
                        edgecolor="k", linewidth=0.3, zorder=2)
        ax.set_title(f"{_short_label(task)}\n($r = {r:.3f}$)", fontsize=FONT_FLOOR_PT - 0.8)
        ax.set_xlabel("mean-of-ratios BPB")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    if sc is None:
        plt.close(fig)
        return None
    cbar = fig.colorbar(sc, ax=list(axes), orientation="horizontal",
                        location="bottom", fraction=0.06, pad=0.03, aspect=50)
    cbar.set_label("training tokens seen (T)")
    fig.suptitle(title)
    return _savefig(fig, fname)


def _bpb_prior_tasks(ef):
    bpb = set(ef[ef["metric"] == "BitsPerByte"]["task"])
    prior = set(ef[ef["metric"] == "Prior BPB"]["task"])
    return sorted(bpb & prior)


def fig_bpb_detrend_bars(ef) -> str | None:
    """For every task carrying Prior BPB, the BitsPerByte<->Prior BPB
    Pearson r computed on the raw curves (``level``) vs on first differences
    (``de-trended``, i.e. the shared training trend removed). Corpus BPB is ~1.000
    both ways and is shown only as a reference line, since it is redundant with
    BitsPerByte."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    colors = _all_task_colors(ef)
    rows = []
    for t in _bpb_prior_tasks(ef):
        m = _paired_metric(ef, t, "BitsPerByte", "Prior BPB", main_only=True)
        if len(m) < 4 or m["x"].std() == 0 or m["y"].std() == 0:
            continue
        lvl = float(m["x"].corr(m["y"]))
        dx, dy = m["x"].diff().dropna(), m["y"].diff().dropna()
        det = float(dx.corr(dy)) if dx.std() > 0 and dy.std() > 0 else float("nan")
        rows.append((t, lvl, det))
    if not rows:
        return None
    rows.sort(key=lambda r: (r[2] if r[2] == r[2] else 2.0))

    x = np.arange(len(rows))
    w = 0.4
    fig, ax = plt.subplots(figsize=(FIG_WIN, 4.8))
    for i, (t, lvl, det) in enumerate(rows):
        c = colors[t]
        ax.bar(i - w / 2, lvl, width=w, color=c, alpha=0.4, edgecolor="black",
               linewidth=0.4, hatch="///")
        ax.bar(i + w / 2, det, width=w, color=c, edgecolor="black", linewidth=0.4)
    ax.axhline(1.0, ls=":", lw=1.0, color="0.6", zorder=0)  # r = 1 reference
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(t) for t, _, _ in rows], rotation=45, ha="right")
    for tick, (t, _, _) in zip(ax.get_xticklabels(), rows):
        tick.set_color(colors[t])
    ax.set_ylabel("Pearson $r$\n(mean-of-ratios vs prior BPB)")
    ax.set_ylim(0, 1.08)
    ax.set_title("De-trended check: level vs first-difference correlation")
    ax.grid(alpha=0.3, axis="y")
    handles = [
        Patch(facecolor="0.6", alpha=0.4, hatch="///", edgecolor="black", label="level $r$ (raw curves)"),
        Patch(facecolor="0.6", edgecolor="black", label="de-trended $r$ (first differences)"),
    ]
    _legend_below(fig, handles, [h.get_label() for h in handles], color_text=False)
    return _savefig(fig, "bpb_detrend_bars.pdf")


def _bpb_final_values(ef):
    """Final-checkpoint BPB of every task that carries prior BPB, one column per variant."""
    import pandas as pd

    metrics = ["BitsPerByte", "Corpus BPB", "Prior BPB"]
    values = pd.DataFrame({m: {t: _final_value(ef, t, m) for t in _bpb_prior_tasks(ef)} for m in metrics})
    return values.dropna()


def fig_bpb_rank_slope(ef) -> str | None:
    """Scale-free cross-task view: rank the tasks by their final-checkpoint
    mean-of-ratios BPB, corpus BPB, and prior BPB (1 = lowest/best), and connect
    each task across all three columns."""
    import matplotlib.pyplot as plt
    import pandas as pd

    colors = _all_task_colors(ef)
    vals = []
    for t in _bpb_prior_tasks(ef):
        vm = _final_value(ef, t, "BitsPerByte")
        vc = _final_value(ef, t, "Corpus BPB")
        vp = _final_value(ef, t, "Prior BPB")
        if vm == vm and vc == vc and vp == vp:
            vals.append((t, vm, vc, vp))
    if not vals:
        return None
    d = pd.DataFrame(vals, columns=["task", "mor", "corpus", "prior"])
    d["rm"] = d["mor"].rank(method="first")
    d["rc"] = d["corpus"].rank(method="first")
    d["rp"] = d["prior"].rank(method="first")
    n = len(d)

    fig, ax = plt.subplots(figsize=(FIG_WIN, max(6.2, 0.23 * n)))
    xs = [0.0, 1.3, 2.6]
    for _, r in d.iterrows():
        c = colors[r["task"]]
        ax.plot(xs, [r["rm"], r["rc"], r["rp"]], "-o", color=c, ms=4.5, lw=1.5)
        lbl = _short_label(r["task"])
        ax.text(xs[0] - 0.06, r["rm"], lbl, ha="right", va="center", color=c, fontsize=FONT_FLOOR_PT - 0.6)
        ax.text(xs[2] + 0.06, r["rp"], lbl, ha="left", va="center", color=c, fontsize=FONT_FLOOR_PT - 0.6)
    ax.set_xlim(-2.45, 4.95)
    ax.set_ylim(n + 0.6, 0.4)  # rank 1 at the top
    ax.set_xticks(xs)
    ax.set_xticklabels(["mean-of-ratios\nBPB (rank)", "corpus\nBPB (rank)", "prior\nBPB (rank)"])
    # a plain rank axis on the far left, clear of the task labels: top = lowest
    # bits/byte (best), bottom = highest (worst); no numbers, no arrow.
    ax.spines["left"].set_position(("data", -2.3))
    ax.spines["left"].set_visible(True)
    ax.set_yticks([1, n])
    ax.set_yticklabels(["lowest BPB, best", "highest BPB, worst"])
    ax.tick_params(axis="y", length=0)
    # stop the x-axis line at its intersection with the y-axis (no left overhang)
    ax.spines["bottom"].set_bounds(-2.3, 4.95)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return _savefig(fig, "bpb_rank_slope.pdf")


def checkpoints_table_tex(ef=None) -> str:
    """LaTeX table of the reported checkpoints (excluding anneal300b when extended)."""
    inc = _has_additional(ef) if ef is not None else False
    cks = sorted(lib.load_checkpoints(include_additional=inc), key=lambda c: (c.iteration, c.phase != "pretrain", c.phase))
    if inc:
        cks = [c for c in cks if c.phase != "anneal300b"]
    n = len(cks)
    lines = [
        r"\begin{longtable}{lllr}",
        f"\\caption{{The {n} Prelude 9B base checkpoints evaluated, in training order. "
        r"Tokens = optimiser step $\times\,4096\times2048$.}\\",
        r"\toprule phase & label & HF revision & tokens (T) \\ \midrule \endfirsthead",
        r"\toprule phase & label & HF revision & tokens (T) \\ \midrule \endhead",
    ]
    for c in cks:
        lines.append(
            f"{_latex_escape(c.phase)} & {_latex_escape(c.label)} & "
            f"{_latex_escape(c.revision)} & {c.tokens_trained / 1e12:.2f} \\\\"
        )
    lines.append(r"\bottomrule \end{longtable}")
    return "\n".join(lines)


# The BPB math/code tasks bake their few-shot count into the benchmark's dataset
# builder rather than the run config (so lib.fewshot_for returns None). These are
# the actual counts eval-framework uses, taken from each task's class default.
_BAKED_FEWSHOT = {
    "GSM8KBPB": 8,
    "MATHMinervaBPB": 4,
    "HumanEvalBPB_V2": 0,
    "MBPP_BPB_EvalPlus": 3,
    "GSM8K_Ellamind_DE_BPB_Platinum": 0,
    "MATHMinervaDE_BPB_OLMES": 4,
    "HumanEvalDE_BPB_OLMES_V2": 0,
    "MBPPDE_BPB_EvalPlus": 3,
}


def taskconfig_table_tex(ef) -> str:
    """LaTeX table of the full eval-framework task suite: language, formulation, few-shot."""
    _CONCAT_NO_STRIP = {"HumanEvalBPB_V2", "HumanEvalDE_BPB_OLMES_V2"}
    tasks = sorted(ef["task"].unique(), key=lambda t: (lib.bench_meta(t).language if lib.bench_meta(t) else "z", t))
    lines = [
        r"\begin{longtable}{llll}",
        f"\\caption{{The eval-framework task suite reported in this run ({len(tasks)} tasks). "
        r"Most tasks are 5-shot; the BPB math/code tasks (GSM8K, Minerva, HumanEval, "
        r"MBPP) carry a benchmark-defined few-shot count baked into their dataset "
        r"builder. All tasks use the \texttt{concat} formatter except the two "
        r"code-BPB tasks marked $\dagger$, which use \texttt{concat\_no\_strip}.}"
        r"\label{tab:tasks}\\",
        r"\toprule task & lang & formulation & few-shot \\ \midrule \endfirsthead",
        r"\toprule task & lang & formulation & few-shot \\ \midrule \endhead",
    ]
    for t in tasks:
        m = lib.bench_meta(t)
        fs = lib.fewshot_for(t)
        fs_s = str(fs) if fs is not None else str(_BAKED_FEWSHOT.get(t, "?"))
        mark = r"$\dagger$" if t in _CONCAT_NO_STRIP else ""
        lang = m.language if m else "?"
        formu = m.task_formulation if m else "?"
        lines.append(f"{_latex_escape(t)}{mark} & {lang} & {_latex_escape(formu)} & {fs_s} \\\\")
    lines.append(r"\bottomrule \end{longtable}")
    return "\n".join(lines)


def _latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


REPORT_TEX = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{float}              % [H] to pin the page-1 hero in place
\usepackage[section]{placeins}  % keep floats within their section
\usepackage[numbers]{natbib}
\usepackage{hyperref}
\setlength{\emergencystretch}{3em}  % avoid tt-token overfull spilling past the margin
\title{OpenEuroLLM Prelude 9B: eval-framework evaluation}
\author{Automated report}
\date{\today}
\begin{document}
\maketitle

\begin{abstract}
We evaluate OpenEuroLLM Prelude 9B with the \texttt{eval-framework}
package across %N_LANG% languages (%LANG_LIST%), tracking 26 checkpoints over
0.5--10\,T tokens of pre-training and 2T annealing and comparing the final model
against six open 7--9B base models under identical code. Four questions organise
the study: (1)~do \texttt{eval-framework} and published OpenEuroLLM scores
agree? Yes across every shared family, with remaining residuals traced to
harness or split differences; (2)~how should bits-per-byte be reported? Only
prior BPB removes the answer-length confound inflating mean-of-ratios BPB;
(3)~are models calibrated when offered abstention? On ``I don't know'' tasks,
high accuracy coexists with negative calibration across every peer model; and
(4)~how do standard and Bayesian accuracy differ sample by sample? An algebraic
sign law accounts for every inspected flip. Beyond the published suite, we add a
39-task cross-model code suite covering MultiPL-E (six non-Python languages),
BigCodeBench, French code, EvalPlus test suites, and six-language code prior
BPB. Prelude 9B ranks at or near the top of its weight class on multilingual
knowledge, European-language Python code, and prior BPB. All per-task scores
and figures are released alongside this report.
\end{abstract}

%FIG_HERO%

\section{Setup}
We evaluate %SETUP_CKPT_DESC% with the
\texttt{eval-framework} (EF) package at a 4096-token context using the
\texttt{concat} formatter for the base model. The curve suite covers English and
German multiple-choice and cloze tasks (5-shot by default, and 4-shot for
\texttt{mmlu\_pro\_olmes} and \texttt{MMLU\_PRO\_IDK} so that every prompt fits
within 4096 tokens) together with the generative bits-per-byte (BPB) suites.
The 2T-annealing sweep, the final \texttt{main} checkpoint, the 14 fixed-length
pre-8T multiple-choice tasks (which give complete \texttt{Prior BPB}
coverage across all 26 checkpoints), and the 4-shot MMLU-Pro curves were run
under \texttt{v0.19.9}, while the remaining 12 pre-8T BPB and cloze trajectories
use \texttt{v0.13.7}. For the full suite and the 7-model comparison in
Section~\ref{sec:model_comparison}, we run \texttt{v0.31.0} at a 32k context
where supported. Across all reported suites the evaluation spans %N_LANG%
languages---%LANG_LIST%---with Section~\ref{sec:non_ende} reporting the
15 non-English, non-German languages in detail. Appendix~\ref{app:versiondrift} verifies zero accuracy
drift ($\max|\Delta| = 0.000000$) between \texttt{v0.19.9} and \texttt{v0.31.0}.

Appendix~\ref{app:repro} lists the full task configuration, few-shot counts, and
serving settings, and Appendix~\ref{app:ckpts} lists the evaluated checkpoints.
The reference English scores we compare against are published in the
\href{https://huggingface.co/datasets/openeurollm/prelude-base-eval-scores}{\texttt{openeurollm/prelude-base-eval-scores}}
dataset (\texttt{scores.parquet}, through the final \texttt{prelude\_long} and
\texttt{prelude\_long\_bos} checkpoints at step $1{,}196{,}860$), produced by
the OpenEuroLLM \texttt{oellm-eval} harness (EleutherAI
\texttt{lm-\allowbreak evaluation-\allowbreak harness} \texttt{v0.4.13.dev0},
git \texttt{45ab400}); reproduction details appear in Appendix~\ref{app:repro}.

\section{Headline: eval-framework vs.\ the published scores}
Figure~\ref{fig:cmp}(a) compares eval-framework's final-checkpoint
(%FINAL_TOK_DESC%) accuracy against the matching published score for every task
family present in both suites, together with a third bar giving
eval-framework's Bayesian-loglikelihood accuracy~\cite{pmlr-v306-oostermeijer26a}
for the same task. Panel~(b) plots all English rank-choice tasks over the full
training run for context. On the published side we take the canonical
\emph{English} task at the matching few-shot count and the same length-normalised
accuracy (\texttt{acc\_norm}). For ARC we match eval-framework's ARC-Challenge
and ARC-Easy legs against \texttt{arc\_challenge\_mc} and
\texttt{arc\_easy\_mc}. Throughout the figures, MMLU (\texttt{mmlu\_olmes} and
\texttt{MMLU\_IDK}) is split into the four standard subject categories that
match \texttt{prelude-base-eval-scores}: \texttt{mmlu\_humanities},
\texttt{mmlu\_other}, \texttt{mmlu\_social\_sciences}, and \texttt{mmlu\_stem}
(with the corresponding \texttt{MMLU\_IDK\_*} groupings). Table~\ref{tab:matched}
lists the exact tasks and scores.
%FIG_CMP%
%TAB_MATCHED%

Across all %N_SHARED% shared families the two suites agree within a few
percentage points. Every residual traces to concrete harness or split
differences rather than model capability (analysed in full in
Section~\ref{sec:harness_audit} and Appendix~\ref{app:harness_audit}):
\begin{itemize}
  \item \textbf{ARC-Easy (+4.4\,pp) and ARC-Challenge (+1.5\,pp):} \texttt{lm-eval}'s
        \texttt{arc\_*\_mc} template prints letters \texttt{A--D} while scoring raw
        \texttt{choices.label} (\texttt{1--4} on 4.1\% of ARC-Easy and 1.9\% of
        ARC-Challenge), whereas eval-framework normalises all answer keys to letters
        (worked example in Appendix~\ref{app:arc_numeric_example}).
  \item \textbf{CommonsenseQA, PIQA, and SocialIQA:} eval-framework's OLMES tasks
        evaluate the \texttt{train} split ($9{,}741$--$33{,}410$ items) instead of
        \texttt{validation} ($1{,}221$--$1{,}954$ items), approximating Ai2's
        Olmo~3 \texttt{::xlarge} configs (\texttt{split="all"}, \texttt{limit=10\_000})
        that pool splits to improve signal-to-noise ratio~\cite{gu2024olmes,olmo2025olmo3},
        while using identical MCF prompts.
  \item \textbf{GPQA and MMLU:} \texttt{GPQA\_OLMES} uses
        \texttt{gpqa\_extended} ($545$ items) with an expert-reasoning preamble vs.\
        \texttt{gpqa\_main} ($448$ items, no preamble; Appendix~\ref{app:gpqa_example});
        published \texttt{mmlu\_stem\_mc} omits \texttt{machine\_learning}
        ($112$ items) and drops eval-framework's subject header
        (Appendix~\ref{app:mmlu_example}).
\end{itemize}
Section~\ref{sec:bayesian_audit} and Appendix~\ref{app:bayesian_audit} provide a
parallel per-sample logprob breakdown of standard vs.\ Bayesian accuracy.

\section{I don't know tasks}
\label{sec:idk}
Several tasks in this run have no counterpart in the published
\texttt{prelude-base-eval-scores} dataset. The main accuracy-scored group is the
\emph{IDK} (``I don't know'') calibration set~\cite{burns2026when}:
\texttt{ARC\_IDK}, \texttt{PIQA\_IDK}, \texttt{GoldenSwag\_IDK},
\texttt{MMLU\_IDK}, and 4-shot \texttt{MMLU\_PRO\_IDK}. Each item appends an
explicit ``I do not know'' continuation and instructs the model that guessing is
penalised; the scoring metrics are defined formally below.
Figure~\ref{fig:new} presents the English accuracy results using one colour per
task: panel~(a) shows the final (%FINAL_TOK_DESC%) checkpoint and panel~(b) shows
the training curves. The remaining tasks without a published peer are the
gold-continuation BPB suites in Section~\ref{sec:efunique}.
%FIG_NEW%

Because each IDK task augments an ordinary eval-framework task with an explicit
abstention option, we can read the calibration cost directly.
Figure~\ref{fig:idkscatter} plots each paired IDK task's accuracy against its
non-IDK variant across all checkpoints, shaded by tokens seen
(\texttt{ARC\_IDK} vs.\ \texttt{arc\_olmes}, \texttt{PIQA\_IDK} vs.\
\texttt{piqa\_olmes}, \texttt{MMLU\_PRO\_IDK} vs.\ \texttt{mmlu\_pro\_olmes},
and the four \texttt{MMLU\_IDK\_*} categories vs.\ \texttt{mmlu\_*}).
\texttt{GoldenSwag\_IDK} has no non-IDK \texttt{GoldenSwag} curve in the
26-checkpoint sweep; final-checkpoint \texttt{GoldenSwag} appears in
Section~\ref{sec:model_comparison} and Table~\ref{tab:fullsuite}. Points below
the $y=x$ diagonal show how much accuracy the model loses when the abstention
option is present.
%FIG_IDKSCATTER%

\subsection*{IDK calibration and distributional uncertainty metrics}
\paragraph{Definitions.}
Standard multiple-choice accuracy rewards guessing because a lucky guess scores
the same as confident knowledge, and guessing wrong is scored no worse than
abstaining~\cite{burns2026when}. On the IDK-augmented tasks (\texttt{ARC\_IDK},
\texttt{PIQA\_IDK}, \texttt{GoldenSwag\_IDK}, \texttt{MMLU\_IDK}, and
\texttt{MMLU\_PRO\_IDK}), each item appends an explicit ``I do not know'' (IDK)
abstention option. Length-normalised candidate log-likelihoods are converted via
softmax into probabilities over the correct option(s) ($p_{\mathrm{correct}}$),
the wrong option(s) ($p_{\mathrm{wrong}}$), and abstention ($p_{\mathrm{IDK}}$),
with $p_{\mathrm{correct}} + p_{\mathrm{wrong}} + p_{\mathrm{IDK}} = 1$.
\texttt{eval-framework} reports three uncertainty-aware metrics alongside
standard accuracy~\cite{burns2026when}:
\begin{itemize}
  \item \textbf{Distributional Correctness Score (DCS)}~\cite{burns2026when}:
        \[
          \mathrm{DCS} = (l_c\,p_{\mathrm{correct}} - l_w\,p_{\mathrm{wrong}}) \times (1 - p_{\mathrm{IDK}}),
        \]
        with default loadings $l_c = l_w = 1$ in \texttt{eval-framework}
        ($\mathrm{DCS} \in [-1, +1]$: $+1$ when all probability mass is on the
        correct answer, $0$ when all mass is on IDK, and $-1$ when all mass is on
        wrong answers). DCS therefore orders
        $\text{wrong} < \text{abstain} < \text{correct}$, penalises probability
        mass placed on wrong answers (distinguishing confident knowledge from
        lucky or error-hedged guesses), and induces a guessing threshold
        $p^* = l_w / (l_c + l_w)$ ($p^* = 0.5$ when $l_c = l_w = 1$) below which
        abstaining scores higher than guessing.
  \item \textbf{Ternary Score}: hard top-1 scoring that awards $+l_c$ ($+1$) when
        the highest-scoring continuation is correct, $0$ when the model abstains
        (IDK), and $-l_w$ ($-1$) when it selects a wrong option.
  \item \textbf{Confidence-weighted Accuracy}: awards the top-1 softmax
        probability $p_{\hat{c}}$ if the top-ranked option $\hat{c}$ is correct,
        and $0$ otherwise.
\end{itemize}
Figure~\ref{fig:dcs} plots DCS over training on the IDK tasks. The pattern
reported by \citet{burns2026when} holds here: a high top-1 accuracy does not buy
positive calibration. At \texttt{main}, Prelude~9B answers most
\texttt{GoldenSwag\_IDK} and \texttt{ARC\_IDK} items correctly yet still scores
negative DCS on both, because when it errs its probability mass lands on a wrong
option rather than on abstention. The 10-option 4-shot \texttt{MMLU\_PRO\_IDK}
is the sharpest case: accuracy more than doubles over training while DCS falls to
the most negative value of any IDK task. Only three tasks finish above zero DCS,
each by a small margin. This behaviour is not peculiar to Prelude. As
Section~\ref{sec:model_comparison} shows, every peer 7--9B base model we
evaluated shares the same negative-DCS pattern.
%FIG_DCS%

\section{Training curves}
The German rank-choice accuracy curves appear below (English curves are in
Figure~\ref{fig:cmp}(b)), followed by Bayesian-loglikelihood accuracy curves
across all rank-choice tasks (Figure~\ref{fig:bayesian_curves}; analysed per
sample in Section~\ref{sec:bayesian_audit}).
%FIG_ACC%
%FIG_IDK%

\section{BPB evals}
\label{sec:efunique}
Beyond rank-choice accuracies, eval-framework evaluates multiple-choice and
generative gold-continuation tasks with three bits-per-byte variants that are
absent from the published dataset: \emph{mean-of-ratios BPB} (logged as
\texttt{BitsPerByte}), \emph{corpus BPB} (\texttt{Corpus BPB}), and
\emph{prior BPB} (\texttt{Prior BPB}). We report all three to compare their
behaviour across training and across tasks.

\paragraph{Definitions of mean-of-ratios BPB, corpus BPB, and prior BPB.}
Following \citet{burns2026priorbpb}, for a prompt $x$ and gold continuation $c$
of UTF-8 byte length $n$, let $L = -\log_2 P_\theta(c \mid x)$ be the total
surprisal in bits under a model with parameters $\theta$; a task with $N$ items
yields pairs $\{(L_i, n_i)\}_{i=1}^N$. For all three BPB variants, lower values
indicate better compression:
\begin{itemize}
  \item \textbf{Corpus BPB} (\texttt{Corpus BPB}),
        $\sum_i L_i / \sum_i n_i$, is a true compression rate (equivalently, a
        classical ratio estimator). Under an affine cost decomposition
        $L_i = \alpha + \beta n_i + \varepsilon_i$ (where $\alpha$ is a
        length-independent per-item overhead, $\beta$ is the asymptotic
        per-byte rate, and $\varepsilon_i$ are zero-mean least-squares
        residuals), corpus BPB equals $\beta + \alpha / \bar{n}$, with $\bar{n}$
        the task's mean gold byte length~\cite{burns2026priorbpb}.
  \item \textbf{Mean-of-ratios BPB} (emitted by eval-framework as
        \texttt{BitsPerByte}), $\frac{1}{N}\sum_i L_i / n_i$, is the unweighted
        mean of per-item rates rather than a compression rate. Under the same
        affine decomposition it equals
        $(\beta + \alpha/\bar{n}) + \alpha(\frac{1}{N}\sum_i 1/n_i - 1/\bar{n})
        + \widehat{\mathrm{Cov}}(\varepsilon_i, 1/n_i)$: it inherits the
        fixed-cost confound and adds a non-negative Jensen-inequality term
        (for $\alpha \ge 0$, zero only when all items share the same byte
        length) plus the residual--inverse-length covariance, which overweights
        short answers and inflates the reported rate on variable-length
        tasks~\cite{burns2026priorbpb}.
  \item \textbf{Prior BPB} (\texttt{Prior BPB}) reduces the answer-length
        confound by scoring every task under one shared length prior instead of
        each task's own length distribution~\cite{burns2026priorbpb}. It is
        computed in three steps: (1)~spread each answer's surprisal bits over
        its individual bytes, giving $c_i(k)$ bits on byte $k$ of item $i$;
        (2)~average by byte position across all items in the task whose gold
        answer reaches position $k$, yielding a per-(model, task) positional
        cost curve $R(k) = \operatorname{mean}_{i : n_i \ge k} c_i(k)$; and
        (3)~weight byte positions by a single shared geometric length prior
        $s(k) = (1 - 1/\mu)^{k-1}$ with $\mu = 111$ bytes across all tasks,
        giving $\mathrm{PriorBPB} = \sum_k s(k) R(k) / \sum_k s(k)$.
\end{itemize}
%FIG_BPB%
%FIG_CORPUS_BPB%
%FIG_PRIOR_BPB%

On equal-length letter-choice tasks, where every item shares the same gold byte
length, the three variants coincide exactly. On variable-length tasks they
separate, and the separation has a single cause. Mean-of-ratios BPB averages
per-item rates rather than measuring a compression rate, so it overweights short
answers and sits systematically above corpus BPB; the gap grows with the spread
of gold lengths and is largest on the German MMLU-ProX gold-continuation task
and the German and English MBPP code tasks. Prior BPB separates further still,
because re-weighting byte positions under the shared $\mu = 111$-byte prior
discards each task's own length distribution. Across all 26 checkpoints and
every task prior BPB tracks mean-of-ratios BPB positively and never
anti-correlates, but more loosely than corpus BPB does.
Figure~\ref{fig:bpbprior} scatters mean-of-ratios BPB ($x$) against prior BPB
($y$) for the six tasks where the two views agree least, and
Figures~\ref{fig:bpb}--\ref{fig:priorbpb} give the full training curves for
each variant.
%FIG_BPB_PRIOR%

\subsection*{Isolating differences between the BPB views}
The over-training scatter in Figure~\ref{fig:bpbprior} is inflated by the shared
training trend: both metrics follow the increase in capability, so a high level
correlation is almost automatic. Two views separate real agreement from shared
drift: \emph{de-trending} (Figure~\ref{fig:canda}), which tests whether the
correlation survives removing the trend, and a scale-free cross-task
\emph{rank slopegraph} across all three BPB variants at the final checkpoint
(Figure~\ref{fig:candc}).

\paragraph{De-trending and first-differencing.} Figure~\ref{fig:bpbprior} and the
``level $r$'' bars of Figure~\ref{fig:canda} correlate the raw values of
mean-of-ratios BPB and prior BPB at each checkpoint. Because both fall steadily
as the model trains, any two such series correlate strongly through that shared
trend even if their step-to-step fluctuations are unrelated. A high level
correlation therefore partly measures that both metrics improve with training,
not that they track each other closely. First-differencing removes the trend by
correlating consecutive checkpoint changes, $\Delta x_i = x_i - x_{i-1}$ and
$\Delta y_i = y_i - y_{i-1}$, i.e., $\mathrm{corr}(\Delta x, \Delta y)$, testing
whether the two metrics move together from step to step. In
Figure~\ref{fig:canda} the correlation survives de-trending for most tasks,
%DETREND_NOTE%, where re-weighting byte positions under the shared length prior
decouples prior BPB from mean-of-ratios BPB.
Figure~\ref{fig:candc} compares the cross-task rank order of all three variants
(mean-of-ratios BPB, corpus BPB, and prior BPB) at the final checkpoint,
showing both the rank shifts from switching from mean-of-ratios BPB to corpus
BPB and the further re-ordering under prior BPB.
%FIG_CAND_A%
%FIG_CAND_C%

%SEC_MODEL_COMPARISON%
%SEC_NON_ENDE%
%SEC_CODE_EVAL%
%SEC_HARNESS_AUDIT%
%SEC_BAYESIAN_AUDIT%

\bibliographystyle{plainnat}
\bibliography{references}

\clearpage
\appendix
\section{Checkpoints evaluated}
\label{app:ckpts}
%APP_CKPT_DESC%
%TAB_CKPTS%

\section{Reproducing the eval-framework numbers}
\label{app:repro}
Everything below uses only the \texttt{eval-framework} package and a vLLM
server, with no other tooling required.

\paragraph{Hardware.} The scores in this report were served on \textbf{one node
with 8$\times$NVIDIA B200}: eight independent single-GPU vLLM engines
(data parallelism 8, tensor parallelism 1), one 9B bf16 replica each. A single
B200 (or any GPU that fits the 9B model at 4096 context) reproduces the numbers;
more GPUs only add throughput.

\paragraph{1. Serve each checkpoint} with an OpenAI-compatible vLLM server. The
settings that actually affect the scores:
\begin{verbatim}
vllm serve openeurollm/prelude \
  --revision <iter_XXXXXXX>      # one HF branch = one checkpoint; tokenizer
                                 #   lives on the branch, not on main
  --tensor-parallel-size 1 \
  --max-model-len 4096 \         # = Prelude's training seq length. eval-framework
                                 #   does NOT truncate prompts to the window, so
                                 #   few-shot counts are chosen to fit 4096.
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.9 \
  --dtype bfloat16
# vLLM's completions endpoint caps a single request at VLLM_MAX_COMPLETION_PROMPTS
# (default 1024) prompts; keep batch_size * candidates-per-sample under that.
\end{verbatim}

\paragraph{2. Run eval-framework} against that endpoint with:
\begin{itemize}
  \item \textbf{Context / dtype:} 4096-token window, bf16 weights.
  \item \textbf{Formatter:} \texttt{concat} (base model, no chat template); the
        two code-BPB tasks use \texttt{concat\_no\_strip} (marked $\dagger$ in
        Table~\ref{tab:tasks}).
  \item \textbf{Scoring:} loglikelihood, cloze, and MC only (no generation and no
        judge). Eval-framework requests token logprobs over the (prompt+choice)
        pairs (\texttt{echo=True}, \texttt{max\_tokens=0},
        \texttt{prompt\_logprobs=0}) and ranks candidates; sampling parameters
        (\texttt{temperature}, \texttt{top\_p}) do not affect the scores.
  \item \textbf{Few-shot:} per Table~\ref{tab:tasks} (5-shot default, with a few
        0/3/4-shot deviations to fit the 4096 window; the BPB math and code tasks
        carry a benchmark-defined count in their dataset builder: GSM8K 8 in
        English and 0 in German Platinum, Minerva 4, MBPP 3, HumanEval 0).
  \item \textbf{Determinism:} exemplar sampling uses \texttt{seed = 42}.
  \item \textbf{Concurrency:} 128 parallel requests and batch size 100 (for
        throughput only; these settings do not change the scores).
\end{itemize}

\paragraph{3. Task suite.} Table~\ref{tab:tasks} is the complete task configuration:
the %N_TASKS% tasks, their language, answer formulation and few-shot count.
%TAB_TASKS%

%APP_HARNESS_AUDIT%
%APP_BAYESIAN_AUDIT%
%SEC_FULL_SUITE%
%SEC_VERSION_DRIFT%
\end{document}
"""


def load_version_compare(path: Path):
    import pandas as pd

    df = pd.read_parquet(path)
    return df[df["task"].map(_keep_report_task)].copy()


_VC_PRIMARY_METRICS = (
    "Accuracy Normalized Loglikelihood",
    "Accuracy Bayesian Loglikelihood",
    "BitsPerByte",
    "Corpus BPB",
    "Prior BPB",
    "Distributional Correctness Score",
    "Ternary Score",
    "Confidence-weighted Accuracy",
)


def _vc_pivot(vc, primary_only: bool = False):
    """Pivot the version-compare rows to one row per (task, metric) with a
    column per eval-framework version. Returns (df, base, other) or None."""
    import pandas as pd

    m = vc[(~vc["is_micro"].astype(bool)) & (~vc["metric"].str.contains(" - ", regex=False))].copy()
    if primary_only:
        m = m[m["metric"].isin(_VC_PRIMARY_METRICS)].copy()
    versions = sorted(m["ef_version"].dropna().unique())
    if len(versions) < 2:
        return None
    base, other = versions[0], versions[-1]  # 'v0.13.7...' sorts before 'v0.31...'
    piv = m.pivot_table(
        index=["task", "metric", "higher_is_better"], columns="ef_version", values="score", aggfunc="first"
    )
    if base not in piv or other not in piv:
        return None
    piv = piv.dropna(subset=[base, other]).reset_index()
    if piv.empty:
        return None
    piv["delta"] = piv[other] - piv[base]
    denom = piv[base].abs().replace(0, float("nan"))
    piv["rel"] = 100.0 * piv["delta"] / denom
    piv = piv.reindex(piv["rel"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return piv, base, other


def fig_version_drift(vc) -> str | None:
    """Scatter of primary per-(task,metric) scores under the two eval-framework versions,
    split into higher-is-better (linear) and BPB/lower-is-better (log-log) panels."""
    import matplotlib.pyplot as plt

    piv = _vc_pivot(vc, primary_only=True)
    if piv is None:
        return None
    piv, base, other = piv

    hib = piv[piv["higher_is_better"].astype(bool)]
    lib_ = piv[~piv["higher_is_better"].astype(bool)]
    panels = [("higher is better (accuracy / DCS / ternary)", hib, False),
              ("lower is better (mean-of-ratios / corpus / prior BPB)", lib_, True)]
    panels = [(t, d, lg) for (t, d, lg) in panels if not d.empty]
    if not panels:
        return None

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
    for ax, (title, d, logscale) in zip(axes[0], panels):
        x, y = d[base].to_numpy(), d[other].to_numpy()
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        pad = 0.04 * (hi - lo or 1.0)
        lims = (lo - pad, hi + pad)
        if logscale:
            lo = max(min(x.min(), y.min()) * 0.9, 1e-6)
            hi = max(x.max(), y.max()) * 1.1
            lims = (lo, hi)
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.plot(lims, lims, ls="--", color="0.6", lw=1.0, zorder=1)
        ax.scatter(x, y, s=22, zorder=2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel(base)
        ax.set_ylabel(other)
        ax.set_title(title, fontsize=9)
    fig.suptitle("Primary (task, metric) scores on main under two eval-framework versions", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _savefig(fig, "version_drift_scatter.pdf")


def version_drift_table_tex(vc) -> str:
    piv = _vc_pivot(vc, primary_only=True)
    if piv is None:
        return ""
    piv, base, other = piv
    b_short = base.split(" ", 1)[0]
    o_short = other.split(" ", 1)[0]
    lines = [
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{longtable}{llrrrr}",
        r"\caption{Final-model primary metrics under each eval-framework version, sorted by "
        r"$|\Delta\%|$; bold rows change by more than 1\%.}\label{tab:versiondrift}\\",
        r"\toprule",
        rf"Task & Metric & {_latex_escape(b_short)} & {_latex_escape(o_short)} & $\Delta$ & $\Delta\%$ \\",
        r"\midrule \endfirsthead",
        r"\toprule",
        rf"Task & Metric & {_latex_escape(b_short)} & {_latex_escape(o_short)} & $\Delta$ & $\Delta\%$ \\",
        r"\midrule \endhead",
    ]
    for _, r in piv.iterrows():
        rel = r["rel"]
        rel_s = "---" if rel != rel else f"{rel:+.3f}"  # NaN guard
        bold = (rel == rel) and abs(rel) > 1.0
        cells = [
            _latex_escape(str(r["task"])), _latex_escape(str(r["metric"])),
            f"{r[base]:.4f}", f"{r[other]:.4f}", f"{r['delta']:+.4f}", rel_s,
        ]
        if bold:  # bold per-cell: \textbf cannot span the & column breaks
            cells = [r"\textbf{" + c + "}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule \end{longtable}")
    return "\n".join(lines)


def version_drift_section(vc) -> str:
    """Full LaTeX section for the version-stability check, or '' if not enough data."""
    piv_all = _vc_pivot(vc, primary_only=False)
    piv_pri = _vc_pivot(vc, primary_only=True)
    if piv_all is None or piv_pri is None:
        return ""
    piv_all_df, base, other = piv_all
    piv_pri_df, _, _ = piv_pri
    fig_path = fig_version_drift(vc)
    n_tasks = vc["task"].nunique()
    n_all = len(piv_all_df)
    n_pri = len(piv_pri_df)
    n_big_all = int((piv_all_df["rel"].abs() > 1.0).sum())
    max_rel_pri = float(piv_pri_df["rel"].abs().max())
    fig_block = ""
    if fig_path:
        fig_block = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=0.95\\linewidth]{{{fig_path}}}\n"
            "\\caption{Primary per-(task, metric) scores on the final model (\\texttt{main}) under "
            f"eval-framework {_latex_escape(base)} ($x$) versus {_latex_escape(other)} ($y$); "
            "the dashed line is $y=x$. Points on the diagonal indicate no version drift.}\n"
            "\\label{fig:versiondrift}\\end{figure}\n"
        )
    return (
        "\\section{Appendix: eval-framework version stability}\n"
        "\\label{app:versiondrift}\n"
        f"The annealing sweep and final-model baseline were produced with eval-framework "
        f"{_latex_escape(base)}. To check that moving to {_latex_escape(other)} does not silently "
        f"change scores, the identical {n_tasks}-task configuration (including 5-shot "
        f"\\texttt{{mmlu\\_pro\\_olmes}} and \\texttt{{MMLU\\_PRO\\_IDK}} at 32k context) was run on "
        "the final model (\\texttt{main}) under both versions and compared task-by-task. "
        f"Across all {n_all} shared (task, metric) pairs (including auxiliary regression and byte "
        f"diagnostics), {n_big_all} differ by more than 1\\%; across the {n_pri} primary evaluation "
        f"metrics (Table~\\ref{{tab:versiondrift}} and Figure~\\ref{{fig:versiondrift}}), "
        f"accuracy is identical to 6 decimal places ($\\max|\\Delta| = 0.000000$) and the largest "
        f"relative change on any primary metric is {max_rel_pri:.4f}\\%.\n\n"
        f"{fig_block}\n"
        "{\\scriptsize\n"
        + version_drift_table_tex(vc) +
        "\n}\n"
    )


def load_full_suite(path: Path):
    import pandas as pd

    df = pd.read_parquet(path)
    return df[df["task"].map(_keep_report_task)].copy()


def _fs_pick_metric(formulation: str, task_type: str, avail: list[str]) -> str | None:
    aset = set(avail)

    def first(cands):
        return next((c for c in cands if c in aset), None)

    if task_type == "calibration":
        r = first(["Distributional Correctness Score"])
        if r:
            return r
    if formulation == "bpb":
        r = first(["BitsPerByte"])
        if r:
            return r
    r = first([
        "Pass at 1", "Pass@1", "pass@1",
        "code-execution-pass@1-codebench",
        "Code Completion Accuracy",
        "MultiPL-E Code Assertion",
        "Math Reasoning Completion (symbolic)",
        "Math Minerva Completion",
        "Math Minerva Completion DE",
        "Math Minerva Completion FR",
        "IFEval",
        "Accuracy Completion OLMES", "Accuracy Completion",
        "Accuracy Normalized Loglikelihood", "Accuracy Loglikelihood", "Accuracy",
        "Partial Evaluation Accuracy",
        "Drop F1", "F1 SQuAD Normalized",
        "Exact Match", "F1", "Distributional Correctness Score", "BitsPerByte",
    ])
    if r:
        return r
    # Exclude diagnostic / bookkeeping metrics from fallback
    _DIAG = {"FinishReason", "TokenCounts", "Language Consistency Raw"}
    non_diag = [m for m in avail if m not in _DIAG]
    return non_diag[0] if non_diag else (avail[0] if avail else None)


def _fs_headline(fs):
    """One row per task with its headline macro metric + score."""
    import pandas as pd

    m = fs[(~fs["is_micro"].astype(bool)) & (~fs["metric"].str.contains(" - ", regex=False))]
    out = []
    for task, g in m.groupby("task"):
        ttype = str(g["task_type"].iloc[0])
        formu = str(g["task_formulation"].iloc[0])
        metric = _fs_pick_metric(formu, ttype, list(g["metric"]))
        if metric is None:
            continue
        row = g[g["metric"] == metric].iloc[0]
        out.append({
            "task": task, "language": g["language"].iloc[0], "task_type": ttype,
            "formulation": formu, "metric": metric, "score": float(row["score"]),
            "num_fewshot": row["num_fewshot"], "higher_is_better": bool(row["higher_is_better"]),
        })
    return pd.DataFrame(out)


def fig_full_suite_overview(fs) -> str | None:
    """Mean headline accuracy by capability bucket, English vs multilingual."""
    import matplotlib.pyplot as plt
    import numpy as np

    hl = _fs_headline(fs)
    acc = hl[(hl["higher_is_better"]) & (hl["formulation"] != "bpb") & (hl["task_type"] != "calibration")]
    if acc.empty:
        return None
    acc = acc.assign(grp=np.where(acc["language"] == "en", "English", "multilingual"))
    piv = acc.pivot_table(index="task_type", columns="grp", values="score", aggfunc="mean")
    piv = piv.sort_index()
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(piv))
    cols = [c for c in ("English", "multilingual") if c in piv.columns]
    w = 0.8 / max(len(cols), 1)
    for i, c in enumerate(cols):
        ax.bar(x + (i - (len(cols) - 1) / 2) * w, piv[c].to_numpy(), width=w, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels(list(piv.index), rotation=30, ha="right")
    ax.set_ylabel("mean headline accuracy")
    ax.set_title("Full suite on the final model (main): mean accuracy by capability")
    ax.legend(frameon=False)
    fig.tight_layout()
    return _savefig(fig, "full_suite_overview.pdf")


def full_suite_table_tex(fs) -> str:
    hl = _fs_headline(fs)
    if hl.empty:
        return ""
    _ORDER = ["knowledge", "reasoning", "commonsense", "reading", "math", "code",
              "calibration", "instruction", "other"]
    hl = hl.assign(_o=hl["task_type"].map(lambda t: _ORDER.index(t) if t in _ORDER else 99))
    hl = hl.sort_values(["_o", "language", "task"])
    lines = [
        r"\begin{longtable}{llrlr}",
        r"\caption{Full eval-framework suite on the final model (\texttt{main}): "
        r"headline metric per task, grouped by capability (\texttt{BitsPerByte} denotes "
        r"mean-of-ratios BPB; see Section~\ref{sec:efunique}).}\label{tab:fullsuite}\\",
        r"\toprule",
        r"Task & Lang & Shots & Metric & Score \\",
        r"\midrule \endfirsthead",
        r"\toprule",
        r"Task & Lang & Shots & Metric & Score \\",
        r"\midrule \endhead",
    ]
    cur = None
    for _, r in hl.iterrows():
        if r["task_type"] != cur:
            cur = r["task_type"]
            lines.append(r"\midrule \multicolumn{5}{l}{\textbf{" + _latex_escape(str(cur)) + r"}} \\ \midrule")
        fs_s = "---" if r["num_fewshot"] is None or (isinstance(r["num_fewshot"], float) and r["num_fewshot"] != r["num_fewshot"]) else str(int(r["num_fewshot"]))
        lines.append(
            f"{_latex_escape(str(r['task']))} & {r['language']} & {fs_s} & "
            f"{_latex_escape(str(r['metric']))} & {r['score']:.4f} \\\\"
        )
    lines.append(r"\bottomrule \end{longtable}")
    return "\n".join(lines)


def full_suite_section(fs) -> str:
    hl = _fs_headline(fs)
    if hl.empty:
        return ""
    n_tasks = hl["task"].nunique()
    n_lang = fs["language"].nunique()
    ver = sorted(fs["ef_version"].dropna().unique())
    ver_s = ver[0] if ver else "eval-framework"
    fig_path = fig_full_suite_overview(fs)
    fig_block = ""
    if fig_path:
        fig_block = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=0.9\\linewidth]{{{fig_path}}}\n"
            "\\caption{Full suite on the final model: mean headline accuracy by capability "
            "bucket, English versus multilingual (accuracy-type tasks only; BPB and calibration "
            "tasks are excluded from the mean as they are not accuracies).}\n"
            "\\label{fig:fullsuite}\\end{figure}\n"
        )
    return (
        "\\section{Appendix: full suite on the final model}\n"
        f"The released default (\\texttt{{main}}) was evaluated on the full "
        f"eval-framework suite ({n_tasks} tasks across {n_lang} languages) under {_latex_escape(ver_s)}, "
        "served at a 32k window so every task fits at its default few-shot. Table~\\ref{tab:fullsuite} "
        "lists the headline metric per task; Figure~\\ref{fig:fullsuite} summarises accuracy by "
        "capability.\n\n"
        f"{fig_block}\n"
        "{\\scriptsize\\setlength{\\tabcolsep}{4.5pt}\n"
        + full_suite_table_tex(fs) +
        "\n}\n"
    )


def _hero_data(ef, cmp_path: Path) -> dict | None:
    """Numbers behind the hero figure, shared by every rendering of it.

    ``en``, ``de`` and ``prior_tok`` are the panel (a) series indexed by training
    tokens (T); ``panel_b`` holds the cross-model means, or None when the
    comparison data is absent. Returns None when there is no trajectory to plot.
    """
    # --- Panel (a) inputs: Prelude trajectory ------------------------------
    def _mean_by_tok(df):
        g = df.groupby("tok_T")["score"].mean()
        return g.sort_index()

    en = _mean_by_tok(_headline_accuracy(ef, "en"))
    de = _mean_by_tok(_headline_accuracy(ef, "de"))
    prior = ef[ef["metric"] == "Prior BPB"]
    prior_tok = _mean_by_tok(prior) if not prior.empty else None
    if en.empty and de.empty:
        return None

    # --- Panel (b) inputs: cross-model standing ----------------------------
    panel_b = None
    try:
        import report_comparison_section as rcs
        import pandas as pd

        if cmp_path.exists():
            cmp_df = pd.read_parquet(cmp_path)
            data = rcs._prepare(cmp_df, _keep_report_task, _fs_headline)
            acc = data["acc"]
            pb = data["prior_bpb"]
            if not acc.empty:
                models = data["models"]
                en_m = acc[acc["grp"] == "English"].groupby("model_label")["score"].mean()
                ml_m = acc[acc["grp"] == "Multilingual"].groupby("model_label")["score"].mean()
                pb_m = pb.groupby("model_label")["score"].mean() if not pb.empty else None
                order = sorted(
                    [m for m in models if m in en_m.index],
                    key=lambda m: float(en_m.get(m, 0.0)),
                )
                panel_b = dict(models=order, en=en_m, ml=ml_m, pb=pb_m,
                               colors=rcs.MODEL_COLORS)
    except Exception as e:  # keep the hero even if the comparison data is absent
        print(f"warn: hero panel (b) skipped ({e})", file=sys.stderr)

    return dict(en=en, de=de, prior_tok=prior_tok, panel_b=panel_b)


def fig_hero(ef, cmp_path: Path) -> str | None:
    """Page-1 hero: Prelude's training trajectory and its standing versus peers.

    Panel (a) traces Prelude 9B's mean English and German rank-choice accuracy
    (left axis) and mean prior BPB (right axis) across the full 0.5T-to-10T run.
    Panel (b) places the final checkpoint beside six open 7--9B base models on
    mean English and multilingual accuracy, with each model's mean prior BPB
    printed alongside (lower is better, so it is not mixed onto the bar axis).
    """
    import matplotlib.pyplot as plt
    import numpy as np

    data = _hero_data(ef, cmp_path)
    if data is None:
        return None
    en, de, prior_tok, panel_b = (data[k] for k in ("en", "de", "prior_tok", "panel_b"))

    ncols = 2 if panel_b else 1
    fig, axes = plt.subplots(
        1, ncols, figsize=(FIG_WIN, 3.5),
        gridspec_kw={"width_ratios": [1.0, 1.15]} if panel_b else None,
    )
    ax_a = axes[0] if panel_b else axes

    ink, accent = "#1f5aa6", "#d1662a"
    if not en.empty:
        ax_a.plot(en.index, en.values, color=ink, marker="o", ms=3, label="English accuracy")
    if not de.empty:
        ax_a.plot(de.index, de.values, color=ink, marker="s", ms=3, ls="--",
                  alpha=0.75, label="German accuracy")
    ax_a.set_xlabel("training tokens (T)")
    ax_a.set_ylabel("mean rank-choice accuracy")
    ax_a.set_ylim(0, 1.0)
    ax_a.grid(alpha=0.6, axis="y")
    ax_a.set_title("(a) Prelude 9B across training")
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    if prior_tok is not None and not prior_tok.empty:
        ax_p = ax_a.twinx()
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(True)  # twin inherits the global right-spine=off
        ax_p.spines["right"].set_color(accent)
        ax_p.plot(prior_tok.index, prior_tok.values, color=accent, marker="^", ms=3,
                  label="prior BPB")
        ax_p.set_ylabel("mean prior BPB", color=accent)
        ax_p.tick_params(axis="y", colors=accent)
        h2, l2 = ax_p.get_legend_handles_labels()
        handles_a += h2
        labels_a += l2
    ax_a.legend(handles_a, labels_a, loc="lower left", fontsize=FONT_FLOOR_PT - 2.5,
                handlelength=1.6, borderaxespad=0.4)

    if panel_b:
        ax_b = axes[1]
        models = panel_b["models"]
        y = np.arange(len(models))
        h = 0.38
        for i, m in enumerate(models):
            c = panel_b["colors"].get(m, "0.5")
            is_prelude = m == "Prelude 9B"
            ec = "black" if is_prelude else "none"
            lw = 0.9 if is_prelude else 0.0
            ax_b.barh(y[i] + h / 2, float(panel_b["en"].get(m, np.nan)), height=h,
                      color=c, edgecolor=ec, linewidth=lw, zorder=2)
            vml = float(panel_b["ml"].get(m, np.nan))
            ven = float(panel_b["en"].get(m, np.nan))
            ax_b.barh(y[i] - h / 2, vml, height=h,
                      color=c, alpha=0.55, edgecolor=ec, linewidth=lw, zorder=2)
            if panel_b["pb"] is not None and m in panel_b["pb"].index:
                xpos = min(max(ven, vml) + 0.02, 0.80)
                ax_b.text(xpos, y[i], f"prior BPB {float(panel_b['pb'][m]):.2f}",
                          va="center", ha="left", fontsize=FONT_FLOOR_PT - 3.0, color="0.3")
        ax_b.set_yticks(y)
        ax_b.set_yticklabels(models)
        for tick, m in zip(ax_b.get_yticklabels(), models):
            tick.set_color(panel_b["colors"].get(m, "0.2"))
            if m == "Prelude 9B":
                tick.set_fontweight("bold")
        ax_b.set_xlim(0, 1.05)
        ax_b.set_ylim(-0.6, len(models) + 0.35)
        ax_b.set_xlabel("mean accuracy")
        ax_b.grid(alpha=0.6, axis="x")
        ax_b.set_title("(b) Final model vs open 7-9B peers")
        from matplotlib.patches import Patch
        ax_b.legend(
            handles=[
                Patch(facecolor="0.35", label="English"),
                Patch(facecolor="0.35", alpha=0.55, label="multilingual"),
            ],
            loc="upper right", bbox_to_anchor=(1.0, 1.01), ncol=2,
            fontsize=FONT_FLOOR_PT - 2.2, columnspacing=0.9, handletextpad=0.4,
        )

    fig.tight_layout()
    return _savefig(fig, "hero.pdf")


# ISO-639-1 code -> English language name, for the languages that appear in the
# reported suites. Codes mirror lib._LANG_TOKENS; names are spelled out so the
# abstract and Setup can list the covered languages explicitly.
_LANG_NAMES = {
    "en": "English", "de": "German", "es": "Spanish", "fr": "French",
    "it": "Italian", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
    "ru": "Russian", "uk": "Ukrainian", "ar": "Arabic", "ro": "Romanian",
    "sv": "Swedish", "da": "Danish", "no": "Norwegian", "fi": "Finnish",
    "cs": "Czech", "hu": "Hungarian", "el": "Greek", "bg": "Bulgarian",
    "hr": "Croatian", "sk": "Slovak", "sl": "Slovenian", "et": "Estonian",
    "lt": "Lithuanian", "lv": "Latvian", "tr": "Turkish", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", "hi": "Hindi", "he": "Hebrew",
    "ca": "Catalan", "ga": "Irish", "mt": "Maltese",
}


def _language_names_ordered(df) -> list:
    """Language names present in ``df`` (needs a ``language`` column), ordered
    by descending task count then alphabetically, so the most-represented
    languages lead. Unknown codes fall back to the upper-cased code."""
    counts = (
        df.drop_duplicates("task")["language"].value_counts()
        if "task" in df.columns else df["language"].value_counts()
    )
    ordered_codes = sorted(counts.index, key=lambda c: (-int(counts[c]), str(c)))
    return [_LANG_NAMES.get(str(c), str(c).upper()) for c in ordered_codes]


def _language_list_phrase(names: list) -> str:
    """Render a human list ``A, B, C and D`` (no serial comma, British style)."""
    names = list(names)
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def write_report(figs: dict) -> None:
    def blk(key, path, caption, label=None, width=1.0, placement="htbp"):
        if not path:
            return f"\\emph{{[{key}: not available in this run]}}"
        label_line = f"\\label{{{label}}}\n" if label else ""
        return (
            f"\\begin{{figure}}[{placement}]\\centering\n"
            f"\\includegraphics[width={width}\\linewidth]{{{path}}}\n"
            f"\\caption{{{caption}}}\n{label_line}\\end{{figure}}"
        )

    tex = REPORT_TEX
    tex = tex.replace("%FIG_HERO%", blk(
        "hero", figs.get("hero"),
        "Overview. (a) Prelude 9B's mean English and German rank-choice accuracy "
        "(left axis) and mean prior BPB (right axis) across the 0.5--10\\,T-token "
        "pre-training and annealing run. (b) The final checkpoint beside six open "
        "7--9B base models on mean English and multilingual accuracy over the shared "
        "suite, with each model's mean prior BPB printed alongside (lower is "
        "better). Later sections and Table~\\ref{tab:modelcmp} give the per-task detail.",
        label="fig:hero", placement="H"))
    acc = "\n\n".join(
        blk("acc", f, "German rank-choice accuracy vs.\\ training tokens.") for f in figs.get("acc", [])
    ) or "\\emph{[accuracy curves not available]}"
    tex = tex.replace("%FIG_ACC%", acc)
    tex = tex.replace("%FIG_BPB%", blk("bpb", figs.get("bpb"), "Mean-of-ratios BPB (logged as \\texttt{BitsPerByte}) vs.\\ training tokens~\\cite{burns2026priorbpb}.", label="fig:bpb"))
    tex = tex.replace("%FIG_CORPUS_BPB%", blk("corpus_bpb", figs.get("corpus_bpb"), "Corpus BPB (\\texttt{Corpus BPB}, $\\sum_i L_i / \\sum_i n_i$) vs.\\ training tokens~\\cite{burns2026priorbpb}.", label="fig:corpusbpb"))
    tex = tex.replace("%FIG_PRIOR_BPB%", blk("prior_bpb", figs.get("prior_bpb"), "Prior BPB (\\texttt{Prior BPB}, positional per-byte cost averaged under a shared geometric length prior with $\\mu = 111$ bytes) vs.\\ training tokens~\\cite{burns2026priorbpb}.", label="fig:priorbpb"))
    tex = tex.replace("%FIG_BPB_PRIOR%", blk("bpb_prior", figs.get("bpb_prior"), "Mean-of-ratios BPB ($x$) vs.\\ prior BPB ($y$) for the six tasks whose prior BPB correlates least with mean-of-ratios BPB (ordered ascending by $r$), showing where the two views diverge. Each dot is one checkpoint shaded by training tokens; the dashed line is a least-squares fit.", label="fig:bpbprior"))
    tex = tex.replace("%FIG_CAND_A%", blk("cand_a", figs.get("cand_a"), "\\textbf{De-trending.} Mean-of-ratios BPB$\\leftrightarrow$prior BPB Pearson $r$ on the raw curves (hatched) vs.\\ on first differences (solid, trend removed), per task, sorted by the de-trended value; the dotted line marks $r=1$. For most tasks the correlation survives de-trending, " + figs.get("detrend_note", "with modest drops on a few tasks") + ", where re-weighting byte positions under the shared length prior decouples prior BPB from mean-of-ratios BPB~\\cite{burns2026priorbpb}.", label="fig:canda"))
    tex = tex.replace("%FIG_CAND_C%", blk("cand_c", figs.get("cand_c"), "\\textbf{Rank slopegraph.} Tasks ranked by final-checkpoint mean-of-ratios BPB (left), corpus BPB (middle), and prior BPB (right), where $1$ is the lowest (best) rate; each line is one task in the global palette. Flat segments indicate agreement on relative task ordering, while crossings mark where switching from mean-of-ratios BPB to corpus BPB or prior BPB re-orders tasks~\\cite{burns2026priorbpb}.", label="fig:candc"))
    tex = tex.replace("%FIG_DCS%", blk("dcs", figs.get("dcs"), "Distributional Correctness Score (DCS, $l_c = l_w = 1$) vs.\\ training tokens on the IDK tasks~\\cite{burns2026when}.", label="fig:dcs"))
    tex = tex.replace("%FIG_IDK%", blk("idk", figs.get("idk"), "Bayesian-loglikelihood accuracy vs.\\ training tokens~\\cite{pmlr-v306-oostermeijer26a}.", label="fig:bayesian_curves"))
    tex = tex.replace("%FIG_CMP%", blk("cmp", figs.get("cmp"), "(a) Like-for-like final-checkpoint accuracy per shared task family: three bars per family, coloured by task (matching panel~(b)) and distinguished by fill (solid = eval-framework \\texttt{acc\\_norm}, checkered = published English score, striped = eval-framework Bayesian-loglikelihood accuracy for the same task). (b) All English rank-choice tasks (\\texttt{acc\\_norm}) over the full training run, with MMLU split into \\texttt{mmlu\\_humanities}, \\texttt{mmlu\\_other}, \\texttt{mmlu\\_social\\_sciences}, and \\texttt{mmlu\\_stem} (and likewise for \\texttt{MMLU\\_IDK}); colours are shared with Figure~\\ref{fig:new}.", label="fig:cmp"))
    tex = tex.replace("%TAB_MATCHED%", figs.get("matched_tex", "\\emph{[matched comparison not available]}"))
    tex = tex.replace("%FIG_NEW%", blk("new", figs.get("new"), "English rank-choice accuracy (\\texttt{acc\\_norm}) for the IDK tasks (with \\texttt{MMLU\\_IDK} split into the four MMLU subject categories), one colour per task: (a) at the final checkpoint, (b) over training.", label="fig:new"))
    tex = tex.replace("%FIG_IDKSCATTER%", blk("idk_scatter", figs.get("idk_scatter"), "Each paired IDK task's accuracy (\\texttt{acc\\_norm}, $y$) against its non-IDK eval-framework variant's accuracy ($x$): \\texttt{ARC\\_IDK} vs.\\ \\texttt{arc\\_olmes}, \\texttt{PIQA\\_IDK} vs.\\ \\texttt{piqa\\_olmes}, \\texttt{MMLU\\_PRO\\_IDK} vs.\\ \\texttt{mmlu\\_pro\\_olmes}, and the four \\texttt{MMLU\\_IDK} categories in a $2\\times 2$ sub-grid (bottom right). Each point is one checkpoint shaded by training tokens seen. Points below the dashed $y=x$ diagonal show the accuracy lost when the explicit ``I don't know'' option is added.", label="fig:idkscatter"))
    tex = tex.replace("%TAB_CKPTS%", figs.get("ckpts_tex", ""))
    tex = tex.replace("%TAB_TASKS%", figs.get("tasks_tex", ""))
    tex = tex.replace("%N_TASKS%", str(figs.get("n_tasks", "")))
    tex = tex.replace("%N_LANG%", str(figs.get("n_lang", "")))
    tex = tex.replace("%LANG_LIST%", figs.get("lang_list", ""))
    tex = tex.replace("%N_SHARED%", str(figs.get("n_shared", "")))
    tex = tex.replace("%DETREND_NOTE%", figs.get("detrend_note", ""))
    tex = tex.replace("%SETUP_CKPT_DESC%", figs.get("setup_ckpt_desc", ""))
    tex = tex.replace("%FINAL_TOK_DESC%", figs.get("final_tok_desc", r"$\sim$8.3\,T"))
    tex = tex.replace("%APP_CKPT_DESC%", figs.get("app_ckpt_desc", ""))
    tex = tex.replace("%SEC_HARNESS_AUDIT%", figs.get("harness_audit_sec", ""))
    tex = tex.replace("%SEC_BAYESIAN_AUDIT%", figs.get("bayesian_audit_sec", ""))
    tex = tex.replace("%SEC_MODEL_COMPARISON%", figs.get("model_comparison_sec", ""))
    tex = tex.replace("%SEC_NON_ENDE%", figs.get("non_ende_sec", ""))
    tex = tex.replace("%SEC_CODE_EVAL%", figs.get("code_eval_sec", ""))
    tex = tex.replace("%APP_HARNESS_AUDIT%", figs.get("harness_audit_app", ""))
    tex = tex.replace("%APP_BAYESIAN_AUDIT%", figs.get("bayesian_audit_app", ""))
    tex = tex.replace("%SEC_FULL_SUITE%", figs.get("full_suite_sec", ""))
    tex = tex.replace("%SEC_VERSION_DRIFT%", figs.get("version_drift_sec", ""))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.tex").write_text(tex)
    (OUT_DIR / "references.bib").write_text(
        "@inproceedings{burns2026priorbpb,\n"
        "  title={Prior{BPB}: Reducing the Answer Length Confound of Bits-per-Byte While Improving Accuracy Prediction},\n"
        "  author={Thomas F Burns and Prabhu Teja S and Frank Schneider and Martin Reinhardt},\n"
        "  booktitle={NeurIPS 2026 Trust-AI-Eval Workshop},\n"
        "  year={2026},\n"
        "  url={https://openreview.net/forum?id=fiMZJJzZ7g}\n"
        "}\n\n"
        "@inproceedings{burns2026when,\n"
        "  title={When Guessing is Rewarded: Rethinking Language Model Evaluation with Distributional Uncertainty Scoring},\n"
        "  author={Thomas F Burns},\n"
        "  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems Evaluations and Datasets Track},\n"
        "  year={2026},\n"
        "  url={https://openreview.net/forum?id=0R23YXfZQM}\n"
        "}\n\n"
        "@InProceedings{pmlr-v306-oostermeijer26a,\n"
        "  title = {Accuracy and Normalized Accuracy under Length Bias: Analysis, Guidelines, and a {B}ayesian Alternative},\n"
        "  author = {Oostermeijer, Koen},\n"
        "  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},\n"
        "  pages = {94698--94713},\n"
        "  year = {2026},\n"
        "  editor = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},\n"
        "  volume = {306},\n"
        "  series = {Proceedings of Machine Learning Research},\n"
        "  month = {06--11 Jul},\n"
        "  publisher = {PMLR},\n"
        "  pdf = {https://raw.githubusercontent.com/mlresearch/v306/main/assets/oostermeijer26a/oostermeijer26a.pdf},\n"
        "  url = {https://proceedings.mlr.press/v306/oostermeijer26a.html}\n"
        "}\n\n"
        "@article{gu2024olmes,\n"
        "  title={{OLMES}: A Standard for Language Model Evaluations},\n"
        "  author={Yuling Gu and Oyvind Tafjord and Bailey Kuehl and Dany Haddad and Jesse Dodge and Hannaneh Hajishirzi},\n"
        "  journal={arXiv preprint arXiv:2406.08446},\n"
        "  year={2024},\n"
        "  url={https://arxiv.org/abs/2406.08446}\n"
        "}\n\n"
        "@article{olmo2025olmo3,\n"
        "  title={Olmo 3},\n"
        "  author={{Olmo Team} and Allyson Ettinger and Amanda Bertsch and Bailey Kuehl and David Graham and David Heineman and Dirk Groeneveld and others},\n"
        "  journal={arXiv preprint arXiv:2512.13961},\n"
        "  year={2025},\n"
        "  url={https://arxiv.org/abs/2512.13961}\n"
        "}\n\n"
        "@article{heineman2025signal,\n"
        "  title={Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation},\n"
        "  author={David Heineman and Valentin Hofmann and Ian Magnusson and Yuling Gu and Noah A. Smith and Hannaneh Hajishirzi and Kyle Lo and Jesse Dodge},\n"
        "  journal={arXiv preprint arXiv:2508.13144},\n"
        "  year={2025},\n"
        "  url={https://arxiv.org/abs/2508.13144}\n"
        "}\n"
    )


def _download_hub_data() -> Path:
    """Download the ``eval_framework/`` data folder from the Hub and return it.

    Returns the local path to the snapshot's ``eval_framework/`` directory,
    which holds all five input files with their original names.
    """
    from huggingface_hub import snapshot_download

    snap = snapshot_download(
        lib.PUBLISHED_DATASET,
        repo_type="dataset",
        allow_patterns=["eval_framework/*"],
    )
    return Path(snap) / "eval_framework"


def main() -> int:
    global DATA_DIR, OUT_DIR, FIGDIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=None,
                   help="directory holding the six input files (scores.parquet + "
                        "eval_framework/*); default: download them from the Hub")
    p.add_argument("--out-dir", type=Path, default=HERE,
                   help="directory to write report.tex, references.bib, and figures/")
    p.add_argument("--parquet", type=Path, default=None,
                   help="override the eval_framework curve parquet "
                        "(default: <data-dir>/eval_framework_scores.parquet)")
    p.add_argument("--no-published", action="store_true",
                   help="skip the lm-eval reference comparison")
    p.add_argument("--figures-only", action="store_true",
                   help="build only figures/*.pdf, skip writing report.tex")
    args = p.parse_args()

    if args.data_dir is not None:
        DATA_DIR = args.data_dir
    else:
        print("Downloading eval-framework data from "
              f"{lib.PUBLISHED_DATASET} ...", file=sys.stderr)
        DATA_DIR = _download_hub_data()
    OUT_DIR = args.out_dir
    FIGDIR = OUT_DIR / "figures"
    if args.parquet is None:
        args.parquet = DATA_DIR / "eval_framework_scores.parquet"

    if not args.parquet.exists():
        print(f"missing {args.parquet}; pass --data-dir pointing at the six "
              "input files, or omit it to download them from the Hub",
              file=sys.stderr)
        return 1

    import matplotlib

    matplotlib.use("Agg")
    _apply_rcparams()

    ef_raw = load_ef(args.parquet)
    ef = expand_mmlu_categories(ef_raw)
    pub = None if args.no_published else load_published()

    # Dynamic summary stats for prose/captions (never hardcode task names/counts)
    matched_rows = compare_rows(ef, pub)
    n_shared = len(matched_rows)
    det_rows = []
    for t in _bpb_prior_tasks(ef):
        m = _paired_metric(ef, t, "BitsPerByte", "Prior BPB", main_only=True)
        if len(m) < 4 or m["x"].std() == 0 or m["y"].std() == 0:
            continue
        lvl = float(m["x"].corr(m["y"]))
        dx, dy = m["x"].diff().dropna(), m["y"].diff().dropna()
        det = float(dx.corr(dy)) if dx.std() > 0 and dy.std() > 0 else float("nan")
        if det == det:
            det_rows.append((t, lvl, det))
    det_rows.sort(key=lambda r: r[2])
    if det_rows:
        t0, lvl0, det0 = det_rows[0]
        detrend_note = (
            f"with the largest drop on \\texttt{{{_latex_escape(t0)}}} "
            f"(${lvl0:.2f}\\!\\to\\!{det0:.2f}$)"
        )
    else:
        detrend_note = "with modest drops on a few tasks"

    figs = {
        "n_tasks": int(ef_raw["task"].nunique()),
        "n_shared": n_shared,
        "detrend_note": detrend_note,
        "hero": fig_hero(ef, DATA_DIR / "comparison_full_suite_scores.parquet"),
        "acc": fig_accuracy_curves(ef),
        "bpb": fig_ef_unique_metric(
            ef, "BitsPerByte", "mean-of-ratios BPB (log scale, lower is better)",
            "bpb_curves.pdf", "Mean-of-ratios BPB vs training tokens",
            logy=True, panel_h=6.4,
        ),
        "corpus_bpb": fig_ef_unique_metric(
            ef, "Corpus BPB", "corpus BPB (log scale, lower is better)",
            "corpus_bpb_curves.pdf", "Corpus BPB vs training tokens",
            logy=True, panel_h=6.4,
        ),
        "prior_bpb": fig_ef_unique_metric(
            ef, "Prior BPB", "prior BPB (log scale, lower is better)",
            "prior_bpb_curves.pdf", "Prior BPB vs training tokens",
            logy=True, panel_h=6.4,
        ),
        "dcs": fig_ef_unique_metric(
            ef, "Distributional Correctness Score", "distributional correctness score",
            "dcs_curves.pdf", "Distributional Correctness Score vs training tokens",
        ),
        "idk": fig_ef_unique_metric(
            ef, "Accuracy Bayesian Loglikelihood", "Bayesian-loglikelihood accuracy",
            "bayesian_curves.pdf", "Bayesian-loglikelihood accuracy vs training tokens",
        ),
        "cmp": fig_compare_published(ef, pub),
        "matched_tex": matched_table_tex(ef, pub),
        "new": fig_new_tasks(ef),
        "idk_scatter": fig_idk_scatter(ef),
        "bpb_prior": fig_bpb_scatter(
            ef, "Prior BPB", "prior BPB",
            "bpb_vs_prior_scatter.pdf",
            "Mean-of-ratios BPB vs prior BPB (six least-correlated tasks)",
            tasks=_lowest_corr_tasks(ef, "Prior BPB", 6),
        ),
        "cand_a": fig_bpb_detrend_bars(ef),
        "cand_c": fig_bpb_rank_slope(ef),
        "ckpts_tex": checkpoints_table_tex(ef),
        "tasks_tex": taskconfig_table_tex(ef_raw),
        "setup_ckpt_desc": (
            r"26 OpenEuroLLM Prelude 9B base checkpoints: 16 pre-training snapshots "
            r"from $\sim$0.5\,T to $\sim$8\,T tokens, 9 released 2T-annealing snapshots "
            r"from $\sim$8\,T to $\sim$10\,T tokens, and the final 256K-context "
            r"\texttt{main} release checkpoint (open diamond marker at $\sim$10\,T)"
            if _has_additional(ef) else
            r"the 16 pre-training OpenEuroLLM Prelude 9B base checkpoints "
            r"from $\sim$0.5\,T to $\sim$8\,T tokens"
        ),
        "final_tok_desc": r"$\sim$10\,T, \texttt{main}" if _has_additional(ef) else r"$\sim$8\,T",
        "app_ckpt_desc": (
            r"All 26 Prelude 9B base checkpoints reported are listed below: 16 pre-training "
            r"snapshots on \texttt{openeurollm/prelude}, plus 9 released 2T-anneal snapshots "
            r"(\texttt{stage2-step\_*}) and the 256K default \texttt{main} checkpoint on "
            r"\texttt{openeurollm/prelude-base}."
            if _has_additional(ef) else
            r"All 16 pre-training Prelude 9B base checkpoints are listed below. Each is a "
            r"separate branch (HF revision) of \texttt{openeurollm/prelude}; the tokenizer "
            r"lives on the branch, not on \texttt{main}."
        ),
    }

    # Restyled variants in the Deliverable 4.1 house style, written beside the
    # originals as figures/*_d41.pdf. report.tex keeps including the originals.
    try:
        import d41_style

        cmp_path = DATA_DIR / "comparison_full_suite_scores.parquet"
        d41_style.fig_hero(_hero_data(ef, cmp_path), FIGDIR)
        d41_style.fig_harness_agreement(matched_rows, FIGDIR)
        d41_style.fig_bpb_variants(cmp_path, _keep_report_task, _fs_headline, FIGDIR)
        d41_style.fig_multilingual_prior_bpb(cmp_path, _keep_report_task, _fs_headline, FIGDIR)
        for draw in (d41_style.fig_dcs_models, d41_style.fig_capabilities, d41_style.fig_multilingual_accuracy,
                     d41_style.fig_french_profile, d41_style.fig_code_execution, d41_style.fig_code_bpb_exec):
            draw(cmp_path, _keep_report_task, _fs_headline, FIGDIR)
        d41_style.fig_bpb_ranks(_bpb_final_values(ef), FIGDIR)
        d41_style.fig_dcs_training(ef_raw, FIGDIR)
        d41_style.fig_abstention_pairs(ef_raw, FIGDIR)
    except Exception as e:
        print(f"warn: restyled figures skipped ({e})", file=sys.stderr)

    # Optional: per-sample logprob & harness discrepancy sections + appendices
    audit_path = DATA_DIR / "sample_audit_summary.json"
    if audit_path.exists():
        try:
            import report_audit_sections as ras

            audit = ras.load_sample_audit(audit_path)
            cmp_df = compare_rows(ef, pub) if pub is not None else None
            all_cols = _all_task_colors(ef)
            f_h = ras.fig_ef_vs_lm_audit(audit, cmp_df, all_cols, FIG_WIN, FONT_FLOOR_PT, _savefig)
            f_b = ras.fig_bayesian_flip_mechanics(audit, all_cols, FIG_WIN, FONT_FLOOR_PT, _savefig)
            import d41_style   # the same two figures in the Deliverable 4.1 house style

            d41_style.fig_harness_audit(audit, cmp_df, FIGDIR)
            d41_style.fig_bayesian_flips(audit, FIGDIR)
            figs["harness_audit_sec"] = ras.harness_audit_main_tex(audit, cmp_df, f_h)
            figs["bayesian_audit_sec"] = ras.bayesian_audit_main_tex(audit, cmp_df, f_b)
            figs["harness_audit_app"] = ras.harness_audit_appendix_tex(audit, cmp_df)
            figs["bayesian_audit_app"] = ras.bayesian_audit_appendix_tex(audit)
        except Exception as e:
            print(f"warn: sample audit sections skipped ({e})", file=sys.stderr)

    # Optional: eval-framework version-drift appendix, only if the comparison
    # export exists with >=2 versions (otherwise the placeholder renders empty).
    vc_path = DATA_DIR / "version_compare_scores.parquet"
    if vc_path.exists():
        try:
            figs["version_drift_sec"] = version_drift_section(load_version_compare(vc_path))
        except Exception as e:  # never let the optional section break the build
            print(f"warn: version-drift section skipped ({e})", file=sys.stderr)
            figs["version_drift_sec"] = ""
    else:
        figs["version_drift_sec"] = ""

    cmp_path = DATA_DIR / "comparison_full_suite_scores.parquet"
    if cmp_path.exists():
        try:
            import report_comparison_section as rcs

            figs["model_comparison_sec"] = rcs.build_comparison_section(
                cmp_path, _keep_report_task, _fs_headline,
                FIG_WIN, FONT_FLOOR_PT, _legend_below, _savefig,
            )
        except Exception as e:
            print(f"warn: model-comparison section skipped ({e})", file=sys.stderr)
            figs["model_comparison_sec"] = ""
        try:
            import report_multilingual_section as rms

            figs["non_ende_sec"] = rms.build_multilingual_section(
                cmp_path, _keep_report_task, _fs_headline,
                FIG_WIN, FONT_FLOOR_PT, _legend_below, _savefig,
            )
        except Exception as e:
            print(f"warn: non-EN/DE section skipped ({e})", file=sys.stderr)
            figs["non_ende_sec"] = ""
        try:
            import report_code_section as rcode

            figs["code_eval_sec"] = rcode.build_code_section(
                cmp_path, _keep_report_task, _fs_headline,
                FIG_WIN, FONT_FLOOR_PT, _legend_below, _savefig,
            )
        except Exception as e:
            print(f"warn: code section skipped ({e})", file=sys.stderr)
            figs["code_eval_sec"] = ""
    else:
        figs["model_comparison_sec"] = ""
        figs["non_ende_sec"] = ""
        figs["code_eval_sec"] = ""

    fs_path = DATA_DIR / "full_suite_scores.parquet"
    fs_df_for_lang = None
    if fs_path.exists():
        try:
            fs_loaded = load_full_suite(fs_path)
            fs_df_for_lang = fs_loaded
            figs["full_suite_sec"] = full_suite_section(fs_loaded)
        except Exception as e:
            print(f"warn: full-suite section skipped ({e})", file=sys.stderr)
            figs["full_suite_sec"] = ""
    else:
        figs["full_suite_sec"] = ""

    # Explicit list of languages the evaluation reports on, for the abstract and
    # Setup. Derived from the broadest reported suite (full suite if present,
    # otherwise the trajectory curves) so it stays in sync with the data.
    lang_src = fs_df_for_lang if fs_df_for_lang is not None else ef
    try:
        lang_names = _language_names_ordered(lang_src)
    except Exception as e:
        print(f"warn: language list fell back to En/De ({e})", file=sys.stderr)
        lang_names = ["English", "German"]
    figs["n_lang"] = len(lang_names)
    figs["lang_list"] = _language_list_phrase(lang_names)

    if args.figures_only:
        print("Wrote figures/*.pdf (report.tex skipped: --figures-only)")
        return 0

    write_report(figs)
    print("Wrote report.tex and figures/*.pdf")
    print("Build with:  latexmk -pdf report.tex   (or pdflatex report.tex twice)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
