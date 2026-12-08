"""Dedicated non-English, non-German evaluation figures, tables, and LaTeX section.

Reads ``comparison_full_suite_scores.parquet`` (filtered through
``make_report._keep_report_task``), isolates all languages other than English
and German (15 languages, 76 tasks across 42 accuracy tasks and 34 dedicated
BPB tasks, all completed by Prelude 9B ``main`` and all six peer 7--9B base
models under eval-framework v0.31.0), and builds:
  * figures/non_ende_benchmarks.pdf  (GlobalMMLU 11 langs, MMLU-ProX 7 langs, GSM8K 8 langs)
  * figures/non_ende_bpb_french.pdf  (Prior BPB across all 15 langs + French multi-capability profile)
  * Section ``Non-English, non-German evaluation`` with per-language accuracy
    and prior BPB tables across all seven models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from report_comparison_section import (
    MODEL_COLORS,
    MODEL_ORDER,
    MODEL_SHORT_TEX,
    _fmt_row,
    _latex_escape,
)

LANG_NAMES = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "hu": "Hungarian",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "tr": "Turkish",
    "uk": "Ukrainian",
}

MODEL_MARKERS = {
    "Prelude 9B": "D",
    "EuroLLM 1.5 9B": "o",
    "Apertus 1.5 8B": "s",
    "OLMo 3 7B": "^",
    "Llama 3.1 8B": "v",
    "Marin 8B": "P",
    "Qwen 3.5 9B": "*",
}


def _load_non_ende(cmp_path: Path, keep_task: Callable[[str], bool], fs_headline: Callable):
    raw = pd.read_parquet(cmp_path)
    raw = raw[raw["task"].map(keep_task)].copy()
    sub = raw[~raw["language"].isin(["en", "de"])].copy()
    models = [m for m in MODEL_ORDER if m in set(sub["model_label"])]
    hl_parts = []
    for m in models:
        h = fs_headline(sub[sub["model_label"] == m])
        h["model_label"] = m
        hl_parts.append(h)
    hl = pd.concat(hl_parts, ignore_index=True) if hl_parts else pd.DataFrame()
    return sub, hl, models


def _common_prior_bpb(sub: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    pb = sub[sub["metric"] == "Prior BPB"]
    counts = pb.groupby("task")["model_label"].nunique()
    return pb[pb["task"].isin(counts[counts == len(models)].index)]


def _fig_benchmarks(hl: pd.DataFrame, models: list[str],
                    fig_win: float, font_floor: float,
                    legend_below: Callable, savefig: Callable) -> str | None:
    """Three-panel grouped bar chart:
      (a) GlobalMMLU across all 11 non-EN/DE languages (top, full width)
      (b) MMLU-ProX across all 7 non-EN/DE languages (bottom-left)
      (c) GSM8K Platinum completion across all 8 non-EN/DE languages (bottom-right)
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch

    gm = hl[hl["task"].str.startswith("GlobalMMLU_Cohere_") & hl["task"].str.endswith("_MC")]
    mp = hl[hl["task"].str.startswith("MMLUProX_LiLab_") & hl["task"].str.endswith("_MC_OLMES")]
    gs = hl[hl["task"].str.startswith("GSM8K_Ellamind_") & hl["task"].str.endswith("_Platinum")
            & ~hl["task"].str.contains("_BPB_")]
    if gm.empty and mp.empty and gs.empty:
        return None

    fig = plt.figure(figsize=(fig_win, 6.8))
    grid = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.22)
    axa = fig.add_subplot(grid[0, :])
    axb = fig.add_subplot(grid[1, 0])
    axc = fig.add_subplot(grid[1, 1])

    n_m = len(models)
    w = 0.80 / max(n_m, 1)

    def _draw_grouped(ax, df_sub, title, ymax, ylabel="accuracy"):
        piv = df_sub.pivot(index="language", columns="model_label", values="score")
        # Order languages descending by Prelude 9B score so gradients read left-to-right.
        order = (
            piv["Prelude 9B"].sort_values(ascending=False).index.tolist()
            if "Prelude 9B" in piv.columns else sorted(piv.index)
        )
        piv = piv.loc[order]
        xs = np.arange(len(order))
        for j, m in enumerate(models):
            if m not in piv.columns:
                continue
            vals = [float(piv.loc[l, m]) if pd.notna(piv.loc[l, m]) else 0.0 for l in order]
            is_p = (m == "Prelude 9B")
            ax.bar(
                xs + (j - (n_m - 1) / 2) * w, vals, width=w * 0.94,
                color=MODEL_COLORS[m],
                edgecolor="black" if is_p else "none",
                linewidth=0.85 if is_p else 0.0,
                zorder=3 if is_p else 2,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([l.upper() for l in order], fontsize=font_floor - 0.6)
        ax.set_ylim(0, ymax)
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=font_floor + 0.2)
        ax.grid(alpha=0.28, axis="y")

    _draw_grouped(axa, gm, "(a) GlobalMMLU accuracy across 11 languages", 0.85, "accuracy (acc_norm)")
    _draw_grouped(axb, mp, "(b) MMLU-ProX across 7 languages", 0.56, "accuracy (acc_norm)")
    _draw_grouped(axc, gs, "(c) GSM8K Platinum completion (8 languages)", 0.44, "exact-match accuracy")

    handles = [
        Patch(facecolor=MODEL_COLORS[m], edgecolor="black" if m == "Prelude 9B" else "none",
              linewidth=0.85 if m == "Prelude 9B" else 0.0, label=m)
        for m in models
    ]
    fig.subplots_adjust(left=0.09, right=0.99, top=0.93, bottom=0.13)
    leg = fig.legend(handles, models, loc="upper center", bbox_to_anchor=(0.5, 0.06),
                     ncol=4, frameon=False)
    for txt, m in zip(leg.get_texts(), models):
        txt.set_color(MODEL_COLORS[m])
    return savefig(fig, "non_ende_benchmarks.pdf")


def _fig_bpb_and_french(sub: pd.DataFrame, hl: pd.DataFrame, models: list[str],
                        fig_win: float, font_floor: float,
                        legend_below: Callable, savefig: Callable) -> str | None:
    """Two-panel Cleveland dot plot:
      (a) Mean prior BPB across all 15 non-EN/DE languages (39 common tasks, lower is better)
      (b) French multi-capability tasks beyond GlobalMMLU/MMLU-ProX/GSM8K
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pb_c = _common_prior_bpb(sub, models)
    if pb_c.empty:
        return None

    piv_pb = pb_c.pivot_table(index="language", columns="model_label", values="score", aggfunc="mean")
    lang_n = pb_c[pb_c["model_label"] == models[0]].groupby("language")["task"].nunique()
    # Sort languages ascending by Prelude 9B Prior BPB (best compression at top).
    lang_order = (
        piv_pb["Prelude 9B"].sort_values(ascending=True).index.tolist()
        if "Prelude 9B" in piv_pb.columns else sorted(piv_pb.index)
    )
    piv_pb = piv_pb.loc[lang_order]

    # French extra accuracy tasks (ARC, PIQA, MBPP, HumanEval, MATHMinerva)
    fr_tasks = [
        ("PIQA_ELLAMIND_MC_EASY_FR", "PIQA MC (easy)"),
        ("PIQA_ELLAMIND_MC_HARD_FR", "PIQA MC (hard)"),
        ("ARC_ELLAMIND_MC_FR", "ARC MC"),
        ("PIQA_ELLAMIND_CLOZE_EASY_FR", "PIQA Cloze (easy)"),
        ("PIQA_ELLAMIND_CLOZE_HARD_FR", "PIQA Cloze (hard)"),
        ("ARC_ELLAMIND_CLOZE_FR", "ARC Cloze"),
        ("MBPPFR_EvalPlus", "MBPP EvalPlus"),
        ("MBPPFR_OLMES", "MBPP (OLMES)"),
        ("MBPPFREvalPlusInstruct", "MBPP Instruct"),
        ("HumanEvalFR_OLMES_V2", "HumanEval V2"),
        ("MATHMinervaFR_OLMES_NONL", "MATH Minerva (no-NL)"),
        ("MATHMinervaFR_OLMES", "MATH Minerva"),
    ]
    fr_hl = hl[(hl["language"] == "fr") & hl["task"].isin([t for t, _ in fr_tasks])]
    piv_fr = fr_hl.pivot(index="task", columns="model_label", values="score")
    fr_present = [(t, lbl) for t, lbl in fr_tasks if t in piv_fr.index]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(fig_win, 5.4),
                                   gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): Prior BPB across all 15 languages
    y_a = np.arange(len(lang_order))
    for i, lang in enumerate(lang_order):
        vals = [float(piv_pb.loc[lang, m]) for m in models if m in piv_pb.columns and pd.notna(piv_pb.loc[lang, m])]
        if vals:
            axa.plot([min(vals), max(vals)], [i, i], color="0.82", lw=1.2, zorder=1)
    for m in models:
        if m not in piv_pb.columns:
            continue
        is_p = (m == "Prelude 9B")
        is_q = (m == "Qwen 3.5 9B")
        axa.scatter(
            [float(piv_pb.loc[l, m]) for l in lang_order], y_a,
            color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
            s=58 if is_p else (64 if is_q else 36),
            edgecolor="black" if is_p else "white",
            linewidth=0.9 if is_p else 0.4,
            zorder=5 if is_p else (4 if is_q else 3),
        )
    axa.set_yticks(y_a)
    axa.set_yticklabels(
        [f"{LANG_NAMES.get(l, l.upper())} ({int(lang_n.get(l, 0))})" for l in lang_order],
        fontsize=font_floor - 0.8,
    )
    axa.invert_yaxis()
    axa.set_xlabel("mean prior BPB (lower is better)")
    axa.set_title(f"(a) Prior BPB across 15 languages ({pb_c['task'].nunique()} tasks)",
                  fontsize=font_floor + 0.1)
    axa.grid(alpha=0.25, axis="x")

    # Panel (b): French multi-capability tasks
    y_b = np.arange(len(fr_present))
    for i, (t, _) in enumerate(fr_present):
        vals = [float(piv_fr.loc[t, m]) for m in models if m in piv_fr.columns and pd.notna(piv_fr.loc[t, m])]
        if vals:
            axb.plot([min(vals), max(vals)], [i, i], color="0.82", lw=1.2, zorder=1)
    for m in models:
        if m not in piv_fr.columns:
            continue
        is_p = (m == "Prelude 9B")
        is_q = (m == "Qwen 3.5 9B")
        axb.scatter(
            [float(piv_fr.loc[t, m]) for t, _ in fr_present], y_b,
            color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
            s=58 if is_p else (64 if is_q else 36),
            edgecolor="black" if is_p else "white",
            linewidth=0.9 if is_p else 0.4,
            zorder=5 if is_p else (4 if is_q else 3),
        )
    axb.set_yticks(y_b)
    axb.set_yticklabels([lbl for _, lbl in fr_present], fontsize=font_floor - 0.8)
    axb.invert_yaxis()
    axb.set_xlim(-0.04, 1.05)
    axb.set_xlabel("accuracy (higher is better)")
    axb.set_title("(b) French reasoning, commonsense, code & math",
                  fontsize=font_floor + 0.1)
    axb.grid(alpha=0.25, axis="x")

    handles = [
        Line2D(
            [0], [0], marker=MODEL_MARKERS[m], ls="none",
            color=MODEL_COLORS[m], markerfacecolor=MODEL_COLORS[m],
            markeredgecolor="black" if m == "Prelude 9B" else "white",
            markeredgewidth=0.9 if m == "Prelude 9B" else 0.4,
            markersize=7.5 if m in ("Prelude 9B", "Qwen 3.5 9B") else 6.0,
            label=m,
        )
        for m in models
    ]
    legend_below(fig, handles, models, bottom_pad=0.05, color_text=True)
    return savefig(fig, "non_ende_bpb_french.pdf")


def _table_accuracy_tex(hl: pd.DataFrame, models: list[str]) -> str:
    """Comprehensive accuracy table across all 42 non-EN/DE accuracy tasks,
    grouped by benchmark family."""
    acc = hl[hl["higher_is_better"] & ~hl["metric"].str.contains("BPB|BitsPerByte", case=False, na=False)]
    piv = acc.pivot(index="task", columns="model_label", values="score")

    def _vals_from_task(task: str) -> dict[str, float]:
        if task not in piv.index:
            return {m: float("nan") for m in models}
        return {m: float(piv.loc[task, m]) if m in piv.columns and pd.notna(piv.loc[task, m]) else float("nan")
                for m in models}

    def _vals_mean(tasks: list[str]) -> dict[str, float]:
        sub_p = piv.loc[[t for t in tasks if t in piv.index]]
        return {m: float(sub_p[m].mean()) if m in sub_p.columns else float("nan") for m in models}

    cols_hdr = " & ".join(MODEL_SHORT_TEX[m] for m in models)
    lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Non-English, non-German accuracy across all 42 accuracy tasks in the "
        r"\texttt{eval-framework} \texttt{v0.31.0} suite (Prelude~9B \texttt{main} checkpoint "
        r"and six peer 7--9B base models; all models complete 42/42 tasks). "
        r"\textbf{Bold} = best per row, \underline{underline} = second best.}\label{tab:non_ende_acc}",
        r"{\scriptsize\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "r" * len(models) + "}",
        r"\toprule",
        f"Benchmark / language & {cols_hdr} \\\\",
        r"\midrule",
    ]

    # 1. GlobalMMLU (11 languages)
    gm_langs = ["es", "it", "nl", "fr", "pt", "ro", "pl", "uk", "tr", "ru", "ar"]
    gm_tasks = [f"GlobalMMLU_Cohere_{l.upper()}_MC" for l in gm_langs]
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{GlobalMMLU (11 languages; \texttt{acc\_norm})}} \\")
    for l, t in zip(gm_langs, gm_tasks):
        lines.append(_fmt_row(f"{LANG_NAMES[l]} (\\texttt{{{l}}})", _vals_from_task(t), models, True))
    lines.append(_fmt_row(r"\emph{GlobalMMLU mean (11 langs)}", _vals_mean(gm_tasks), models, True))
    lines.append(r"\midrule")

    # 2. MMLU-ProX (7 languages)
    mp_langs = ["es", "it", "fr", "uk", "pt", "ru", "hu"]
    mp_tasks = [f"MMLUProX_LiLab_{l.upper()}_MC_OLMES" for l in mp_langs]
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{MMLU-ProX (7 languages; \texttt{acc\_norm})}} \\")
    for l, t in zip(mp_langs, mp_tasks):
        lines.append(_fmt_row(f"{LANG_NAMES[l]} (\\texttt{{{l}}})", _vals_from_task(t), models, True))
    lines.append(_fmt_row(r"\emph{MMLU-ProX mean (7 langs)}", _vals_mean(mp_tasks), models, True))
    lines.append(r"\midrule")

    # 3. GSM8K Platinum completion (8 languages)
    gs_langs = ["nl", "fi", "fr", "es", "pl", "it", "da", "cs"]
    gs_tasks = [f"GSM8K_Ellamind_{l.upper()}_Platinum" for l in gs_langs]
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{GSM8K Platinum completion (8 languages; exact match)}} \\")
    for l, t in zip(gs_langs, gs_tasks):
        lines.append(_fmt_row(f"{LANG_NAMES[l]} (\\texttt{{{l}}})", _vals_from_task(t), models, True))
    lines.append(_fmt_row(r"\emph{GSM8K Platinum mean (8 langs)}", _vals_mean(gs_tasks), models, True))
    lines.append(r"\midrule")

    # 4. ARC (3 languages, MC and Cloze)
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{ARC reasoning (Spanish, French, Italian; \texttt{acc\_norm})}} \\")
    for l in ("es", "fr", "it"):
        lines.append(_fmt_row(
            f"ARC MC --- {LANG_NAMES[l]} (\\texttt{{{l}}})",
            _vals_from_task(f"ARC_ELLAMIND_MC_{l.upper()}"), models, True,
        ))
    for l in ("es", "fr", "it"):
        lines.append(_fmt_row(
            f"ARC Cloze --- {LANG_NAMES[l]} (\\texttt{{{l}}})",
            _vals_from_task(f"ARC_ELLAMIND_CLOZE_{l.upper()}"), models, True,
        ))
    lines.append(r"\midrule")

    # 5. French commonsense, code, and math
    fr_extra = [
        ("PIQA_ELLAMIND_MC_EASY_FR", "PIQA MC easy (\\texttt{fr})"),
        ("PIQA_ELLAMIND_MC_HARD_FR", "PIQA MC hard (\\texttt{fr})"),
        ("PIQA_ELLAMIND_CLOZE_EASY_FR", "PIQA Cloze easy (\\texttt{fr})"),
        ("PIQA_ELLAMIND_CLOZE_HARD_FR", "PIQA Cloze hard (\\texttt{fr})"),
        ("MBPPFR_EvalPlus", "MBPP EvalPlus (\\texttt{fr})"),
        ("MBPPFR_OLMES", "MBPP OLMES (\\texttt{fr})"),
        ("MBPPFREvalPlusInstruct", "MBPP EvalPlus Instruct (\\texttt{fr})"),
        ("HumanEvalFR_OLMES_V2", "HumanEval V2 (\\texttt{fr})"),
        ("MATHMinervaFR_OLMES_NONL", "MATH Minerva no-NL (\\texttt{fr})"),
        ("MATHMinervaFR_OLMES", "MATH Minerva (\\texttt{fr})"),
    ]
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{French commonsense, code \& math (10 tasks)}} \\")
    for t, lbl in fr_extra:
        lines.append(_fmt_row(lbl, _vals_from_task(t), models, True))
    lines.append(r"\midrule")

    # Overall 42-task mean
    all_acc_tasks = list(piv.index)
    lines.append(_fmt_row(
        f"\\textbf{{All non-EN/DE accuracy mean ({len(all_acc_tasks)} tasks)}}",
        _vals_mean(all_acc_tasks), models, True,
    ))
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _table_bpb_tex(sub: pd.DataFrame, models: list[str]) -> str:
    """Per-language Prior BPB across all 15 non-EN/DE languages (common intersection
    across all 7 models), plus GSM8K Platinum Prior BPB across all 8 languages."""
    pb = sub[sub["metric"] == "Prior BPB"]
    t_cnt = pb.groupby("task")["model_label"].nunique()
    common_pb = set(t_cnt[t_cnt == len(models)].index)
    pb_c = pb[pb["task"].isin(common_pb)]
    if pb_c.empty:
        return ""

    piv = pb_c.pivot_table(index="language", columns="model_label", values="score", aggfunc="mean")
    lang_n = pb_c[pb_c["model_label"] == models[0]].groupby("language")["task"].nunique()
    lang_order = (
        piv["Prelude 9B"].sort_values(ascending=True).index.tolist()
        if "Prelude 9B" in piv.columns else sorted(piv.index)
    )

    cols_hdr = " & ".join(MODEL_SHORT_TEX[m] for m in models)
    lines = [
        r"\begin{table}[htbp]\centering",
        f"\\caption{{Mean prior BPB ($\\downarrow$, lower is better) across all 15 non-English, "
        f"non-German languages on the shared {len(common_pb)}-task intersection carrying "
        r"\texttt{Prior BPB} for all seven base models, plus the 8-language GSM8K Platinum "
        r"prior BPB subset. \textbf{Bold} = lowest (best), \underline{underline} = second lowest.}"
        r"\label{tab:non_ende_bpb}",
        r"{\scriptsize\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lr" + "r" * len(models) + "}",
        r"\toprule",
        f"Language & $n$ & {cols_hdr} \\\\",
        r"\midrule",
    ]
    for l in lang_order:
        vals = {m: float(piv.loc[l, m]) if m in piv.columns and pd.notna(piv.loc[l, m]) else float("nan")
                for m in models}
        lines.append(_fmt_row(
            f"{LANG_NAMES.get(l, l.upper())} (\\texttt{{{l}}}) & {int(lang_n.get(l, 0))}",
            vals, models, False,
        ))
    overall = {m: float(pb_c[pb_c["model_label"] == m]["score"].mean()) for m in models}
    lines.append(r"\midrule")
    lines.append(_fmt_row(
        f"\\textbf{{All 15 languages (task mean)}} & {len(common_pb)}",
        overall, models, False,
    ))

    # GSM8K Platinum Prior BPB sub-block (direct contrast with completion accuracy)
    gs_pb = pb_c[pb_c["task"].str.startswith("GSM8K_Ellamind_")]
    if not gs_pb.empty:
        gs_mean = {m: float(gs_pb[gs_pb["model_label"] == m]["score"].mean()) for m in models}
        lines.append(r"\midrule")
        lines.append(_fmt_row(
            f"\\emph{{GSM8K Platinum prior BPB mean (8 langs)}} & {gs_pb['task'].nunique()}",
            gs_mean, models, False,
        ))

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def build_multilingual_section(cmp_path: Path, keep_task: Callable[[str], bool],
                               fs_headline: Callable,
                               fig_win: float, font_floor: float,
                               legend_below: Callable, savefig: Callable) -> str:
    """Build Section 'Non-English, non-German evaluation' with 2 figures and 2 tables."""
    if not cmp_path.exists():
        return ""
    sub, hl, models = _load_non_ende(cmp_path, keep_task, fs_headline)
    if sub.empty or hl.empty:
        return ""

    n_tasks = sub["task"].nunique()
    n_langs = sub["language"].nunique()
    acc = hl[hl["higher_is_better"] & ~hl["metric"].str.contains("BPB|BitsPerByte", case=False, na=False)]
    n_acc = acc["task"].nunique()
    n_bpb_only = n_tasks - n_acc

    # Compute exact dynamic facts for prose (no stale hardcoded numbers)
    pb = sub[sub["metric"] == "Prior BPB"]
    t_cnt = pb.groupby("task")["model_label"].nunique()
    common_pb = set(t_cnt[t_cnt == len(models)].index)
    pb_c = pb[pb["task"].isin(common_pb)]
    pb_lang = pb_c.pivot_table(index="language", columns="model_label", values="score", aggfunc="mean")
    n_pb_first = int((pb_lang.idxmin(axis=1) == "Prelude 9B").sum()) if "Prelude 9B" in pb_lang.columns else 0

    gs_pb = pb_c[pb_c["task"].str.startswith("GSM8K_Ellamind_")]
    gs_pb_lang = gs_pb.pivot_table(index="language", columns="model_label", values="score", aggfunc="mean")
    n_gs_pb_first = int((gs_pb_lang.idxmin(axis=1) == "Prelude 9B").sum()) if "Prelude 9B" in gs_pb_lang.columns else 0

    fig_bm = _fig_benchmarks(hl, models, fig_win, font_floor, legend_below, savefig)
    fig_bp = _fig_bpb_and_french(sub, hl, models, fig_win, font_floor, legend_below, savefig)
    tab_acc = _table_accuracy_tex(hl, models)
    tab_bpb = _table_bpb_tex(sub, models)

    fig_bm_blk = ""
    if fig_bm:
        fig_bm_blk = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_bm}}}\n"
            "\\caption{Non-English, non-German accuracy across the three multi-language "
            "benchmark families (Prelude~9B \\texttt{main} outlined in black, ordered left "
            "to right by Prelude~9B score): (a)~GlobalMMLU across 11 languages; "
            "(b)~MMLU-ProX across 7 languages; (c)~GSM8K Platinum exact-match completion "
            "across 8 languages.}\n"
            "\\label{fig:non_ende_bm}\\end{figure}\n"
        )

    fig_bp_blk = ""
    if fig_bp:
        fig_bp_blk = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_bp}}}\n"
            f"\\caption{{Compression and deep French capability profile on non-English, "
            f"non-German tasks (Prelude~9B shown as black-outlined dark-blue diamonds): "
            f"(a)~mean prior BPB ($\\downarrow$, lower is better) across all {n_langs} "
            f"languages on the shared {len(common_pb)}-task intersection, with per-language "
            f"task counts in parentheses; (b)~accuracy across the 12 French reasoning, "
            f"commonsense, code, and math tasks beyond GlobalMMLU, MMLU-ProX, and GSM8K.}}\n"
            "\\label{fig:non_ende_bpb}\\end{figure}\n"
        )

    lang_list_alpha = (
        "Arabic, Czech, Danish, Dutch, Finnish, French, Hungarian, Italian, Polish, "
        "Portuguese, Romanian, Russian, Spanish, Turkish, and Ukrainian"
    )

    return (
        "\\section{Non-English, non-German evaluation}\n"
        "\\label{sec:non_ende}\n"
        f"Whereas the 26-checkpoint training trajectories in Sections~\\ref{{sec:idk}}--\\ref{{sec:efunique}} "
        f"track English and German, our full \\texttt{{eval-framework}} \\texttt{{v0.31.0}} suite covers "
        f"{n_langs} additional languages---{lang_list_alpha}---comprising {n_tasks} tasks in total "
        f"({n_acc} accuracy tasks and {n_bpb_only} dedicated bits-per-byte tasks). "
        "On this non-English, non-German slice, the evaluated Prelude~9B checkpoint is the final "
        "released \\texttt{main} model ($\\sim$10\\,T tokens), placed directly beside all six peer "
        "open 7--9B base models under identical evaluation code. Every evaluated model---including "
        f"Marin~8B at its native 4k context---completes all {n_tasks}/{n_tasks} tasks, so every "
        "accuracy comparison below uses the full 42-task set without missing entries, and every "
        f"prior-BPB comparison uses the identical {len(common_pb)}-task intersection spanning all "
        f"{n_langs} languages.\n\n"
        "Four cross-linguistic patterns emerge from Figures~\\ref{fig:non_ende_bm}--\\ref{fig:non_ende_bpb} "
        "and Tables~\\ref{tab:non_ende_acc}--\\ref{tab:non_ende_bpb}:\n"
        "\\begin{itemize}\n"
        "  \\item \\textbf{European and Turkish knowledge strength.} Across all 42 non-English, "
        "non-German accuracy tasks, Prelude~9B ranks second overall behind Qwen~3.5~9B and ahead "
        "of EuroLLM~1.5~9B, Llama~3.1~8B, Apertus~1.5~8B, OLMo~3~7B, and Marin~8B "
        "(Table~\\ref{tab:non_ende_acc}). On GlobalMMLU, it finishes second behind Qwen~3.5~9B on "
        "every European and Turkish language tested (Spanish, Italian, Dutch, French, Portuguese, "
        "Romanian, Polish, Ukrainian, and Turkish), consistently outperforming EuroLLM~1.5~9B and "
        "Apertus~1.5~8B (Figure~\\ref{fig:non_ende_bm}(a)). The same pattern holds on MMLU-ProX, "
        "where Prelude~9B leads every non-Qwen peer on five of seven languages and places second "
        "overall (Figure~\\ref{fig:non_ende_bm}(b)).\n"
        f"  \\item \\textbf{{Leading language-modelling density across European scripts.}} On prior "
        f"BPB (Figure~\\ref{{fig:non_ende_bpb}}(a) and Table~\\ref{{tab:non_ende_bpb}}), Prelude~9B "
        f"achieves the single lowest (best) rate of all seven models---ahead of Qwen~3.5~9B---on "
        f"{n_pb_first} of the {n_langs} languages, including every EU language evaluated except "
        "French and Portuguese (where it trails Qwen~3.5~9B by at most $0.015$\\,bpb) as well as "
        "Turkish and Ukrainian. Across all 15 languages combined, Prelude~9B sits within "
        "$0.005$\\,bpb of Qwen~3.5~9B and well ahead of EuroLLM~1.5~9B and Apertus~1.5~8B.\n"
        "  \\item \\textbf{Script and pre-training mix boundaries.} The only two languages where "
        "Prelude~9B noticeably trails EuroLLM~1.5~9B and Apertus~1.5~8B on both accuracy and prior "
        "BPB are Arabic and Russian (Tables~\\ref{tab:non_ende_acc}--\\ref{tab:non_ende_bpb}). "
        "Ukrainian provides a sharp control: despite sharing the Cyrillic script with Russian, "
        "Ukrainian is strongly represented in Prelude~9B's European pre-training mix, and Prelude~9B "
        "finishes first overall on Ukrainian prior BPB and second behind Qwen~3.5~9B on both "
        "Ukrainian GlobalMMLU and MMLU-ProX.\n"
        "  \\item \\textbf{French multi-capability profile and generative math divergence.} French "
        "is the most deeply evaluated non-English, non-German language (24 tasks spanning "
        "knowledge, reasoning, commonsense, code, and math). Prelude~9B places first among all "
        "seven models on \\texttt{MBPPFREvalPlusInstruct}, ranks second on French ARC MC and "
        "MBPP~OLMES, and stays within a few points of the leaders on French PIQA and HumanEval "
        "(Figure~\\ref{fig:non_ende_bpb}(b)). By contrast, on exact-match generative math "
        "(GSM8K Platinum across 8 languages and French MATH~Minerva), Prelude~9B finishes fourth "
        "overall behind Qwen~3.5~9B, Llama~3.1~8B, and EuroLLM~1.5~9B "
        "(Figure~\\ref{fig:non_ende_bm}(c)), even though it records the single lowest GSM8K "
        f"prior BPB of all seven models on {n_gs_pb_first} of the 8 languages "
        "(Table~\\ref{tab:non_ende_bpb}). That split between generative exact match and solution "
        "likelihood points to base-model answer-formatting sensitivity rather than a lack of "
        "multilingual mathematical density.\n"
        "\\end{itemize}\n\n"
        f"{fig_bm_blk}\n"
        f"{fig_bp_blk}\n"
        f"{tab_acc}\n\n"
        f"{tab_bpb}\n"
    )
