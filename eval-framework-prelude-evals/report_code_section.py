"""Dedicated code evaluation figures, table, and LaTeX section.

Reads ``comparison_full_suite_scores.parquet`` (filtered through
``make_report._keep_report_task``), isolates all 39 code tasks (27 execution
benchmarks + 12 dedicated code BPB tasks across Python, C++, Go, Java,
JavaScript, PHP, Rust, and Bash, all completed 39/39 by Prelude 9B ``main``
and all six peer open 7--9B base models under eval-framework v0.31.0), and
builds:
  * figures/code_execution_breakdown.pdf  (sub-suite + MultiPL-E language bars)
  * figures/code_bpb_vs_exec.pdf          (Code Prior BPB + Python EN/DE/FR dot plots)
  * Section ``Code evaluation`` with comprehensive cross-model table.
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
)
from report_multilingual_section import MODEL_MARKERS


PY_EN_TASKS = [
    ("HumanEval_OLMES_V2", "HumanEval V2 (\\texttt{en})"),
    ("HumanEvalPlus", "HumanEvalPlus (\\texttt{en})"),
    ("MBPP_OLMES", "MBPP OLMES (\\texttt{en})"),
    ("MBPP_EvalPlus", "MBPP EvalPlus (\\texttt{en})"),
    ("LBPP_Cohere_EN", "LBPP Cohere (\\texttt{en})"),
    ("BigCodeBench_OLMES", "BigCodeBench OLMES (\\texttt{en})"),
]

PY_DE_TASKS = [
    ("HumanEvalDE_OLMES_V2", "HumanEval V2 (\\texttt{de})"),
    ("HumanEvalDEInstruct", "HumanEval Instruct (\\texttt{de})"),
    ("MBPPDE_OLMES", "MBPP OLMES (\\texttt{de})"),
    ("MBPPDE_EvalPlus", "MBPP EvalPlus (\\texttt{de})"),
    ("MBPPDEEvalPlusInstruct", "MBPP EvalPlus Instruct (\\texttt{de})"),
]

PY_FR_TASKS = [
    ("HumanEvalFR_OLMES_V2", "HumanEval V2 (\\texttt{fr})"),
    ("MBPPFR_OLMES", "MBPP OLMES (\\texttt{fr})"),
    ("MBPPFR_EvalPlus", "MBPP EvalPlus (\\texttt{fr})"),
    ("MBPPFREvalPlusInstruct", "MBPP EvalPlus Instruct (\\texttt{fr})"),
]

MPLE_LANGS = [
    ("Js", "JavaScript"),
    ("Cpp", "C++"),
    ("Java", "Java"),
    ("Php", "PHP"),
    ("Rs", "Rust"),
    ("Sh", "Bash"),
]

CODE_BPB_LABELS = [
    ("LBPP_Cohere_EN_BPB_Java", "LBPP Java"),
    ("LBPP_Cohere_EN_BPB_Cpp", "LBPP C++"),
    ("LBPP_Cohere_EN_BPB_Rust", "LBPP Rust"),
    ("HumanEvalPlusBPB", "HumanEvalPlus"),
    ("LBPP_Cohere_EN_BPB", "LBPP Python"),
    ("LBPP_Cohere_EN_BPB_JS", "LBPP JavaScript"),
    ("LBPP_Cohere_EN_BPB_Go", "LBPP Go"),
    ("HumanEvalFR_BPB_OLMES_V2", "HumanEval V2 (fr)"),
    ("MBPPFR_BPB_EvalPlus", "MBPP EvalPlus (fr)"),
    ("MBPPBPB", "MBPP (en)"),
    ("MBPPFR_BPB_OLMES", "MBPP OLMES (fr)"),
    ("MBPPDE_BPB_OLMES", "MBPP OLMES (de)"),
]


def _load_code(cmp_path: Path, keep_task: Callable[[str], bool], fs_headline: Callable):
    raw = pd.read_parquet(cmp_path)
    raw = raw[raw["task"].map(keep_task)].copy()
    sub = raw[raw["task_type"] == "code"].copy()
    models = [m for m in MODEL_ORDER if m in set(sub["model_label"])]
    hl_parts = []
    for m in models:
        h = fs_headline(sub[sub["model_label"] == m])
        h["model_label"] = m
        hl_parts.append(h)
    hl = pd.concat(hl_parts, ignore_index=True) if hl_parts else pd.DataFrame()
    return sub, hl, models


def _fig_execution_breakdown(hl: pd.DataFrame, models: list[str],
                             fig_win: float, font_floor: float,
                             legend_below: Callable, savefig: Callable) -> str | None:
    """Two-panel grouped bar chart:
      (a) Mean execution accuracy by code sub-suite (EN Python, DE Python, FR Python, MultiPL-E, All 27)
      (b) MultiPL-E mean execution accuracy by programming language (C++, Java, JS, PHP, Rust, Bash)
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    acc = hl[hl["higher_is_better"] & ~hl["metric"].str.contains("BPB|BitsPerByte", case=False, na=False)]
    if acc.empty:
        return None
    piv = acc.pivot(index="task", columns="model_label", values="score")

    py_en = [t for t, _ in PY_EN_TASKS if t != "BigCodeBench_OLMES" and t in piv.index]
    py_de = [t for t, _ in PY_DE_TASKS if t in piv.index]
    py_fr = [t for t, _ in PY_FR_TASKS if t in piv.index]
    mple = [t for t in piv.index if t.startswith("MultiPLE")]
    all_t = list(piv.index)

    subsuites = [
        (f"EN Py\n({len(py_en)})", py_en),
        (f"DE Py\n({len(py_de)})", py_de),
        (f"FR Py\n({len(py_fr)})", py_fr),
        (f"MultiPL-E\n({len(mple)})", mple),
        (f"All\n({len(all_t)})", all_t),
    ]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(fig_win, 4.3),
                                   gridspec_kw={"width_ratios": [1.0, 1.15]})
    n_m = len(models)
    w = 0.80 / max(n_m, 1)

    # Panel (a): sub-suite means
    xs = np.arange(len(subsuites))
    for j, m in enumerate(models):
        vals = [float(piv.loc[ts, m].mean()) if m in piv.columns and ts else 0.0 for _, ts in subsuites]
        is_p = (m == "Prelude 9B")
        axa.bar(
            xs + (j - (n_m - 1) / 2) * w, vals, width=w * 0.94,
            color=MODEL_COLORS[m],
            edgecolor="black" if is_p else "none",
            linewidth=0.85 if is_p else 0.0,
            zorder=3 if is_p else 2,
        )
    axa.axvline(3.5, color="0.6", ls="--", lw=0.8)
    axa.set_xticks(xs)
    axa.set_xticklabels([lbl for lbl, _ in subsuites], fontsize=font_floor - 1.5)
    axa.set_ylim(0, 0.50)
    axa.set_ylabel("mean pass@1 accuracy")
    axa.set_title("(a) Execution accuracy by code sub-suite", fontsize=font_floor - 0.1)
    axa.grid(alpha=0.28, axis="y")

    # Panel (b): MultiPL-E by programming language (mean of HumanEval + MBPP per language)
    xs_b = np.arange(len(MPLE_LANGS))
    for j, m in enumerate(models):
        vals = []
        for suf, _ in MPLE_LANGS:
            ts = [t for t in (f"MultiPLEHumanEval{suf}", f"MultiPLEMBPP{suf}") if t in piv.index]
            vals.append(float(piv.loc[ts, m].mean()) if m in piv.columns and ts else 0.0)
        is_p = (m == "Prelude 9B")
        axb.bar(
            xs_b + (j - (n_m - 1) / 2) * w, vals, width=w * 0.94,
            color=MODEL_COLORS[m],
            edgecolor="black" if is_p else "none",
            linewidth=0.85 if is_p else 0.0,
            zorder=3 if is_p else 2,
        )
    axb.set_xticks(xs_b)
    axb.set_xticklabels(["JS" if name == "JavaScript" else name for _, name in MPLE_LANGS], fontsize=font_floor - 1.3)
    axb.set_ylim(0, 0.45)
    axb.set_ylabel("mean pass@1 (HumanEval + MBPP)")
    axb.set_title("(b) MultiPL-E across 6 non-Python languages", fontsize=font_floor - 0.1)
    axb.grid(alpha=0.28, axis="y")

    handles = [
        Patch(facecolor=MODEL_COLORS[m], edgecolor="black" if m == "Prelude 9B" else "none",
              linewidth=0.85 if m == "Prelude 9B" else 0.0, label=m)
        for m in models
    ]
    legend_below(fig, handles, models, bottom_pad=0.06, color_text=True)
    return savefig(fig, "code_execution_breakdown.pdf")


def _fig_bpb_and_python(sub: pd.DataFrame, hl: pd.DataFrame, models: list[str],
                        fig_win: float, font_floor: float,
                        legend_below: Callable, savefig: Callable) -> str | None:
    """Two-panel Cleveland dot plot:
      (a) Code Prior BPB across all 12 common code-BPB benchmarks (lower is better)
      (b) Python execution tasks across EN, DE, FR + BigCodeBench (15 tasks)
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pb = sub[sub["metric"] == "Prior BPB"]
    t_cnt = pb.groupby("task")["model_label"].nunique()
    common_pb = set(t_cnt[t_cnt == len(models)].index)
    piv_pb = pb[pb["task"].isin(common_pb)].pivot(index="task", columns="model_label", values="score")

    acc = hl[hl["higher_is_better"] & ~hl["metric"].str.contains("BPB|BitsPerByte", case=False, na=False)]
    piv_acc = acc.pivot(index="task", columns="model_label", values="score")

    bpb_rows = [(t, lbl) for t, lbl in CODE_BPB_LABELS if t in piv_pb.index]
    py_specs = [
        ("MBPPDE_EvalPlus", "MBPP EvalPlus (de)"),
        ("MBPPDE_OLMES", "MBPP OLMES (de)"),
        ("MBPPFR_EvalPlus", "MBPP EvalPlus (fr)"),
        ("MBPPFR_OLMES", "MBPP OLMES (fr)"),
        ("MBPP_OLMES", "MBPP OLMES (en)"),
        ("MBPPDEEvalPlusInstruct", "MBPP Instruct (de)"),
        ("MBPP_EvalPlus", "MBPP EvalPlus (en)"),
        ("MBPPFREvalPlusInstruct", "MBPP Instruct (fr)"),
        ("HumanEvalDE_OLMES_V2", "HumanEval V2 (de)"),
        ("HumanEval_OLMES_V2", "HumanEval V2 (en)"),
        ("HumanEvalPlus", "HumanEvalPlus (en)"),
        ("HumanEvalFR_OLMES_V2", "HumanEval V2 (fr)"),
        ("LBPP_Cohere_EN", "LBPP Cohere (en)"),
        ("HumanEvalDEInstruct", "HumanEval Instruct (de)"),
        ("BigCodeBench_OLMES", "BigCodeBench (en)"),
    ]
    py_rows = [(t, lbl) for t, lbl in py_specs if t in piv_acc.index]
    if not bpb_rows or not py_rows:
        return None

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(fig_win, 5.4),
                                   gridspec_kw={"width_ratios": [1.0, 1.05]})

    # Panel (a): Code Prior BPB
    y_a = np.arange(len(bpb_rows))
    for i, (t, _) in enumerate(bpb_rows):
        vals = [float(piv_pb.loc[t, m]) for m in models if m in piv_pb.columns and pd.notna(piv_pb.loc[t, m])]
        if vals:
            axa.plot([min(vals), max(vals)], [i, i], color="0.82", lw=1.2, zorder=1)
    for m in models:
        if m not in piv_pb.columns:
            continue
        is_p, is_q = (m == "Prelude 9B"), (m == "Qwen 3.5 9B")
        axa.scatter(
            [float(piv_pb.loc[t, m]) for t, _ in bpb_rows], y_a,
            color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
            s=58 if is_p else (64 if is_q else 36),
            edgecolor="black" if is_p else "white",
            linewidth=0.9 if is_p else 0.4,
            zorder=5 if is_p else (4 if is_q else 3),
        )
    axa.set_yticks(y_a)
    axa.set_yticklabels([lbl for _, lbl in bpb_rows], fontsize=font_floor - 0.8)
    axa.invert_yaxis()
    axa.set_xlabel("prior BPB (lower is better)")
    axa.set_title(f"(a) Code prior BPB ({len(bpb_rows)} benchmarks)", fontsize=font_floor + 0.1)
    axa.grid(alpha=0.25, axis="x")

    # Panel (b): Python execution EN/DE/FR + BigCodeBench
    y_b = np.arange(len(py_rows))
    for i, (t, _) in enumerate(py_rows):
        vals = [float(piv_acc.loc[t, m]) for m in models if m in piv_acc.columns and pd.notna(piv_acc.loc[t, m])]
        if vals:
            axb.plot([min(vals), max(vals)], [i, i], color="0.82", lw=1.2, zorder=1)
    for m in models:
        if m not in piv_acc.columns:
            continue
        is_p, is_q = (m == "Prelude 9B"), (m == "Qwen 3.5 9B")
        axb.scatter(
            [float(piv_acc.loc[t, m]) for t, _ in py_rows], y_b,
            color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
            s=58 if is_p else (64 if is_q else 36),
            edgecolor="black" if is_p else "white",
            linewidth=0.9 if is_p else 0.4,
            zorder=5 if is_p else (4 if is_q else 3),
        )
    axb.set_yticks(y_b)
    axb.set_yticklabels([lbl for _, lbl in py_rows], fontsize=font_floor - 0.8)
    axb.invert_yaxis()
    axb.set_xlim(-0.03, 0.59)
    axb.set_xlabel("pass@1 accuracy (higher is better)")
    axb.set_title("(b) Python execution (EN, DE, FR) & BigCodeBench", fontsize=font_floor + 0.1)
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
    return savefig(fig, "code_bpb_vs_exec.pdf")


def _table_code_tex(sub: pd.DataFrame, hl: pd.DataFrame, models: list[str]) -> str:
    """Comprehensive code table covering all 27 execution benchmarks + 12-task code Prior BPB."""
    acc = hl[hl["higher_is_better"] & ~hl["metric"].str.contains("BPB|BitsPerByte", case=False, na=False)]
    piv = acc.pivot(index="task", columns="model_label", values="score")

    pb = sub[sub["metric"] == "Prior BPB"]
    t_cnt = pb.groupby("task")["model_label"].nunique()
    common_pb = sorted(t_cnt[t_cnt == len(models)].index)
    piv_pb = pb[pb["task"].isin(common_pb)].pivot(index="task", columns="model_label", values="score")

    def _v_acc(task: str) -> dict[str, float]:
        if task not in piv.index:
            return {m: float("nan") for m in models}
        return {m: float(piv.loc[task, m]) if m in piv.columns and pd.notna(piv.loc[task, m]) else float("nan")
                for m in models}

    def _m_acc(tasks: list[str]) -> dict[str, float]:
        ts = [t for t in tasks if t in piv.index]
        return {m: float(piv.loc[ts, m].mean()) if m in piv.columns and ts else float("nan") for m in models}

    def _m_pb(tasks: list[str]) -> dict[str, float]:
        ts = [t for t in tasks if t in piv_pb.index]
        return {m: float(piv_pb.loc[ts, m].mean()) if m in piv_pb.columns and ts else float("nan") for m in models}

    cols_hdr = " & ".join(MODEL_SHORT_TEX[m] for m in models)
    lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Cross-model code evaluation across all 39 code tasks in the "
        r"\texttt{eval-framework} \texttt{v0.31.0} suite (27 execution benchmarks and "
        r"12 code prior-BPB tasks; all seven base models complete 39/39 tasks). "
        r"\textbf{Bold} = best per row, \underline{underline} = second best; "
        r"$\downarrow$ = lower is better.}\label{tab:code_all}",
        r"{\scriptsize\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "r" * len(models) + "}",
        r"\toprule",
        f"Benchmark / language & {cols_hdr} \\\\",
        r"\midrule",
    ]

    # 1. English Python & BigCodeBench
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{English Python \& BigCodeBench (6 tasks; pass@1)}} \\")
    for t, lbl in PY_EN_TASKS:
        lines.append(_fmt_row(lbl, _v_acc(t), models, True))
    lines.append(_fmt_row(r"\emph{English Python mean (5 tasks, excl.\ BigCodeBench)}",
                          _m_acc([t for t, _ in PY_EN_TASKS if t != "BigCodeBench_OLMES"]), models, True))
    lines.append(r"\midrule")

    # 2. German Python
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{German Python (5 tasks; pass@1)}} \\")
    for t, lbl in PY_DE_TASKS:
        lines.append(_fmt_row(lbl, _v_acc(t), models, True))
    lines.append(_fmt_row(r"\emph{German Python mean (5 tasks)}", _m_acc([t for t, _ in PY_DE_TASKS]), models, True))
    lines.append(r"\midrule")

    # 3. French Python
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{French Python (4 tasks; pass@1)}} \\")
    for t, lbl in PY_FR_TASKS:
        lines.append(_fmt_row(lbl, _v_acc(t), models, True))
    lines.append(_fmt_row(r"\emph{French Python mean (4 tasks)}", _m_acc([t for t, _ in PY_FR_TASKS]), models, True))
    lines.append(r"\midrule")

    # 4. MultiPL-E non-Python (12 tasks)
    lines.append(r"\multicolumn{" + str(len(models) + 1) + r"}{l}{\emph{MultiPL-E non-Python execution (12 tasks across 6 languages; pass@1)}} \\")
    mple_tasks = []
    for suf, name in MPLE_LANGS:
        for base, blbl in (("MultiPLEHumanEval", "HumanEval"), ("MultiPLEMBPP", "MBPP")):
            t = f"{base}{suf}"
            if t in piv.index:
                mple_tasks.append(t)
                lines.append(_fmt_row(f"MultiPL-E {blbl} --- {name}", _v_acc(t), models, True))
    lines.append(_fmt_row(f"\\emph{{MultiPL-E mean ({len(mple_tasks)} tasks)}}", _m_acc(mple_tasks), models, True))
    lines.append(r"\midrule")

    # Overall execution mean + Prior BPB rows
    all_exec = list(piv.index)
    lines.append(_fmt_row(f"\\textbf{{All code execution mean ({len(all_exec)} tasks)}}", _m_acc(all_exec), models, True))
    lines.append(r"\midrule")
    lbpp_bpb = [t for t in common_pb if t.startswith("LBPP_Cohere_EN_BPB")]
    lines.append(_fmt_row(
        f"LBPP 6-language prior BPB mean ({len(lbpp_bpb)} langs) $\\downarrow$",
        _m_pb(lbpp_bpb), models, False,
    ))
    lines.append(_fmt_row(
        f"\\textbf{{All code prior BPB mean ({len(common_pb)} tasks)}} $\\downarrow$",
        _m_pb(common_pb), models, False,
    ))

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def build_code_section(cmp_path: Path, keep_task: Callable[[str], bool],
                       fs_headline: Callable,
                       fig_win: float, font_floor: float,
                       legend_below: Callable, savefig: Callable) -> str:
    """Build Section 'Code evaluation' with 2 figures and 1 comprehensive table."""
    if not cmp_path.exists():
        return ""
    sub, hl, models = _load_code(cmp_path, keep_task, fs_headline)
    if sub.empty or hl.empty:
        return ""

    n_total = sub["task"].nunique()
    acc = hl[hl["higher_is_better"] & ~hl["metric"].str.contains("BPB|BitsPerByte", case=False, na=False)]
    n_exec = acc["task"].nunique()
    n_bpb = n_total - n_exec

    fig_ex = _fig_execution_breakdown(hl, models, fig_win, font_floor, legend_below, savefig)
    fig_bp = _fig_bpb_and_python(sub, hl, models, fig_win, font_floor, legend_below, savefig)
    tab_code = _table_code_tex(sub, hl, models)

    fig_ex_blk = ""
    if fig_ex:
        fig_ex_blk = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_ex}}}\n"
            "\\caption{Cross-model code execution accuracy across all seven 7--9B base models "
            "(Prelude~9B \\texttt{main} outlined in black): (a)~mean pass@1 across English Python, "
            "German Python, French Python, MultiPL-E non-Python, and all 27 execution tasks combined; "
            "(b)~MultiPL-E mean pass@1 across the six non-Python programming languages.}\n"
            "\\label{fig:code_exec}\\end{figure}\n"
        )

    fig_bp_blk = ""
    if fig_bp:
        fig_bp_blk = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_bp}}}\n"
            "\\caption{Code compression versus Python execution across all seven base models "
            "(Prelude~9B shown as black-outlined dark-blue diamonds): (a)~prior BPB "
            "($\\downarrow$, lower is better) across all 12 dedicated code-BPB benchmarks "
            "(including LBPP across Python, C++, Go, JavaScript, Java, and Rust); "
            "(b)~pass@1 execution accuracy on all 14 English, German, and French Python tasks "
            "plus \\texttt{BigCodeBench\\_OLMES}.}\n"
            "\\label{fig:code_bpb_exec}\\end{figure}\n"
        )

    return (
        "\\section{Code evaluation}\n"
        "\\label{sec:code_eval}\n"
        "The published \\texttt{prelude-base-eval-scores} dataset reports Python \\texttt{pass@1} "
        "on five English and German benchmarks (\\texttt{humaneval\\_code}, \\texttt{mbpp\\_code}, "
        "\\texttt{lbpp\\_code}, \\texttt{deu\\_humaneval\\_code}, and \\texttt{deu\\_mbpp\\_code}) "
        "for Prelude checkpoints alone, without peer base models, non-Python languages, French "
        "prompts, EvalPlus test suites, or code bits-per-byte. Our \\texttt{eval-framework} "
        f"\\texttt{{v0.31.0}} suite expands code evaluation to {n_total} tasks ({n_exec} execution "
        f"benchmarks and {n_bpb} dedicated code-BPB tasks) run identically on Prelude~9B "
        "(\\texttt{main}) and all six peer 7--9B base models (every model completes "
        f"{n_total}/{n_total} tasks), adding four capabilities not present in the published suite: "
        "(i)~12 MultiPL-E execution benchmarks across C++, Java, JavaScript, PHP, Rust, and Bash "
        "together with \\texttt{BigCodeBench\\_OLMES}; (ii)~French code completion "
        "(\\texttt{HumanEvalFR} and \\texttt{MBPPFR}); (iii)~EvalPlus augmented test suites across "
        "English, German, and French; and (iv)~code prior BPB across six programming languages "
        "(complementing the 26-checkpoint English and German code-BPB trajectories in "
        "Section~\\ref{sec:efunique}).\n\n"
        "Figures~\\ref{fig:code_exec}--\\ref{fig:code_bpb_exec} and Table~\\ref{tab:code_all} "
        "establish four findings:\n"
        "\\begin{itemize}\n"
        "  \\item \\textbf{Leading European-language Python execution.} Prelude~9B is strongest on "
        "German and French Python tasks (Figure~\\ref{fig:code_exec}(a) and "
        "Table~\\ref{tab:code_all}): it places first outright among all seven models---ahead of both "
        "Qwen~3.5~9B and Llama~3.1~8B---on \\texttt{MBPPDE\\_EvalPlus}, "
        "\\texttt{MBPPDEEvalPlusInstruct}, and \\texttt{MBPPFREvalPlusInstruct}, ties for first on "
        "\\texttt{MBPPDE\\_OLMES} and English \\texttt{LBPP\\_Cohere\\_EN}, and ranks second "
        "overall across both German Python and French Python, well ahead of EuroLLM~1.5~9B, "
        "OLMo~3~7B, Marin~8B, and Apertus~1.5~8B.\n"
        "  \\item \\textbf{Non-Python execution gap on MultiPL-E.} Across the 12 MultiPL-E tasks "
        "(Figure~\\ref{fig:code_exec}(b)), Llama~3.1~8B leads clearly, followed by Qwen~3.5~9B. "
        "Prelude~9B finishes third overall---ahead of OLMo~3~7B, EuroLLM~1.5~9B, Marin~8B, and "
        "Apertus~1.5~8B---at roughly half of Llama~3.1~8B's pass rate. JavaScript is Prelude~9B's "
        "strongest non-Python target, whereas Bash (\\texttt{Sh}) sits near zero across every "
        "evaluated base model.\n"
        "  \\item \\textbf{Library-heavy code (\\texttt{BigCodeBench\\_OLMES}).} All base models "
        "score low under 5-shot completion without instruction tuning, with Llama~3.1~8B well ahead "
        "of second-place Prelude~9B, EuroLLM~1.5~9B, and Qwen~3.5~9B (Table~\\ref{tab:code_all}).\n"
        "  \\item \\textbf{Execution versus prior BPB decouple sharply on code.} Comparing "
        "Figure~\\ref{fig:code_bpb_exec}(a) against execution pass@1 reveals a clean dissociation: "
        "Llama~3.1~8B leads on MultiPL-E and English Python execution yet records the second-worst "
        "code prior BPB of all seven models (behind Qwen~3.5~9B, OLMo~3~7B, EuroLLM~1.5~9B, "
        "Apertus~1.5~8B, and Prelude~9B). Conversely, Prelude~9B achieves the second-lowest prior "
        "BPB behind Qwen~3.5~9B on English, German, and French MBPP (Table~\\ref{tab:code_all}). "
        "Single-draw execution pass@1 is heavily sensitive to greedy stop-token and formatting "
        "conventions, whereas prior BPB tracks calibrated probability density over canonical "
        "implementations across languages.\n"
        "\\end{itemize}\n\n"
        f"{fig_ex_blk}\n"
        f"{fig_bp_blk}\n"
        f"{tab_code}\n"
    )
