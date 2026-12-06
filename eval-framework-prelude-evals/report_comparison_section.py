"""Cross-model full-suite comparison figures, table, and LaTeX section.

Reads ``comparison_full_suite_scores.parquet``, filters through
``make_report._keep_report_task`` (excluding HellaSwag), and builds:
  * figures/model_comparison_capabilities.pdf  (capability + language bars)
  * figures/model_comparison_bpb_idk.pdf       (BPB/Prior BPB + IDK DCS)
  * Section ``Cross-model comparison on the full suite`` with summary table
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


MODEL_ORDER = [
    "Prelude 9B",
    "EuroLLM 1.5 9B",
    "Apertus 1.5 8B",
    "OLMo 3 7B",
    "Llama 3.1 8B",
    "Marin 8B",
    "Qwen 3.5 9B",
]

MODEL_SHORT = {
    "Prelude 9B": "Prelude\n9B",
    "EuroLLM 1.5 9B": "EuroLLM\n1.5 9B",
    "Apertus 1.5 8B": "Apertus\n1.5 8B",
    "OLMo 3 7B": "OLMo 3\n7B",
    "Llama 3.1 8B": "Llama 3.1\n8B",
    "Marin 8B": "Marin\n8B",
    "Qwen 3.5 9B": "Qwen 3.5\n9B",
}

MODEL_SHORT_TEX = {
    "Prelude 9B": r"\textbf{Prelude 9B}",
    "EuroLLM 1.5 9B": "EuroLLM 1.5",
    "Apertus 1.5 8B": "Apertus 1.5",
    "OLMo 3 7B": "OLMo 3 7B",
    "Llama 3.1 8B": "Llama 3.1",
    "Marin 8B": "Marin 8B",
    "Qwen 3.5 9B": "Qwen 3.5",
}

MODEL_COLORS = {
    "Prelude 9B": "#1f5aa6",
    "EuroLLM 1.5 9B": "#2ca02c",
    "Apertus 1.5 8B": "#17becf",
    "OLMo 3 7B": "#9467bd",
    "Llama 3.1 8B": "#ff7f0e",
    "Marin 8B": "#8c564b",
    "Qwen 3.5 9B": "#d62728",
}

CURATED_BENCHMARKS = [
    (r"English knowledge \& reasoning", [
        ("MMLU_OLMES", "MMLU (OLMES)", True),
        ("MMLU_PRO_OLMES", "MMLU-Pro (OLMES)", True),
        ("ARC_OLMES", "ARC (OLMES)", True),
        ("GoldenSwag", "GoldenSwag", True),
        ("GPQA_OLMES", "GPQA (OLMES)", True),
    ]),
    (r"Math, code \& instruction", [
        ("GSM8K_OLMES", "GSM8K (OLMES)", True),
        ("MATHMinerva_OLMES", "MATH Minerva (OLMES)", True),
        ("MATH500_V2", "MATH-500", True),
        ("HumanEval_OLMES_V2", "HumanEval (OLMES)", True),
        ("MBPP_OLMES", "MBPP (OLMES)", True),
        ("BigCodeBench_OLMES", "BigCodeBench (OLMES)", True),
        ("IFEval", "IFEval", True),
    ]),
    (r"Multilingual knowledge \& code", [
        ("GlobalMMLU_Cohere_DE_MC", "GlobalMMLU DE (MC)", True),
        ("GlobalMMLU_Cohere_FR_MC", "GlobalMMLU FR (MC)", True),
        ("GlobalMMLU_Cohere_ES_MC", "GlobalMMLU ES (MC)", True),
        ("GlobalMMLU_Cohere_IT_MC", "GlobalMMLU IT (MC)", True),
        ("MMLUProX_LiLab_DE_MC_OLMES", "MMLU-ProX DE (MC)", True),
        ("MMLUProX_LiLab_FR_MC_OLMES", "MMLU-ProX FR (MC)", True),
        ("HumanEvalDE_OLMES_V2", "HumanEval DE", True),
        ("MBPPDE_OLMES", "MBPP DE", True),
    ]),
    ("IDK calibration (DCS, higher is better)", [
        ("MMLU_IDK", "MMLU\\_IDK (DCS)", True),
        ("MMLU_PRO_IDK", "MMLU\\_PRO\\_IDK (DCS)", True),
        ("ARC_IDK", "ARC\\_IDK (DCS)", True),
        ("GoldenSwag_IDK", "GoldenSwag\\_IDK (DCS)", True),
        ("PIQA_IDK", "PIQA\\_IDK (DCS)", True),
    ]),
]


def _latex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def _prepare(cmp_df: pd.DataFrame, keep_fn: Callable[[str], bool], fs_headline_fn: Callable):
    df = cmp_df[cmp_df["task"].map(keep_fn)].copy()
    models = [m for m in MODEL_ORDER if m in set(df["model_label"])]
    frames = []
    for m in models:
        hl = fs_headline_fn(df[df["model_label"] == m])
        hl["model_label"] = m
        frames.append(hl)
    all_hl = pd.concat(frames, ignore_index=True)

    t_counts = all_hl.groupby("task")["model_label"].nunique()
    common_tasks = set(t_counts[t_counts == len(models)].index)
    per_model_counts = df.groupby("model_label")["task"].nunique().to_dict()

    # Common accuracy tasks (exclude BPB and IDK calibration)
    acc = all_hl[
        (all_hl["higher_is_better"])
        & (all_hl["formulation"] != "bpb")
        & (all_hl["task_type"] != "calibration")
        & (all_hl["task"].isin(common_tasks))
    ].copy()
    acc["grp"] = np.where(acc["language"] == "en", "English", "Multilingual")

    # Strict intersection of all three BPB variants across all 7 models (macro, non-subject-split)
    macro_df = df[(~df["is_micro"].astype(bool)) & (~df["metric"].str.contains(" - ", regex=False))]
    bpb_sets = {}
    for met in ("BitsPerByte", "Corpus BPB", "Prior BPB"):
        sub = macro_df[macro_df["metric"] == met]
        cnt = sub.groupby("task")["model_label"].nunique()
        bpb_sets[met] = set(cnt[cnt == len(models)].index)
    bpb_common = bpb_sets["BitsPerByte"] & bpb_sets["Corpus BPB"] & bpb_sets["Prior BPB"]
    mor_bpb = macro_df[(macro_df["metric"] == "BitsPerByte") & (macro_df["task"].isin(bpb_common))].copy()
    corpus_bpb = macro_df[(macro_df["metric"] == "Corpus BPB") & (macro_df["task"].isin(bpb_common))].copy()
    prior_bpb = macro_df[(macro_df["metric"] == "Prior BPB") & (macro_df["task"].isin(bpb_common))].copy()

    # Common IDK DCS tasks
    cal = all_hl[(all_hl["task_type"] == "calibration") & (all_hl["task"].isin(common_tasks))].copy()

    return {
        "df": df,
        "models": models,
        "all_hl": all_hl,
        "common_tasks": common_tasks,
        "per_model_counts": per_model_counts,
        "acc": acc,
        "mor_bpb": mor_bpb,
        "corpus_bpb": corpus_bpb,
        "prior_bpb": prior_bpb,
        "cal": cal,
    }


def fig_capabilities_and_languages(data: dict, fig_win: float, legend_below_fn, savefig_fn) -> str | None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    models = data["models"]
    acc = data["acc"]
    if acc.empty:
        return None

    # Panel (a): English, Multilingual, + 5 main capabilities (exclude 1-task instruction)
    grp_piv = acc.pivot_table(index="grp", columns="model_label", values="score", aggfunc="mean")
    grp_cnt = acc.groupby("grp")["task"].nunique()
    cap_piv = acc.pivot_table(index="task_type", columns="model_label", values="score", aggfunc="mean")
    cap_cnt = acc.groupby("task_type")["task"].nunique()

    _CAP_SHORT = {
        "knowledge": "Knowl.",
        "commonsense": "Common.",
        "reasoning": "Reason.",
        "code": "Code",
        "math": "Math",
    }
    cap_order = [c for c in ("knowledge", "commonsense", "reasoning", "code", "math") if c in cap_piv.index]
    a_labels = [
        f"English\n({int(grp_cnt.get('English', 0))})",
        f"Multiling.\n({int(grp_cnt.get('Multilingual', 0))})",
    ] + [f"{_CAP_SHORT.get(c, c.capitalize())}\n({int(cap_cnt[c])})" for c in cap_order]
    a_rows = [grp_piv.loc["English"], grp_piv.loc["Multilingual"]] + [cap_piv.loc[c] for c in cap_order]

    # Panel (b): top 8 languages by task count
    lang_cnt = acc.groupby("language")["task"].nunique().sort_values(ascending=False)
    top_langs = [l for l in ("en", "de", "fr", "it", "es", "uk", "ru", "pl") if l in lang_cnt.index]
    lang_piv = acc.pivot_table(index="language", columns="model_label", values="score", aggfunc="mean")
    b_labels = [f"{l.upper()}\n({int(lang_cnt[l])})" for l in top_langs]
    b_rows = [lang_piv.loc[l] for l in top_langs]

    fig, (axa, axb) = plt.subplots(2, 1, figsize=(fig_win, 6.4))
    n_m = len(models)
    w = 0.80 / n_m

    def _draw_grouped(ax, labels, rows, title):
        xs = np.arange(len(labels))
        for i, m in enumerate(models):
            vals = [float(r[m]) for r in rows]
            offset = (i - (n_m - 1) / 2) * w
            ec = "black" if m == "Prelude 9B" else "none"
            lw = 0.85 if m == "Prelude 9B" else 0.0
            ax.bar(xs + offset, vals, width=w * 0.94, color=MODEL_COLORS[m],
                   edgecolor=ec, linewidth=lw, zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_ylabel("mean accuracy")
        ax.set_ylim(0, 0.96)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y", zorder=0)

    _draw_grouped(axa, a_labels, a_rows,
                  f"(a) Mean accuracy by split & capability ({acc['task'].nunique()} common tasks)")
    # Subtle divider between English/Multilingual totals and capability buckets
    axa.axvline(1.5, ls="--", lw=0.8, color="0.5", zorder=1)
    _draw_grouped(axb, b_labels, b_rows,
                  "(b) Mean accuracy across the 8 most-represented languages (common tasks)")

    handles = [
        Patch(facecolor=MODEL_COLORS[m], edgecolor="black" if m == "Prelude 9B" else "none",
              linewidth=0.9 if m == "Prelude 9B" else 0.0, label=m)
        for m in models
    ]
    legend_below_fn(fig, handles, models, fig_w_in=fig_win, color_text=True)
    return savefig_fn(fig, "model_comparison_capabilities.pdf")


def fig_bpb_and_idk(data: dict, fig_win: float, font_floor: float, legend_below_fn, savefig_fn) -> str | None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    models = data["models"]
    mor = data["mor_bpb"]
    cor = data["corpus_bpb"]
    pb = data["prior_bpb"]
    cal = data["cal"]
    if mor.empty or cor.empty or pb.empty or cal.empty:
        return None

    mor_mean = mor.groupby("model_label")["score"].mean()
    cor_mean = cor.groupby("model_label")["score"].mean()
    pb_mean = pb.groupby("model_label")["score"].mean()
    n_bpb = mor["task"].nunique()

    # Sort models in Panel (a) from best (lowest) to worst prior BPB
    sorted_m = sorted(models, key=lambda m: float(pb_mean.get(m, 99.0)))

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(fig_win, 4.5), gridspec_kw={"width_ratios": [1.08, 1.22]})

    # Panel (a): horizontal triple bars per model — mean-of-ratios (hatched), corpus (dots), prior (solid)
    y = np.arange(len(sorted_m))
    h = 0.26
    for idx, m in enumerate(sorted_m):
        c = MODEL_COLORS[m]
        vm = float(mor_mean[m])
        vc = float(cor_mean[m])
        vp = float(pb_mean[m])
        ec = "black" if m == "Prelude 9B" else "0.25"
        lw = 0.85 if m == "Prelude 9B" else 0.35
        axa.barh(idx - h, vm, height=h, color=c, alpha=0.30, hatch="///", edgecolor=ec, linewidth=lw, zorder=2)
        axa.barh(idx,     vc, height=h, color=c, alpha=0.62, hatch="...", edgecolor=ec, linewidth=lw, zorder=2)
        axa.barh(idx + h, vp, height=h, color=c, alpha=1.00,              edgecolor=ec, linewidth=lw, zorder=2)
    axa.set_yticks(y)
    axa.set_yticklabels(sorted_m)
    for tick, m in zip(axa.get_yticklabels(), sorted_m):
        tick.set_color(MODEL_COLORS[m])
        if m == "Prelude 9B":
            tick.set_fontweight("bold")
    axa.set_ylim(len(sorted_m) - 0.35, -1.75)
    axa.set_xlim(0, max(float(mor_mean.max()), 1.55) * 1.08)
    axa.set_xlabel("bits per byte (lower is better)")
    axa.set_title(f"(a) Three BPB variants ({n_bpb} tasks)")
    axa.grid(alpha=0.3, axis="x", zorder=0)
    bpb_handles = [
        Patch(facecolor="0.55", alpha=0.30, hatch="///", edgecolor="0.25", label="mean-of-ratios BPB"),
        Patch(facecolor="0.55", alpha=0.62, hatch="...", edgecolor="0.25", label="corpus BPB"),
        Patch(facecolor="0.55", alpha=1.00,              edgecolor="0.25", label="prior BPB"),
    ]
    axa.legend(handles=bpb_handles, loc="upper left", ncol=2, frameon=False,
               columnspacing=0.45, handlelength=1.3, handletextpad=0.35,
               borderaxespad=0.35, fontsize=font_floor - 1.6)

    # Panel (b): IDK DCS across the 5 IDK tasks
    idk_order = [t for t in ("PIQA_IDK", "MMLU_IDK", "ARC_IDK", "GoldenSwag_IDK", "MMLU_PRO_IDK")
                 if t in set(cal["task"])]
    cal_piv = cal.pivot_table(index="task", columns="model_label", values="score", aggfunc="mean")
    xs = np.arange(len(idk_order))
    n_m = len(models)
    w = 0.80 / n_m
    for i, m in enumerate(models):
        vals = [float(cal_piv.loc[t, m]) for t in idk_order]
        offset = (i - (n_m - 1) / 2) * w
        ec = "black" if m == "Prelude 9B" else "none"
        lw = 0.8 if m == "Prelude 9B" else 0.0
        axb.bar(xs + offset, vals, width=w * 0.94, color=MODEL_COLORS[m],
                edgecolor=ec, linewidth=lw, zorder=2)
    axb.axhline(0.0, color="black", lw=0.9, zorder=3)
    axb.set_xticks(xs)
    _IDK_SHORT = {
        "PIQA_IDK": "PIQA\nIDK",
        "MMLU_IDK": "MMLU\nIDK",
        "ARC_IDK": "ARC\nIDK",
        "GoldenSwag_IDK": "GSwag\nIDK",
        "MMLU_PRO_IDK": "M-Pro\nIDK",
    }
    axb.set_xticklabels([_IDK_SHORT.get(t, t) for t in idk_order])
    axb.set_ylabel("DCS (higher is better)")
    axb.set_ylim(-0.72, 0.28)
    axb.set_title("(b) IDK calibration (DCS)")
    axb.grid(alpha=0.3, axis="y", zorder=0)

    handles = [
        Patch(facecolor=MODEL_COLORS[m], edgecolor="black" if m == "Prelude 9B" else "none",
              linewidth=0.9 if m == "Prelude 9B" else 0.0, label=m)
        for m in models
    ]
    legend_below_fn(fig, handles, models, fig_w_in=fig_win, color_text=True)
    return savefig_fn(fig, "model_comparison_bpb_idk.pdf")


def _fmt_row(label: str, vals: dict[str, float], models: list[str], higher_is_better: bool = True,
             signed: bool = False) -> str:
    """Format one LaTeX table row with bold best and underlined second-best (by displayed 3-dp value)."""
    clean = [(m, round(vals[m], 3)) for m in models if m in vals and vals[m] == vals[m]]
    distinct = sorted({v for _, v in clean}, reverse=higher_is_better)
    best_val = distinct[0] if distinct else None
    second_val = distinct[1] if len(distinct) > 1 else None

    cells = [label]
    for m in models:
        v = vals.get(m, float("nan"))
        if v != v:
            cells.append("---")
            continue
        rv = round(v, 3)
        s = f"{v:+.3f}" if signed else f"{v:.3f}"
        if best_val is not None and rv == best_val:
            s = r"\textbf{" + s + "}"
        elif second_val is not None and rv == second_val:
            s = r"\underline{" + s + "}"
        cells.append(s)
    return " & ".join(cells) + r" \\"


def comparison_table_tex(data: dict) -> str:
    models = data["models"]
    acc = data["acc"]
    mor = data["mor_bpb"]
    cor = data["corpus_bpb"]
    pb = data["prior_bpb"]
    cal = data["cal"]
    all_hl = data["all_hl"]

    n_com = len(data["common_tasks"])
    n_en = int(acc[acc["grp"] == "English"]["task"].nunique())
    n_ml = int(acc[acc["grp"] == "Multilingual"]["task"].nunique())
    cap_cnt = acc.groupby("task_type")["task"].nunique()
    n_bpb = int(mor["task"].nunique())
    n_cal = int(cal["task"].nunique())

    grp_piv = acc.pivot_table(index="grp", columns="model_label", values="score", aggfunc="mean")
    cap_piv = acc.pivot_table(index="task_type", columns="model_label", values="score", aggfunc="mean")
    mor_mean = mor.groupby("model_label")["score"].mean().to_dict()
    cor_mean = cor.groupby("model_label")["score"].mean().to_dict()
    pb_mean = pb.groupby("model_label")["score"].mean().to_dict()
    cal_mean = cal.groupby("model_label")["score"].mean().to_dict()
    hl_piv = all_hl.pivot_table(index="task", columns="model_label", values="score", aggfunc="first")

    col_spec = "l" + "r" * len(models)
    hdr = " & ".join(["Benchmark / Aggregate"] + [MODEL_SHORT_TEX[m] for m in models]) + r" \\"

    lines = [
        r"\begin{table}[htbp]\centering",
        f"\\caption{{Cross-model comparison on the \\texttt{{eval-framework}} "
        f"\\texttt{{v0.31.0}} suite ({n_com} tasks common to all 7 base models; BPB averages are "
        f"computed on the identical {n_bpb}-task intersection carrying all three variants). "
        r"\textbf{Bold} = best per row, \underline{underline} = second best; $\downarrow$ = lower is better.}"
        r"\label{tab:modelcmp}",
        r"\resizebox{\linewidth}{!}{%",
        r"\setlength{\tabcolsep}{4.5pt}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        hdr,
        r"\midrule",
        rf"\multicolumn{{{len(models) + 1}}}{{l}}{{\textit{{Suite aggregates (common {n_com}-task intersection)}}}} \\",
        _fmt_row(f"English accuracy ({n_en} tasks)", grp_piv.loc["English"].to_dict(), models, True),
        _fmt_row(f"Multilingual accuracy ({n_ml} tasks)", grp_piv.loc["Multilingual"].to_dict(), models, True),
    ]
    for c in ("knowledge", "commonsense", "reasoning", "code", "math"):
        if c in cap_piv.index:
            lines.append(_fmt_row(f"\\quad {c.capitalize()} ({int(cap_cnt[c])} tasks)",
                                  cap_piv.loc[c].to_dict(), models, True))
    lines.append(_fmt_row(f"Mean-of-ratios BPB ({n_bpb} tasks, $\\downarrow$)", mor_mean, models, False))
    lines.append(_fmt_row(f"Corpus BPB ({n_bpb} tasks, $\\downarrow$)", cor_mean, models, False))
    lines.append(_fmt_row(f"Prior BPB ({n_bpb} tasks, $\\downarrow$)", pb_mean, models, False))
    lines.append(_fmt_row(f"Mean IDK DCS ({n_cal} tasks)", cal_mean, models, True, signed=True))

    for sec_title, items in CURATED_BENCHMARKS:
        avail_items = [(t, lbl, hib) for (t, lbl, hib) in items if t in hl_piv.index]
        if not avail_items:
            continue
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{len(models) + 1}}}{{l}}{{\textit{{{sec_title}}}}} \\")
        is_idk = "IDK" in sec_title
        for t, lbl, hib in avail_items:
            lines.append(_fmt_row(lbl, hl_piv.loc[t].to_dict(), models, hib, signed=is_idk))

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    return "\n".join(lines)


def build_comparison_section(
    cmp_path: Path,
    keep_fn: Callable[[str], bool],
    fs_headline_fn: Callable,
    fig_win: float,
    font_floor: float,
    legend_below_fn: Callable,
    savefig_fn: Callable,
) -> str:
    """Return the full LaTeX section string (or '' if parquet missing)."""
    if not cmp_path.exists():
        return ""
    cmp_df = pd.read_parquet(cmp_path)
    data = _prepare(cmp_df, keep_fn, fs_headline_fn)
    models = data["models"]
    if len(models) < 2:
        return ""

    fig_cap = fig_capabilities_and_languages(data, fig_win, legend_below_fn, savefig_fn)
    fig_bi = fig_bpb_and_idk(data, fig_win, font_floor, legend_below_fn, savefig_fn)
    tab_tex = comparison_table_tex(data)

    # Dynamic prose statistics
    acc = data["acc"]
    mor = data["mor_bpb"]
    cor = data["corpus_bpb"]
    pb = data["prior_bpb"]
    cal = data["cal"]
    all_hl = data["all_hl"]
    n_com = len(data["common_tasks"])
    n_tot = int(data["all_hl"]["task"].nunique())
    n_en = int(acc[acc["grp"] == "English"]["task"].nunique())
    n_ml = int(acc[acc["grp"] == "Multilingual"]["task"].nunique())
    n_bpb = int(mor["task"].nunique())

    grp_piv = acc.pivot_table(index="grp", columns="model_label", values="score", aggfunc="mean")
    cap_piv = acc.pivot_table(index="task_type", columns="model_label", values="score", aggfunc="mean")
    mor_mean = mor.groupby("model_label")["score"].mean()
    cor_mean = cor.groupby("model_label")["score"].mean()
    pb_mean = pb.groupby("model_label")["score"].mean()
    hl_piv = all_hl.pivot_table(index="task", columns="model_label", values="score", aggfunc="first")

    p_mpro = float(hl_piv.loc["MMLU_PRO_OLMES", "Prelude 9B"])
    eu_mpro = float(hl_piv.loc["MMLU_PRO_OLMES", "EuroLLM 1.5 9B"])
    p_pb, qw_pb, eu_pb = float(pb_mean["Prelude 9B"]), float(pb_mean["Qwen 3.5 9B"]), float(pb_mean["EuroLLM 1.5 9B"])
    n_marin = int(data["per_model_counts"].get("Marin 8B", n_com))
    n_marin_skip = n_tot - n_marin

    fig_cap_block = ""
    if fig_cap:
        fig_cap_block = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_cap}}}\n"
            "\\caption{Cross-model headline accuracy on the full \\texttt{eval-framework} "
            f"\\texttt{{v0.31.0}} suite ({acc['task'].nunique()} accuracy tasks common to all 7 base models; "
            "Prelude~9B bars outlined in black): (a)~mean accuracy split by English vs.\\ multilingual and "
            "by capability bucket; (b)~mean accuracy across the 8 most-represented languages.}\n"
            "\\label{fig:modelcmp_cap}\\end{figure}\n"
        )

    fig_bi_block = ""
    if fig_bi:
        fig_bi_block = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_bi}}}\n"
            "\\caption{Non-accuracy evaluation signals across all 7 base models under \\texttt{v0.31.0}: "
            f"(a)~task-averaged mean-of-ratios BPB (\\texttt{{BitsPerByte}}, hatched), corpus BPB "
            f"(dotted), and prior BPB (solid) across the identical {n_bpb}-task intersection carrying "
            "all three variants, ordered best-to-worst by prior BPB; "
            "(b)~Distributional Correctness Score (DCS, $l_c=l_w=1$) on the 5 IDK calibration tasks.}\n"
            "\\label{fig:modelcmp_bpb_idk}\\end{figure}\n"
        )

    return (
        "\\section{Cross-model comparison on the full suite}\n"
        "\\label{sec:model_comparison}\n"
        "To place Prelude~9B's final checkpoint (\\texttt{main}) alongside peer open 7--9B "
        "base models under identical evaluation code, we evaluated seven base models on the full "
        f"\\texttt{{eval-framework}} \\texttt{{v0.31.0}} suite ({n_tot} tasks "
        "at 32k context where supported): \\textbf{Prelude~9B} (\\nolinkurl{openeurollm/prelude-base}), "
        "\\textbf{EuroLLM~1.5~9B} (\\nolinkurl{utter-project/EuroLLM1.5-9B-Base}), "
        "\\textbf{Apertus~1.5~8B} (\\nolinkurl{swiss-ai/Apertus-v1.5-8B-base}), "
        "\\textbf{OLMo~3~7B} (\\nolinkurl{allenai/Olmo-3-1025-7B}), "
        "\\textbf{Llama~3.1~8B} (\\nolinkurl{meta-llama/Llama-3.1-8B}), "
        "\\textbf{Marin~8B} (\\nolinkurl{marin-community/marin-8b-base}, evaluated at its native 4k context), "
        "and \\textbf{Qwen~3.5~9B} (\\nolinkurl{Qwen/Qwen3.5-9B-Base}). "
        f"All six 32k-context models complete all {n_tot}/{n_tot} tasks, "
        f"and Marin~8B's 4k context window skips only {n_marin_skip} long-prompt CoT and HLE tasks "
        f"({n_marin}/{n_tot}). All aggregate comparisons below therefore "
        f"use the strict {n_com}-task common intersection across all seven models.\n\n"
        "Figure~\\ref{fig:modelcmp_cap}, Figure~\\ref{fig:modelcmp_bpb_idk}, and Table~\\ref{tab:modelcmp} "
        "compare the seven models across accuracy, bits-per-byte compression, and IDK calibration:\n"
        "\\begin{itemize}\n"
        f"  \\item \\textbf{{Multilingual and knowledge accuracy.}} Across the {n_ml} common multilingual "
        f"accuracy tasks, Prelude~9B ranks second overall behind Qwen~3.5~9B and ahead of every other "
        f"evaluated 7--9B model (Table~\\ref{{tab:modelcmp}} and Figure~\\ref{{fig:modelcmp_cap}}(b)). "
        f"It finishes second across German, French, Spanish, and Italian GlobalMMLU, and leads every "
        f"non-Qwen peer on English \\texttt{{MMLU\\_OLMES}}, \\texttt{{MMLU\\_PRO\\_OLMES}}, "
        f"and \\texttt{{ARC\\_OLMES}} (Table~\\ref{{tab:modelcmp}}).\n"
        f"  \\item \\textbf{{Capability profile.}} Prelude~9B ranks second overall in knowledge, "
        f"commonsense, and reasoning, and third in both English accuracy (behind Qwen~3.5~9B and "
        f"Llama~3.1~8B) and code, where it ties Llama~3.1~8B for first on \\texttt{{MBPPDE\\_OLMES}} "
        f"and ranks second on \\texttt{{HumanEval\\_OLMES\\_V2}}, \\texttt{{HumanEvalDE\\_OLMES\\_V2}}, "
        f"and \\texttt{{BigCodeBench\\_OLMES}}.\n"
        f"  \\item \\textbf{{Mean-of-ratios, corpus, and prior BPB.}} Across the identical {n_bpb}-task "
        f"intersection carrying all three variants (Figure~\\ref{{fig:modelcmp_bpb_idk}}(a) and "
        f"Table~\\ref{{tab:modelcmp}}), Prelude~9B outperforms Apertus~1.5~8B, OLMo~3~7B, Llama~3.1~8B, "
        f"and Marin~8B on every variant. The three variants re-order the top three models: "
        f"mean-of-ratios BPB leaves Prelude~9B, EuroLLM~1.5~9B, and Qwen~3.5~9B within $0.003$ bpb of "
        f"one another; corpus BPB places EuroLLM~1.5~9B narrowly ahead of Prelude~9B and Qwen~3.5~9B; "
        f"and prior BPB (which removes the per-task answer-length confound under the shared "
        f"$\\mu = 111$-byte prior~\\cite{{burns2026priorbpb}}) recovers the accuracy ordering, placing "
        f"Qwen~3.5~9B and Prelude~9B ahead of EuroLLM~1.5~9B (Table~\\ref{{tab:modelcmp}}).\n"
        "  \\item \\textbf{IDK calibration across base models.} Figure~\\ref{fig:modelcmp_bpb_idk}(b) "
        "shows that the over-confident guessing documented for Prelude~9B in Section~\\ref{sec:idk} is "
        "shared across base-model families: every evaluated model scores negative DCS on "
        "\\texttt{ARC\\_IDK}, \\texttt{GoldenSwag\\_IDK}, and \\texttt{MMLU\\_PRO\\_IDK}, and six of "
        "seven score negative on \\texttt{MMLU\\_IDK} (only Qwen~3.5~9B crosses above zero). Within "
        "this group, Prelude~9B ranks second overall on \\texttt{GoldenSwag\\_IDK} and "
        "\\texttt{MMLU\\_PRO\\_IDK}.\n"
        "\\end{itemize}\n\n"
        f"{fig_cap_block}\n"
        f"{fig_bi_block}\n"
        f"{tab_tex}\n"
    )
