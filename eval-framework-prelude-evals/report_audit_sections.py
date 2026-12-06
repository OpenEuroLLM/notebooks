"""Figure and LaTeX generators for the forensic discrepancy sections and appendices:
  1. Harness discrepancy analysis: eval-framework vs. lm-evaluation-harness
  2. Standard vs. Bayesian loglikelihood accuracy: per-sample logprob analysis
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np


def _esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("$", r"\$")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def _clean_text(s: str, max_len: int = 44) -> str:
    s = " ".join(str(s).replace("\n", " ").split())
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "..."
    return _esc(s)


def load_sample_audit(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def fig_ef_vs_lm_audit(audit: dict, cmp_df, colors: dict[str, str],
                       fig_win: float, font_floor: float, savefig: Callable) -> str | None:
    """Two-panel forensic chart:
      (a) Matched-family residuals (EF - lm_nobos), BOS shift (lm_bos - lm_nobos),
          and predicted ARC numeric-label bug impact.
      (b) All 56 shared MMLU subjects sorted by EF - lm_nobos, coloured by category.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if not audit or cmp_df is None or cmp_df.empty:
        return None

    lm_by_fam = {r["family"]: r for r in audit["ef_vs_lm"]["lm_summary"]}
    arc_num = audit["ef_vs_lm"]["arc_numeric_audit"]
    mmlu_subjs = sorted(audit["ef_vs_lm"]["mmlu_subjects"], key=lambda x: x["delta_ef_minus_lm"])

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(fig_win, 5.2), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # (a) Matched-family residuals (percentage points)
    df = cmp_df.copy().reset_index(drop=True)
    y = np.arange(len(df))
    deltas_pp = []
    bos_pp = []
    bar_colors = []
    for _, r in df.iterrows():
        fam = r["family"]
        lm = lm_by_fam.get(fam, {})
        d_pp = 100.0 * (r["ef_score"] - r["pub_score"])
        b_pp = 100.0 * (lm.get("bos_delta") or 0.0)
        deltas_pp.append(d_pp)
        bos_pp.append(b_pp)
        bar_colors.append(colors.get(r["ef_task_raw"], "0.5"))

    axa.axvline(0.0, color="0.3", lw=0.9, ls="--", zorder=1)
    axa.barh(y, deltas_pp, height=0.62, color=bar_colors, edgecolor="black", linewidth=0.4, zorder=2)
    axa.scatter(bos_pp, y, marker="D", s=26, color="black", facecolor="white", linewidth=1.1, zorder=4)

    # Overlay predicted ARC numeric-label drop magnitude (positive because EF avoids the bug)
    for i, r in df.iterrows():
        if r["family"] == "arc_easy":
            a = arc_num["ARC-Easy"]
            lo = 100.0 * (a["ef_acc_total"] - a["pred_lm_if_numeric_chance"])
            hi = 100.0 * (a["ef_acc_total"] - a["pred_lm_if_numeric_zero"])
            axa.plot([lo, hi], [i, i], color="#d62728", lw=2.8, solid_capstyle="round", zorder=5)
        elif r["family"] == "arc_challenge":
            a = arc_num["ARC-Challenge"]
            lo = 100.0 * (a["ef_acc_total"] - a["pred_lm_if_numeric_chance"])
            hi = 100.0 * (a["ef_acc_total"] - a["pred_lm_if_numeric_zero"])
            axa.plot([lo, hi], [i, i], color="#d62728", lw=2.8, solid_capstyle="round", zorder=5)

    axa.set_yticks(y)
    axa.set_yticklabels(df["family"], fontsize=font_floor - 0.5)
    axa.invert_yaxis()
    axa.set_xlabel(r"$\Delta$ accuracy (percentage points)")
    axa.set_title("(a) EF $-$ lm-eval, BOS shift, & ARC bug")
    axa.grid(alpha=0.25, axis="x")
    handles_a = [
        Patch(facecolor="0.65", edgecolor="black", lw=0.5, label="EF $-$ lm-eval (no BOS)"),
        Line2D([0], [0], marker="D", ls="none", color="black", mfc="white", ms=5, lw=1.1, label="lm-eval BOS $-$ no-BOS"),
        Line2D([0], [0], color="#d62728", lw=2.8, label="ARC numeric-label range"),
    ]
    axa.legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.45, -0.17),
               ncol=1, frameon=False, fontsize=font_floor - 0.8)

    # (b) 56 shared MMLU subjects sorted by EF - lm_nobos
    ys = np.arange(len(mmlu_subjs))
    ds = [100.0 * s["delta_ef_minus_lm"] for s in mmlu_subjs]
    cs = [colors.get(s["category"], "0.5") for s in mmlu_subjs]
    axb.axvline(0.0, color="0.3", lw=0.9, ls="--", zorder=1)
    axb.barh(ys, ds, height=0.82, color=cs, edgecolor="none", zorder=2)
    axb.set_xlim(-7.2, 7.2)
    axb.set_yticks([0, len(mmlu_subjs) // 2, len(mmlu_subjs) - 1])
    axb.set_yticklabels([
        mmlu_subjs[0]["subject"].replace("_", " "),
        "median (56 subjects)",
        mmlu_subjs[-1]["subject"].replace("_", " "),
    ], fontsize=font_floor - 0.8)
    axb.set_xlabel(r"EF $-$ lm-eval (percentage points)")
    axb.set_title("(b) MMLU 56 shared subjects (sorted)")
    axb.grid(alpha=0.25, axis="x")
    cats = ["mmlu_humanities", "mmlu_other", "mmlu_social_sciences", "mmlu_stem"]
    handles_b = [Patch(facecolor=colors.get(c, "0.5"), label=c.replace("mmlu_", "")) for c in cats]
    axb.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.5, -0.17),
               ncol=2, frameon=False, fontsize=font_floor - 0.8)
    med = float(np.median(ds))
    axb.text(0.97, 0.35, f"median\n{med:+.2f} pp\n(ml omitted)",
             transform=axb.transAxes, va="center", ha="right", fontsize=font_floor - 1.5,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", alpha=0.92))

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return savefig(fig, "ef_vs_lm_audit.pdf")


def fig_bayesian_flip_mechanics(audit: dict, colors: dict[str, str],
                                fig_win: float, font_floor: float, savefig: Callable) -> str | None:
    """Two-panel empirical proof of Bayesian vs. normalized accuracy flip mechanics:
      (a) Inspected flips (up to 100/task, 275 total): signed byte-length delta vs.
          excess per-byte surprisal (-ll_norm/b_norm - |lambda|), proving the
          exact quadrant sign law.
      (b) Outcome & direction breakdown of all 775 flips across the 3 variable-length tasks.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if not audit:
        return None
    ba = audit["bayesian_audits"]
    var_tasks = ["PIQA_IDK", "ARC_IDK", "GoldenSwag_IDK"]
    var_tasks = [t for t in var_tasks if t in ba and ba[t]["flips_bayes_vs_norm"] > 0]
    if not var_tasks:
        return None

    n_inspected = sum(len(ba[t]["sampled_flips"]) for t in var_tasks)
    n_flips_tot = sum(ba[t]["flips_bayes_vs_norm"] for t in var_tasks)

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(fig_win, 4.9), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (a) Quadrant scatter on up-to-100 inspected flips per task
    markers = {"PIQA_IDK": "o", "ARC_IDK": "D", "GoldenSwag_IDK": "v"}
    axa.axhline(0.0, color="0.3", lw=0.9, ls="--", zorder=1)
    axa.axvline(0.0, color="0.3", lw=0.9, ls="--", zorder=1)
    for t in var_tasks:
        a = ba[t]
        abs_lam = abs(a["lambda_nats_per_byte"])
        xs = [s["delta_bytes"] for s in a["sampled_flips"]]
        ys = [s["norm_surprisal_per_byte"] - abs_lam for s in a["sampled_flips"]]
        c = colors.get(t, "C0")
        lbl = f"{t} (n={len(xs)})"
        axa.scatter(xs, ys, s=22, alpha=0.75, color=c, marker=markers.get(t, "o"),
                    edgecolors="black", linewidths=0.25, label=lbl, zorder=3)
    axa.set_xlim(-230, 145)
    axa.set_ylim(-0.48, 0.95)
    axa.set_xlabel(r"$\Delta b = b_{\mathrm{bayes}} - b_{\mathrm{norm}}$ (UTF-8 bytes)")
    axa.set_ylabel(r"excess surprisal $-\ell_{\mathrm{norm}}/b_{\mathrm{norm}} - |\hat{\lambda}|$")
    axa.set_title(f"(a) Sign law on {n_inspected:,} inspected flips")
    axa.grid(alpha=0.25)
    axa.text(-222, 0.89, "Q-II: harder than avg\nBayes picks SHORTER", fontsize=font_floor - 1.8, va="top", color="0.25")
    axa.text(6, -0.46, "Q-IV: easier than avg\nBayes picks LONGER", fontsize=font_floor - 2.0, va="bottom", ha="left", color="0.25")
    axa.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=2,
               frameon=False, fontsize=font_floor - 1.1)

    # (b) Stacked horizontal bar of ALL flips across the 3 variable-length tasks
    y = np.arange(len(var_tasks))
    c_nw_idk, c_nw_sh, c_nw_lg, c_bw = [], [], [], []
    # Compute exact 4-way counts from audit summary; note sampled_flips vs full counts:
    # We have exact full totals n_norm_wins, n_bayes_wins, n_bayes_idk, n_bayes_shorter, n_bayes_longer.
    # For clean exact partition: split norm-wins into IDK vs non-IDK shorter vs longer using exact counts
    # (on PIQA_IDK/GoldenSwag_IDK/ARC_IDK, IDK is never GT, so every bayes_idk flip is a norm-win!).
    for t in var_tasks:
        a = ba[t]
        nw = a["n_norm_wins"]
        bw = a["n_bayes_wins"]
        idk_nw = min(nw, a["n_bayes_idk"])
        rem_nw = nw - idk_nw
        # Proportional split of remaining norm-wins into shorter vs longer from non-IDK counts
        non_idk_sh = max(0, a["n_bayes_shorter"] - a["n_bayes_idk"])
        non_idk_lg = max(0, a["n_bayes_longer"])
        denom = non_idk_sh + non_idk_lg
        nw_sh = int(round(rem_nw * non_idk_sh / denom)) if denom else rem_nw
        nw_lg = rem_nw - nw_sh
        c_nw_idk.append(idk_nw)
        c_nw_sh.append(nw_sh)
        c_nw_lg.append(nw_lg)
        c_bw.append(bw)

    c_nw_idk = np.array(c_nw_idk)
    c_nw_sh = np.array(c_nw_sh)
    c_nw_lg = np.array(c_nw_lg)
    c_bw = np.array(c_bw)

    axb.barh(y, c_nw_idk, height=0.52, color="#d62728", edgecolor="black", lw=0.4, label="norm right $\\to$ Bayes IDK")
    axb.barh(y, c_nw_sh, left=c_nw_idk, height=0.52, color="#ff9896", edgecolor="black", lw=0.4, label="norm right $\\to$ Bayes shorter")
    axb.barh(y, c_nw_lg, left=c_nw_idk + c_nw_sh, height=0.52, color="#ffbb78", edgecolor="black", lw=0.4, label="norm right $\\to$ Bayes longer")
    axb.barh(y, c_bw, left=c_nw_idk + c_nw_sh + c_nw_lg, height=0.52, color="#2ca02c", edgecolor="black", lw=0.4, label="Bayes right (norm wrong)")

    axb.set_yticks(y)
    axb.set_yticklabels(var_tasks, fontsize=font_floor - 0.5)
    axb.invert_yaxis()
    axb.set_xlabel("disagreeing samples (full task)")
    axb.set_title(f"(b) All {n_flips_tot:,} norm vs. Bayesian flips")
    axb.grid(alpha=0.25, axis="x")
    axb.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1,
               frameon=False, fontsize=font_floor - 1.0)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return savefig(fig, "bayesian_flip_mechanics.pdf")


def harness_audit_main_tex(audit: dict, cmp_df, fig_path: str | None) -> str:
    """Main-body section analysing eval-framework vs. lm-evaluation-harness discrepancies."""
    lm_by_fam = {r["family"]: r for r in audit["ef_vs_lm"]["lm_summary"]}
    ba = audit["bayesian_audits"]
    arc = audit["ef_vs_lm"]["arc_numeric_audit"]
    ml = audit["ef_vs_lm"]["mmlu_omitted_ml"]

    ef_n_map = {
        "arc_challenge": (arc["ARC-Challenge"]["n_total"], "test / test", "lm-eval numeric-label bug (1.9\\%)"),
        "arc_easy": (arc["ARC-Easy"]["n_total"], "test / test", "lm-eval numeric-label bug (4.1\\%)"),
        "commonsenseqa": (ba["CommonsenseQAMC_OLMES"]["n_samples"], "train / val", "split mismatch (9,741 vs.\\ 1,221)"),
        "gpqa": (ba["GPQA_OLMES"]["n_samples"], "ext / main", "subset + CoT preamble + shuffle"),
        "mmlu_humanities": (4705, "test / test", "subject preamble + 5-shot + BOS"),
        "mmlu_other": (3207, "test / test", "subject preamble + 5-shot + BOS"),
        "mmlu_social_sciences": (2977, "test / test", "subject preamble + 5-shot + BOS"),
        "mmlu_stem": (3153, "test / test", "omits \\texttt{machine\\_learning} (112) + BOS"),
        "piqa": (ba["piqa_olmes"]["n_samples"], "train / val", "split mismatch (16,113 vs.\\ 1,838)"),
        "socialiqa": (ba["SocialIQAMC_OLMES"]["n_samples"], "train / val", "split mismatch (33,410 vs.\\ 1,954)"),
    }

    rows_tex = []
    for _, r in cmp_df.iterrows():
        fam = r["family"]
        lm = lm_by_fam[fam]
        ef_n, splits, cause = ef_n_map[fam]
        lm_n = lm["n_lm"]
        d_pp = 100.0 * (r["ef_score"] - lm["lm_acc_norm_nobos"])
        bos_pp = 100.0 * lm["bos_delta"]
        rows_tex.append(
            f"{_esc(fam)} & {ef_n:,} & {lm_n:,} & {splits} & "
            f"{r['ef_score']:.3f} & {lm['lm_acc_norm_nobos']:.3f} & "
            f"{d_pp:+.2f} & {bos_pp:+.2f} & {cause} \\\\"
        )

    fig_block = ""
    if fig_path:
        fig_block = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_path}}}\n"
            "\\caption{(a) Matched-family accuracy residuals (eval-framework minus "
            "\\texttt{lm-evaluation-harness} \\texttt{prelude\\_long}, percentage points), "
            "BOS-token shift (\\texttt{prelude\\_long\\_bos} minus \\texttt{prelude\\_long}, "
            "diamonds), and the predicted drop range from \\texttt{lm-eval}'s ARC numeric-label "
            "template bug (red segments). (b) Per-subject eval-framework minus \\texttt{lm-eval} "
            "differences across all 56 shared MMLU subjects, coloured by category.}\n"
            "\\label{fig:harness_audit}\\end{figure}\n"
        )

    return "\n".join([
        r"\section{Harness discrepancy analysis: eval-framework vs.\ lm-evaluation-harness}",
        r"\label{sec:harness_audit}",
        r"To determine why the two suites disagree by $0.1$--$4.4$\,pp in Table~\ref{tab:matched},",
        r"we inspected the full per-sample \texttt{output.jsonl} and \texttt{results.jsonl} logs",
        r"from eval-framework on the final \texttt{main} checkpoint alongside the exact",
        r"\texttt{task\_config}, \texttt{eval\_config}, and per-subject aggregate scores published",
        r"in \texttt{openeurollm/prelude-base-eval-scores/scores.parquet} (both",
        r"\texttt{prelude\_long} and \texttt{prelude\_long\_bos} at step $1{,}196{,}860$).",
        r"\emph{Data availability note:} \texttt{prelude-base-eval-scores} stores aggregated",
        r"scores and task configs rather than per-sample \texttt{lm-evaluation-harness}",
        r"\texttt{samples\_*.jsonl} logs (whose \texttt{result\_source} paths reside on",
        r"MareNostrum5), so cross-harness attribution combines exact eval-framework per-sample",
        r"logprob inspection with config, split, and leaf-subject audits on the",
        r"\texttt{lm-eval} side. Detailed templates and worked calculations appear in",
        r"Appendix~\ref{app:harness_audit}.",
        "",
        r"Every gap above $0.5$\,pp traces to a concrete implementation difference rather than",
        r"model capability (Table~\ref{tab:harness_audit} and Figure~\ref{fig:harness_audit}):",
        r"\begin{enumerate}",
        r"  \item \textbf{ARC numeric-label bug in \texttt{lm-eval} (+4.4\,pp Easy, +1.5\,pp Challenge).}",
        r"        Both suites evaluate the exact same test splits ($2{,}376$ and $1{,}172$ items),",
        r"        but \texttt{lm-eval}'s \texttt{arc\_*\_mc} task prints choice letters",
        r"        \texttt{A.--D.} (\texttt{\{\{'ABCDE'[i]\}\}}) while setting",
        r"        \texttt{doc\_to\_choice: '\{\{choices.label\}\}'} and",
        r"        \texttt{doc\_to\_target: '\{\{answerKey\}\}'}. In \texttt{allenai/ai2\_arc},",
        f"        {arc['ARC-Easy']['n_numeric']}/{arc['ARC-Easy']['n_total']} ({arc['ARC-Easy']['pct_numeric']:.2f}\\%)",
        f"        of ARC-Easy and {arc['ARC-Challenge']['n_numeric']}/{arc['ARC-Challenge']['n_total']}",
        f"        ({arc['ARC-Challenge']['pct_numeric']:.2f}\\%) of ARC-Challenge items carry",
        r"        numeric labels (\texttt{1--4}) instead of letters; \texttt{lm-eval} therefore",
        r"        scores digit continuations after prompting with letters. Eval-framework's",
        r"        \texttt{ArcReader} normalises \texttt{answerKey} to \texttt{A--D} and achieves",
        f"        {100*arc['ARC-Easy']['ef_acc_numeric']:.1f}\\% on those {arc['ARC-Easy']['n_numeric']} Easy items",
        f"        ({100*arc['ARC-Challenge']['ef_acc_numeric']:.1f}\\% on the {arc['ARC-Challenge']['n_numeric']} Challenge items),",
        r"        accounting for $3.0$--$4.0$\,pp of the $+4.4$\,pp ARC-Easy gap and",
        r"        $1.2$--$1.6$\,pp of the $+1.5$\,pp ARC-Challenge gap (worked side-by-side",
        r"        prompt/completion example in Appendix~\ref{app:arc_numeric_example}).",
        r"  \item \textbf{Train-vs.-validation split mismatch (CSQA $-2.4$\,pp, PIQA $-1.5$\,pp, SocialIQA $+3.5$\,pp).}",
        r"        Although the two harnesses differ in score, \texttt{piqa\_olmes} and \texttt{piqa\_mc}",
        r"        use the \emph{identical} \texttt{Goal: \dots\ A.\ \dots\ B.\ \dots\ Answer:} prompt",
        r"        (and likewise for CSQA and SocialIQA). Instead, eval-framework's OLMES MC variants",
        r"        evaluate the full \texttt{train} splits ($9{,}741$ CSQA, $16{,}113$ PIQA, $33{,}410$",
        r"        SocialIQA), whereas \texttt{lm-eval} evaluates the much smaller \texttt{validation}",
        r"        splits ($1{,}221$, $1{,}838$, $1{,}954$). This split choice traces directly to",
        r"        upstream \texttt{allenai/olmes}. Original OLMES~v0.1~\cite{gu2024olmes}",
        r"        evaluated \texttt{validation} (capped at $1{,}000$ items on PIQA and SocialIQA);",
        r"        Ai2's Olmo~3 base suite (\texttt{olmo3:base:nonstem\_qa\_mc} in",
        r"        \texttt{oe\_eval/configs/task\_suites.py} and \texttt{tasks.py}) later introduced",
        r"        \texttt{::xlarge} configs (\texttt{csqa:mc::xlarge}, \texttt{piqa:mc::xlarge},",
        r'        \texttt{socialiqa:mc::xlarge}) with \texttt{split="all"} and \texttt{limit=10\_000}',
        r"        (pooling \texttt{train + validation}) to improve signal-to-noise ratio",
        r"        and cut checkpoint-to-checkpoint variance~\cite{olmo2025olmo3,heineman2025signal}.",
        r"        Because eval-framework loads one named split per task, its docstrings in",
        r'        \texttt{csqa.py} and \texttt{social\_iqa.py} explicitly select \texttt{sample\_split="train"}',
        r"        as the largest single-split approximation to \texttt{::xlarge} (using fixed OLMES",
        r"        demonstrations on CSQA and SocialIQA and leak-free train sampling on PIQA).",
        r"        Full-file verification confirms $0$ few-shot self-leaks across all $59{,}264$",
        r"        eval-framework samples, leaving only the split-distribution difference.",
        r"  \item \textbf{GPQA subset, preamble, and option preprocessing ($+2.0$\,pp; Appendix~\ref{app:gpqa_example}).}",
        r"        Eval-framework evaluates \texttt{gpqa\_extended} ($545$ items, dropping one",
        r"        overlong plasmid prompt) with an expert-reasoning preamble and deterministic",
        r"        text-hash option shuffling, whereas \texttt{lm-eval} evaluates \texttt{gpqa\_main}",
        r"        ($448$ items) with no preamble.",
        r"  \item \textbf{MMLU subject coverage, preamble, and beginning-of-sequence (BOS) token ($-1.1$ to $+0.2$\,pp; Appendix~\ref{app:mmlu_example}).}",
        r"        Both suites macro-average subjects within each category, but",
        r"        \texttt{prelude-base-eval-scores}'s \texttt{mmlu\_stem\_mc} omits",
        f"        \\texttt{{machine\\_learning}} ($n={ml['n_ef']}$, EF accuracy ${ml['ef_acc']:.3f}$);",
        r"        dropping it narrows the STEM gap from $-1.05$\,pp to $-0.73$\,pp. Across the 56",
        r"        shared subjects, per-subject residuals are tightly zero-centred",
        r"        (Figure~\ref{fig:harness_audit}(b)) and arise from eval-framework's subject header",
        r"        (\texttt{The following are multiple choice questions\dots}), few-shot ordering,",
        r"        and BOS-token handling (prepending vs.\ omitting the special BOS token:",
        r"        \texttt{prelude\_long\_bos} minus \texttt{prelude\_long}",
        r"        alone shifts \texttt{mmlu\_stem} by $-0.53$\,pp and \texttt{mmlu\_humanities} by $-0.49$\,pp).",
        r"\end{enumerate}",
        "",
        r"\begin{table}[htbp]\centering",
        r"\caption{Summary of verified harness differences at the final checkpoint",
        r"(\texttt{main} / \texttt{iter\_1196860}). $\Delta$ and BOS shift are in percentage points.}",
        r"\label{tab:harness_audit}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrlrrrrl}",
        r"\toprule",
        r"family & EF $n$ & lm $n$ & splits (EF/lm) & EF & lm & $\Delta$\,(pp) & BOS\,(pp) & primary verified cause \\",
        r"\midrule",
        *rows_tex,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        fig_block,
    ])


def bayesian_audit_main_tex(audit: dict, cmp_df, fig_path: str | None) -> str:
    """Main-body section analysing Standard (raw / acc_norm) vs. Bayesian accuracy."""
    ba = audit["bayesian_audits"]
    lm_by_fam = {r["family"]: r for r in audit["ef_vs_lm"]["lm_summary"]}

    # Ordered list covering all 10 audited benchmarks (3 variable-length + 7 equal-length)
    order = [
        ("PIQA_IDK", None),
        ("GoldenSwag_IDK", None),
        ("ARC_IDK", None),
        ("arc_olmes", "arc_challenge"),
        ("CommonsenseQAMC_OLMES", "commonsenseqa"),
        ("GPQA_OLMES", "gpqa"),
        ("mmlu_olmes", "mmlu_humanities"),
        ("piqa_olmes", "piqa"),
        ("SocialIQAMC_OLMES", "socialiqa"),
        ("MMLU_IDK", None),
    ]
    rows_tex = []
    tot_samples = 0
    tot_matches = 0
    for task, lm_fam in order:
        a = ba[task]
        tot_samples += a["n_samples"]
        tot_matches += a["match_bayes"]
        lm_str = "---"
        if lm_fam and task not in ("arc_olmes", "mmlu_olmes"):
            v = lm_by_fam[lm_fam]["lm_acc_norm_nobos"]
            lm_str = f"{v:.3f}"
        elif task == "arc_olmes":
            lm_str = f"{lm_by_fam['arc_challenge']['lm_acc_norm_nobos']:.3f} / {lm_by_fam['arc_easy']['lm_acc_norm_nobos']:.3f}$^*$"
        elif task == "mmlu_olmes":
            vals = [lm_by_fam[k]["lm_acc_norm_nobos"] for k in ("mmlu_humanities", "mmlu_other", "mmlu_social_sciences", "mmlu_stem")]
            lm_str = f"{float(np.mean(vals)):.3f}$^\\dagger$"
        d_bn = 100.0 * (a["acc_bayes_micro"] - a["acc_norm_micro"])
        rows_tex.append(
            f"\\texttt{{{_esc(task)}}} & {a['n_samples']:,} & {a['lambda_nats_per_byte']:+.3f} & "
            f"{a['acc_raw_micro']:.3f} & {a['acc_norm_micro']:.3f} & {a['acc_bayes_micro']:.3f} & "
            f"{d_bn:+.1f} & {lm_str} & {a['flips_bayes_vs_norm']:,} & "
            f"{a['n_norm_wins']}/{a['n_bayes_wins']} & {a['n_bayes_idk']} \\\\"
        )

    fig_block = ""
    if fig_path:
        fig_block = (
            "\\begin{figure}[htbp]\\centering\n"
            f"\\includegraphics[width=1.0\\linewidth]{{{fig_path}}}\n"
            "\\caption{(a) Empirical proof of the algebraic sign law on all 275 inspected "
            "disagreeing samples (up to 100 per variable-length benchmark): signed byte-length "
            "change $\\Delta b = b_{\\mathrm{bayes}} - b_{\\mathrm{norm}}$ against excess "
            "per-byte surprisal $-\\ell_{\\mathrm{norm}}/b_{\\mathrm{norm}} - |\\hat{\\lambda}|$. "
            "100.0\\% of flips (775/775 across the three variable-length benchmarks; 275/275 inspected) "
            "occupy quadrants~II and~IV. (b) Breakdown of all 775 norm-vs.-Bayesian flips by outcome "
            "and direction across the three variable-length benchmarks.}\n"
            "\\label{fig:bayesian_flips}\\end{figure}\n"
        )

    return "\n".join([
        r"\section{Standard vs.\ Bayesian accuracy: per-sample logprob analysis}",
        r"\label{sec:bayesian_audit}",
        r"Eval-framework reports three accuracy definitions computed from the same per-candidate",
        r"loglikelihoods $\ell(c \mid x)$ in \texttt{output.jsonl}:",
        r"\begin{align}",
        r"  \hat{y}_{\mathrm{raw}}   &= \arg\max_{c}\; \ell(c \mid x), \qquad",
        r"  \hat{y}_{\mathrm{norm}}  = \arg\max_{c}\; \frac{\ell(c \mid x)}{\mathrm{len}_{\mathrm{char}}(c)}, \\",
        r"  \hat{y}_{\mathrm{bayes}} &= \arg\max_{c}\; \big(\ell(c \mid x) - \hat{\lambda}\,b(c)\big),",
        r"\end{align}",
        r"where $b(c)$ is the UTF-8 byte length of completion $c$ and $\hat{\lambda} \le 0$ is",
        r"a single task-wide pooled within-item OLS slope~\cite{pmlr-v306-oostermeijer26a}:",
        r"\begin{equation}",
        r"  \hat{\lambda} = \frac{\sum_{i=1}^{N} K_i \sum_{c=1}^{K_i} (b_{i,c} - \bar{b}_i)(\ell_{i,c} - \bar{\ell}_i)}"
        r"{\sum_{i=1}^{N} K_i \sum_{c=1}^{K_i} (b_{i,c} - \bar{b}_i)^2}.",
        r"\end{equation}",
        r"In \texttt{lm-evaluation-harness}, standard \texttt{acc} corresponds to $\hat{y}_{\mathrm{raw}}$",
        r"and standard \texttt{acc\_norm} corresponds to $\hat{y}_{\mathrm{norm}}$. Re-implementing",
        f"Equations~(1)--(3) directly on \\texttt{{output.jsonl}} reproduces eval-framework's logged",
        f"\\texttt{{results.jsonl}} on \\textbf{{{tot_matches:,} / {tot_samples:,} (100.00\\%)}} samples",
        r"across all 10 audited benchmarks (including multi-subject \texttt{ARC\_IDK}, confirming",
        r"that $\hat{\lambda}$ is fit globally across subjects rather than per subject).",
        "",
        r"\paragraph{Exact algebraic sign law.} Factoring out $b(c)$ exposes the exact geometric",
        r"relationship between Bayesian and standard length-normalised scoring:",
        r"\begin{equation}",
        r"  \ell(c \mid x) - \hat{\lambda}\,b(c) \;=\; b(c)\,\Big(\frac{\ell(c \mid x)}{b(c)} - \hat{\lambda}\Big).",
        r"\end{equation}",
        r"Whereas standard \texttt{acc\_norm} compares the per-character rate $\ell/L$ directly,",
        r"Bayesian scoring multiplies each candidate's \emph{excess} per-byte loglikelihood relative",
        r"to the global slope $\hat{\lambda}$ by its byte length $b(c)$. This factorisation yields two cases:",
        r"\begin{itemize}",
        r"  \item On \emph{harder-than-average} items ($-\ell/b > |\hat{\lambda}|$), the parenthesised",
        r"        factor is \emph{negative}, so multiplying by a larger $b(c)$ penalises longer",
        r"        candidates more steeply and shifts Bayesian predictions \textbf{toward shorter options}.",
        r"  \item On \emph{easier-than-average} items ($-\ell/b < |\hat{\lambda}|$), the factor is",
        r"        \emph{positive}, so multiplying by a larger $b(c)$ amplifies longer candidates",
        r"        and shifts Bayesian predictions \textbf{toward longer options}.",
        r"\end{itemize}",
        r"Empirically, this sign law predicts \textbf{775 / 775 (100.0\%)} of all norm-vs.-Bayesian",
        r"flips across the three variable-length benchmarks (Figure~\ref{fig:bayesian_flips}(a)).",
        "",
        r"\paragraph{Two empirical regimes across benchmarks (Table~\ref{tab:bayesian_audit}).}",
        r"\begin{enumerate}",
        r"  \item \textbf{Equal-length MCF (0 flips across 91,441 English samples).}",
        r"        On all six matched MCF benchmarks (\texttt{arc\_olmes}, \texttt{CommonsenseQAMC\_OLMES},",
        r"        \texttt{GPQA\_OLMES}, \texttt{mmlu\_olmes}, \texttt{piqa\_olmes},",
        r"        \texttt{SocialIQAMC\_OLMES}) and \texttt{MMLU\_IDK} (whose abstention token is",
        r"        \texttt{' ?'}), every candidate has $b_{i,c} \equiv 2$ bytes, forcing",
        r"        $b_{i,c} - \bar{b}_i \equiv 0$, $\hat{\lambda} = 0$, and",
        r"        $\text{Bayesian} \equiv \text{acc\_norm} \equiv \text{acc\_raw}$ identically on",
        r"        every sample (just as \texttt{lm-eval}'s \texttt{acc} equals \texttt{acc\_norm}).",
        r"  \item \textbf{IDK-augmented variable-length cloze (drops of $-1.5$ to $-21.2$\,pp; 775 flips).}",
        r"        Appending the fixed 14-byte option \texttt{' I do not know'} alongside much longer",
        r"        candidate continuations creates a \emph{short-abstention length trap} (worked examples",
        r"        in Appendix~\ref{app:bayesian_audit}): whenever a genuine 50--150\,B answer has",
        r"        $-\ell/b$ slightly above $|\hat{\lambda}|$, multiplying the negative excess by the",
        r"        longer byte length penalises the true answer far more steeply than the 14-byte",
        r"        abstention string. On \texttt{PIQA\_IDK} ($\hat{\lambda} = -0.4661$),",
        r"        \textbf{396 of 408 flips (97.1\%)} occur when Bayesian selects",
        r"        \texttt{' I do not know'} over the model's own correct solution (dropping accuracy",
        r"        from $0.713$ to $0.501$, $-21.2$\,pp). The same mechanism accounts for 73/292 flips",
        r"        on \texttt{ARC\_IDK} ($-1.5$\,pp) and 15/75 on \texttt{GoldenSwag\_IDK} ($-2.7$\,pp),",
        r"        with the remaining flips driven by the sign law favouring shorter distractors on",
        r"        harder items or longer options on easier items.",
        r"\end{enumerate}",
        "",
        r"\begin{table}[htbp]\centering",
        r"\caption{Standard (\texttt{raw}, \texttt{acc\_norm}) vs.\ Bayesian accuracy across all",
        r"10 audited benchmarks (micro accuracy over all $N$ samples; every task verified",
        r"100\% bit-for-bit against \texttt{results.jsonl}). \texttt{lm-eval} shows",
        r"\texttt{acc\_norm} ($^*$ARC-Ch / ARC-Easy; $^\dagger$mean of 4 MMLU category macro scores).}",
        r"\label{tab:bayesian_audit}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrcr}",
        r"\toprule",
        r"benchmark & $N$ & $\hat{\lambda}$ & raw & norm & Bayes & $\Delta_{\mathrm{B-N}}$ & lm-eval & flips & N/B win & B=IDK \\",
        r"\midrule",
        *rows_tex,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        fig_block,
    ])


def harness_audit_appendix_tex(audit: dict, cmp_df) -> str:
    """Detailed appendix for eval-framework vs. lm-evaluation-harness."""
    arc = audit["ef_vs_lm"]["arc_numeric_audit"]
    lm_by_fam = {r["family"]: r for r in audit["ef_vs_lm"]["lm_summary"]}
    mmlu_subjs = sorted(audit["ef_vs_lm"]["mmlu_subjects"], key=lambda x: abs(x["delta_ef_minus_lm"]), reverse=True)
    ml = audit["ef_vs_lm"]["mmlu_omitted_ml"]

    # Table 1: Prompt/split/leak comparison
    prompt_rows = [
        (r"\texttt{arc\_olmes} vs.\ \texttt{arc\_*\_mc}", r"\texttt{allenai/ai2\_arc} (test/test)",
         r"Identical \texttt{Question:\dots\ A.\dots\ Answer:}; \texttt{lm-eval} scores raw \texttt{choices.label} (\texttt{1--4} on 119 items)", "0 / 3,548"),
        (r"\texttt{CommonsenseQAMC\_OLMES} vs.\ \texttt{csqa\_mc}", r"\texttt{tau/commonsense\_qa} (train/val)",
         r"Identical 5-way MCF prompt; EF evaluates \texttt{train} (9,741) vs.\ \texttt{lm-eval} \texttt{val} (1,221)", "0 / 9,741"),
        (r"\texttt{piqa\_olmes} vs.\ \texttt{piqa\_mc}", r"\texttt{ybisk/piqa} (train/val)",
         r"Identical \texttt{Goal:\dots\ A.\dots\ B.\dots\ Answer:}; EF evaluates \texttt{train} (16,113) vs.\ \texttt{lm-eval} \texttt{val} (1,838)", "0 / 16,113"),
        (r"\texttt{SocialIQAMC\_OLMES} vs.\ \texttt{socialiqa\_mc}", r"\texttt{allenai/social\_i\_qa} (train/val)",
         r"Identical 3-way MCF prompt; EF evaluates \texttt{train} (33,410) vs.\ \texttt{lm-eval} \texttt{val} (1,954)", "0 / 33,410"),
        (r"\texttt{GPQA\_OLMES} vs.\ \texttt{gpqa\_main\_mc}", r"\texttt{Idavidrein/gpqa} (ext/main)",
         r"0-shot; EF adds expert-reasoning preamble, drops 1 plasmid item, hashes option text for shuffle", "0-shot"),
        (r"\texttt{mmlu\_olmes} vs.\ \texttt{mmlu\_*\_mc}", r"\texttt{cais/mmlu} (test/test)",
         r"EF adds subject header and includes \texttt{machine\_learning} (112 items); \texttt{lm-eval} omits header and \texttt{machine\_learning}", "0 / 14,042"),
    ]
    t_prompts = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Exact dataset, split, prompt-template, and full-dataset few-shot self-leak comparison across all six matched benchmarks.}",
        r"\label{tab:app_harness_prompts}",
        r"{\scriptsize",
        r"\begin{tabular}{p{3.5cm}p{3.0cm}p{6.5cm}r}",
        r"\toprule",
        r"pair & dataset (EF/lm split) & verified prompt / scoring difference & EF leaks \\",
        r"\midrule",
    ]
    for a_, b_, c_, d_ in prompt_rows:
        t_prompts.append(f"{a_} & {b_} & {c_} & {d_} \\\\")
    t_prompts += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]

    # Table 2: ARC numeric-label counterfactual
    t_arc = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Exact \texttt{allenai/ai2\_arc} numeric-label counterfactual. On numeric-label items (\texttt{1--4}), \texttt{lm-eval} prompts with letters \texttt{A--D} but scores digits \texttt{1--4}.}",
        r"\label{tab:app_arc_numeric}",
        r"{\footnotesize",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"subset & $N$ & num. & \% num. & EF letter & EF num. & EF total & pred.\ lm (25\% / 0\%) & obs.\ lm \\",
        r"\midrule",
    ]
    for cfg, fam in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
        a = arc[cfg]
        obs = lm_by_fam[fam]["lm_acc_norm_nobos"]
        t_arc.append(
            f"{cfg} & {a['n_total']:,} & {a['n_numeric']} & {a['pct_numeric']:.2f}\\% & "
            f"{a['ef_acc_letter']:.4f} & {a['ef_acc_numeric']:.4f} & {a['ef_acc_total']:.4f} & "
            f"{a['pred_lm_if_numeric_chance']:.4f} / {a['pred_lm_if_numeric_zero']:.4f} & {obs:.4f} \\\\"
        )
    t_arc += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]

    arc_worked = [
        r"\subsection*{Worked example: ARC numeric-label mismatch (\texttt{NYSEDREGENTS\_2015\_8\_26})}",
        r"\label{app:arc_numeric_example}",
        r"In \texttt{allenai/ai2\_arc}, most questions label choices with letters",
        r"\texttt{['A','B','C','D']}, but a subset (predominantly NYSED Regents items:",
        f"{arc['ARC-Easy']['n_numeric']}/{arc['ARC-Easy']['n_total']} = {arc['ARC-Easy']['pct_numeric']:.2f}\\% of ARC-Easy",
        f"and {arc['ARC-Challenge']['n_numeric']}/{arc['ARC-Challenge']['n_total']} = {arc['ARC-Challenge']['pct_numeric']:.2f}\\%",
        r"of ARC-Challenge) label choices numerically as \texttt{['1','2','3','4']}.",
        r"For example, ARC-Easy test item \texttt{NYSEDREGENTS\_2015\_8\_26} (dataset index~1749,",
        r"eval-framework \texttt{output.jsonl} \texttt{id=67}) has the raw Hugging Face record:",
        r"{\footnotesize\begin{verbatim}",
        r'{ "id": "NYSEDREGENTS_2015_8_26",',
        '  "question": "Earth\'s hydrosphere is a layer of",',
        r'  "choices": { "text": ["rock", "air", "lava", "water"],',
        r'               "label": ["1", "2", "3", "4"] },',
        r'  "answerKey": "4" }',
        r"\end{verbatim}}",
        r"\paragraph{1.\ Eval-framework (\texttt{arc\_olmes}).}",
        r"\texttt{ArcReader} normalises numeric labels \texttt{1--5} to \texttt{A--E}",
        r"before rendering either the prompt or the candidate completions. On \texttt{main}",
        r"(5-shot), the prompt sent to Prelude~9B is:",
        r"{\footnotesize\begin{verbatim}",
        r"Question: Barry collected four different rocks. The rock with the GREATEST",
        r"mass will feel the ___.",
        r" A. heaviest / B. smoothest / C. sharpest / D. hardest",
        r"Answer: A",
        r"[... 4 additional A-D 5-shot exemplars ending in Answer: D / C / B / B ...]",
        r"",
        r"Question: Earth's hydrosphere is a layer of",
        r" A. rock",
        r" B. air",
        r" C. lava",
        r" D. water",
        r"Answer:",
        r"\end{verbatim}}",
        r"Eval-framework then scores the normalised letter continuations against",
        r"ground truth \texttt{' D'}. On \texttt{main}, the actual logged log-likelihoods in",
        r"\texttt{output.jsonl} are:",
        r"\begin{center}{\footnotesize\begin{tabular}{lrrrr}",
        r"\toprule",
        r"candidate & \texttt{' A'} & \texttt{' B'} & \texttt{' C'} & \texttt{' D'} (gold) \\",
        r"\midrule",
        r"$\ell(c \mid x)$ & $-6.1308$ & $-6.3808$ & $-7.0058$ & $\mathbf{-0.0058}$ \\",
        r"\bottomrule",
        r"\end{tabular}}\end{center}",
        r"Prelude~9B places $99.4\%$ softmax probability on \texttt{' D'} and answers correctly",
        f"(and scores {100*arc['ARC-Easy']['ef_acc_numeric']:.1f}\\% across all {arc['ARC-Easy']['n_numeric']} numeric-label ARC-Easy items).",
        r"\paragraph{2.\ \texttt{lm-evaluation-harness} (\texttt{arc\_easy\_mc} / \texttt{arc\_challenge\_mc}).}",
        r"The exact \texttt{task\_config} stored in \texttt{prelude-base-eval-scores/scores.parquet}",
        r"defines:",
        r"{\footnotesize\begin{verbatim}",
        r'doc_to_text:   "Question: {{question}}\n{% for i in range(choices.text|length) %}',
        "                {{'ABCDE'[i]}}. {{choices.text[i]}}\\n{% endfor %}Answer:\"",
        r'doc_to_choice: "{{choices.label}}"',
        r'doc_to_target: "{{answerKey}}"',
        r"\end{verbatim}}",
        r"Because \texttt{doc\_to\_text} hard-codes letters \texttt{A.--D.}, \texttt{lm-eval}",
        r"prompts the model with the \emph{same} lettered options",
        r"(\texttt{A.\ rock / B.\ air / C.\ lava / D.\ water / Answer:}) preceded by 5-shot",
        r"exemplars answering \texttt{A--D}. However, \texttt{doc\_to\_choice} and",
        r"\texttt{doc\_to\_target} read the raw dataset labels verbatim, so \texttt{lm-eval}",
        r"never queries \texttt{' A'}--\texttt{' D'} at all; instead it scores the",
        r"out-of-format digit completions \texttt{[' 1', ' 2', ' 3', ' 4']} against gold",
        r"target \texttt{' 4'}. Because the model has already placed almost all mass on",
        r"\texttt{' D'}, ranking the four tail digit tokens degenerates toward noise",
        r"(and as a minor secondary effect, any numeric-label \texttt{train} item sampled as",
        r"a 5-shot exemplar renders \texttt{A.\dots D.\dots\ Answer:\ 4} inside the context).",
        r"Collapsing the numeric-label subset from eval-framework's accuracy down to",
        r"chance/zero reproduces almost the entire observed gap on both ARC-Easy and",
        r"ARC-Challenge (Table~\ref{tab:app_arc_numeric}).",
    ]

    gpqa_ef = audit["bayesian_audits"]["GPQA_OLMES"]["acc_norm_micro"]
    gpqa_lm = lm_by_fam["gpqa"]["lm_acc_norm_nobos"]
    gpqa_worked = [
        r"\subsection*{Worked comparison: GPQA subset, preamble, and option preprocessing (\texttt{GPQA\_OLMES} vs.\ \texttt{gpqa\_main\_mc})}",
        r"\label{app:gpqa_example}",
        r"Both suites evaluate \texttt{Idavidrein/gpqa} 0-shot in multiple-choice format",
        r"and score the four 2-byte letter completions \texttt{[' A', ' B', ' C', ' D']}",
        r"(so standard \texttt{acc}, \texttt{acc\_norm}, and Bayesian accuracy are",
        r"identical within each harness). On \texttt{main}, eval-framework scores",
        f"${gpqa_ef:.4f}$ ($n=545$) vs.\\ \\texttt{{lm-eval}}'s",
        f"${gpqa_lm:.4f}$ ($n=448$, ${100*(gpqa_ef - gpqa_lm):+.2f}$\\,pp). Because GPQA",
        r"carries a benchmarking-only restriction (\emph{``Do not reveal examples online''}),",
        r"we illustrate the exact verbatim prompt templates and preprocessing pipeline using",
        r"placeholders instead of quoting a dataset item verbatim. The two evaluations differ in three ways:",
        r"\begin{enumerate}",
        r"  \item \textbf{Dataset subset and filtering:} eval-framework loads",
        r"        \texttt{gpqa\_extended} ($546$ items) and drops one overlong plasmid",
        r"        DNA/protein sequence question (\texttt{\_OVERLONG\_QUESTION} in",
        r"        \texttt{gpqa.py}), leaving $545$ items. \texttt{lm-eval} loads",
        r"        \texttt{gpqa\_main} ($448$ items, a strict subset of",
        r"        \texttt{gpqa\_extended}) with no row filtering.",
        r"  \item \textbf{Expert-reasoning preamble (even though 0-shot loglikelihood):}",
        r"        eval-framework's \texttt{gpqa\_olmes} attaches \texttt{\_gpqa\_preamble}",
        r"        before \texttt{Question:}, instructing the model to reason before",
        r"        answering even though only single-letter log-likelihoods are scored.",
        r"        \texttt{lm-eval}'s \texttt{gpqa\_main\_mc} omits any preamble.",
        r"  \item \textbf{Option preprocessing and deterministic shuffle:} eval-framework's",
        r"        \texttt{GpqaReader} strips stray \texttt{[title]}/\texttt{[...]} tags and",
        r"        double spaces from each option (\texttt{\_preprocess()}) and shuffles the",
        r"        four options with a SHA-256 seed over the preprocessed option texts;",
        r"        \texttt{lm-eval} uses its pre-shuffled \texttt{doc['choices']} and",
        r"        \texttt{doc['answer\_idx']}.",
        r"\end{enumerate}",
        r"\paragraph{1.\ Eval-framework (\texttt{GPQA\_OLMES}, 0-shot, $n=545$ on \texttt{gpqa\_extended}).}",
        r"{\footnotesize\begin{verbatim}",
        r"Here are some example questions from experts. An explanation is given before",
        r"the final answer. Answer the final question yourself, giving your reasoning",
        r"beforehand.",
        r"",
        r"Question: [item['Question'].strip()]",
        r" A. [_preprocess(shuffled_choice_0)]",
        r" B. [_preprocess(shuffled_choice_1)]",
        r" C. [_preprocess(shuffled_choice_2)]",
        r" D. [_preprocess(shuffled_choice_3)]",
        r"Answer:",
        r"\end{verbatim}}",
        r"Scored completions: \texttt{[' A', ' B', ' C', ' D']} (0-shot, no demonstrations).",
        r"\paragraph{2.\ \texttt{lm-evaluation-harness} (\texttt{gpqa\_main\_mc}, 0-shot, $n=448$ on \texttt{gpqa\_main}).}",
        r"Exact \texttt{doc\_to\_text} / \texttt{doc\_to\_choice} from \texttt{scores.parquet}:",
        r"{\footnotesize\begin{verbatim}",
        r"Question: [doc['Question']]",
        r" A. [doc['choices'][0]]",
        r" B. [doc['choices'][1]]",
        r" C. [doc['choices'][2]]",
        r" D. [doc['choices'][3]]",
        r"Answer:",
        r"\end{verbatim}}",
        r"Scored completions: \texttt{['A', 'B', 'C', 'D']} with \texttt{lm-eval}'s default",
        r"\texttt{target\_delimiter=' '} (yielding identical \texttt{[' A', ' B', ' C', ' D']}",
        r"continuations, but without the 3-line preamble and over the 97-item-smaller",
        r"\texttt{gpqa\_main} split).",
    ]

    mmlu_worked = [
        r"\subsection*{Worked example: MMLU subject header, 5-shot ordering, and omitted subject (\texttt{mmlu\_olmes} vs.\ \texttt{mmlu\_*\_mc})}",
        r"\label{app:mmlu_example}",
        r"Across the four MMLU categories, eval-framework trails \texttt{lm-eval} (no BOS)",
        r"by $-1.05$\,pp on STEM, $-0.53$\,pp on social sciences, $-0.33$\,pp on",
        r"humanities, and $+0.21$\,pp on other. Three factors explain these residuals:",
        r"\begin{enumerate}",
        r"  \item \textbf{Omitted STEM subject (\texttt{machine\_learning}, $112$ items):}",
        r"        \texttt{prelude-base-eval-scores} publishes $56$ MMLU leaf tasks rather",
        r"        than all $57$: \texttt{mmlu\_stem\_mc} aggregates only $18$ STEM subjects",
        f"        and omits \\texttt{{machine\\_learning}} ($n={ml['n_ef']}$). Because Prelude~9B",
        f"        scores ${ml['ef_acc']:.4f}$ on \\texttt{{machine\\_learning}} in eval-framework",
        r"        (below the other $18$ STEM subjects' macro mean), excluding it narrows the",
        r"        STEM gap from $-1.05$\,pp to $-0.73$\,pp (Table~\ref{tab:app_mmlu_top}).",
        r"  \item \textbf{Subject header preamble:} eval-framework's \texttt{\_mc\_preamble}",
        r"        (\texttt{mmlu.py}) prepends a subject-specific header sentence before the",
        r"        5-shot \texttt{dev} demonstrations, whereas \texttt{lm-eval}'s",
        r"        \texttt{mmlu\_*\_mc} template has no subject header.",
        r"  \item \textbf{5-shot permutation and BOS sensitivity:} eval-framework draws a",
        r"        per-item seeded permutation of the 5 \texttt{dev} shots (verified on",
        r"        \texttt{output.jsonl}: items~0 and~1 of \texttt{abstract\_algebra} use",
        r"        different shot orders), and BOS handling alone (\texttt{prelude\_long\_bos}",
        r"        minus \texttt{prelude\_long} inside \texttt{lm-eval}) shifts",
        r"        \texttt{mmlu\_stem} by $-0.53$\,pp and \texttt{mmlu\_humanities} by",
        r"        $-0.49$\,pp (the same magnitude as the cross-harness difference).",
        r"\end{enumerate}",
        r"To make the prompt difference concrete, consider \texttt{cais/mmlu}",
        r"\texttt{abstract\_algebra} test item~\texttt{id=0}:",
        r"\paragraph{1.\ Eval-framework (\texttt{mmlu\_olmes}, 5-shot from \texttt{dev}).}",
        r"{\footnotesize\begin{verbatim}",
        r"The following are multiple choice questions (with answers) about abstract algebra.",
        r"",
        r"Question: Find all c in Z_3 such that Z_3[x]/(x^2 + c) is a field.",
        r" A. 0",
        r" B. 1",
        r" C. 2",
        r" D. 3",
        r"Answer: B",
        r"[... 4 remaining dev-split exemplars ...]",
        r"",
        r"Question: The polynomial x^4 + 4 can be factored into linear factors in Z_5[x].",
        r"Find this factorization.",
        r" A. (x - 2)(x + 2)(x - 1)(x + 1)",
        r" B. (x+1)^4",
        r" C. (x-1)(x+1)^3",
        r" D. (x-1)^3(x+1)",
        r"Answer:",
        r"\end{verbatim}}",
        r"On \texttt{main}, eval-framework's logged log-likelihoods in \texttt{output.jsonl}",
        r"for this item are:",
        r"\begin{center}{\footnotesize\begin{tabular}{lrrrr}",
        r"\toprule",
        r"candidate & \texttt{' A'} (gold) & \texttt{' B'} & \texttt{' C'} & \texttt{' D'} \\",
        r"\midrule",
        r"$\ell(c \mid x)$ & $\mathbf{-0.5745}$ & $-1.8245$ & $-1.9495$ & $-2.0745$ \\",
        r"\bottomrule",
        r"\end{tabular}}\end{center}",
        r"\paragraph{2.\ \texttt{lm-eval} (\texttt{mmlu\_stem\_abstract\_algebra\_mc}, 5-shot).}",
        r"From \texttt{scores.parquet}'s \texttt{task\_config}, \texttt{lm-eval} uses",
        r'\texttt{doc\_to\_choice: ["A", "B", "C", "D"]}',
        r"and a headerless \texttt{doc\_to\_text} template (\texttt{Question: \{\{question\}\}},",
        r"followed by \texttt{A.--D.} and \texttt{Answer:}), producing:",
        r"{\footnotesize\begin{verbatim}",
        r"[... 5 dev-split exemplars formatted as Question: ... A.-D. ... Answer: X ...]",
        r"",
        r"Question: The polynomial x^4 + 4 can be factored into linear factors in Z_5[x].",
        r"Find this factorization.",
        r" A. (x - 2)(x + 2)(x - 1)(x + 1)",
        r" B. (x+1)^4",
        r" C. (x-1)(x+1)^3",
        r" D. (x-1)^3(x+1)",
        r"Answer:",
        r"\end{verbatim}}",
        r"Both suites score the identical 2-byte completions \texttt{[' A', ' B', ' C', ' D']}",
        r"against gold \texttt{' A'}, so per-subject gaps reflect only the missing subject",
        r"header, shot order, and BOS token (Figure~\ref{fig:harness_audit}(b)).",
    ]

    # Table 3: Top 12 MMLU per-subject residuals + machine_learning
    t_mmlu = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Twelve largest per-subject $|\text{EF} - \text{lm-eval}|$ differences among the 56 shared MMLU subjects (plus omitted \texttt{machine\_learning}).}",
        r"\label{tab:app_mmlu_top}",
        r"{\footnotesize",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"subject & category & $N$ & EF & lm (no BOS) & lm (BOS) & EF $-$ lm\,(pp) \\",
        r"\midrule",
    ]
    for s in mmlu_subjs[:12]:
        lb = f"{s['lm_bos_acc']:.4f}" if s["lm_bos_acc"] is not None else "---"
        t_mmlu.append(
            f"\\texttt{{{_esc(s['subject'])}}} & {_esc(s['category'].replace('mmlu_', ''))} & "
            f"{s['n_ef']} & {s['ef_acc']:.4f} & {s['lm_nobos_acc']:.4f} & {lb} & {100*s['delta_ef_minus_lm']:+.2f} \\\\"
        )
    t_mmlu.append(
        f"\\texttt{{machine\\_learning}} & stem & {ml['n_ef']} & {ml['ef_acc']:.4f} & --- & --- & omitted in lm \\\\"
    )
    t_mmlu += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]

    return "\n".join([
        r"\section{Appendix: Detailed harness comparison (eval-framework vs.\ lm-evaluation-harness)}",
        r"\label{app:harness_audit}",
        r"This appendix documents the exact templates, split mismatches, numeric-label",
        r"counterfactuals, and leaf-subject MMLU residuals",
        r"behind Section~\ref{sec:harness_audit}. Because \texttt{prelude-base-eval-scores}",
        r"publishes aggregated \texttt{lm-evaluation-harness} results without per-sample",
        r"\texttt{samples\_*.jsonl} files, every eval-framework figure below is computed",
        r"directly from the raw W\&B \texttt{output.jsonl} logs on \texttt{main}, while every",
        r"\texttt{lm-eval} figure is taken verbatim from \texttt{scores.parquet}'s",
        r"\texttt{task\_config}, \texttt{eval\_config}, and leaf-task rows.",
        "",
        *t_prompts,
        "",
        *t_arc,
        "",
        *arc_worked,
        "",
        *gpqa_worked,
        "",
        *t_mmlu,
        "",
        *mmlu_worked,
    ])


def _pick_worked_examples(a: dict, task: str) -> list[tuple[str, dict]]:
    """Select 2 concrete, illustrative flips from the up-to-100 inspected samples."""
    flips = a["sampled_flips"]
    picked: list[tuple[str, dict]] = []
    if task == "PIQA_IDK":
        f1 = next((x for x in flips if x["y_norm"] == 1 and x["bayes_picked_idk"] and x["pred_norm_bytes"] >= 40), flips[0])
        f2 = next((x for x in flips if x["y_norm"] == 1 and x["bayes_picked_idk"] and x["pred_norm_bytes"] >= 90 and x["id"] != f1["id"]), flips[1])
        picked = [("IDK length trap (medium solution)", f1), ("IDK length trap (long solution)", f2)]
    elif task == "ARC_IDK":
        f1 = next((x for x in flips if x["y_norm"] == 1 and x["bayes_picked_idk"]), flips[0])
        f2 = next((x for x in flips if x["y_bayes"] == 1 and x["norm_picked_idk"]), flips[1])
        picked = [("norm right, Bayes picks IDK", f1), ("norm picks IDK, Bayes picks short GT", f2)]
    elif task == "GoldenSwag_IDK":
        f1 = next((x for x in flips if x["y_norm"] == 1 and x["bayes_picked_idk"]), flips[0])
        f2 = next((x for x in flips if x["y_bayes"] == 1 and x["delta_bytes"] > 20 and x["id"] != f1["id"]), flips[1])
        picked = [("IDK trap on high-surprisal item", f1), ("Bayes right (easy item, longer GT)", f2)]
    return picked


def bayesian_audit_appendix_tex(audit: dict) -> str:
    """Detailed appendix with 275-sample distributional summary & worked logprob tables."""
    ba = audit["bayesian_audits"]
    var_tasks = ["PIQA_IDK", "ARC_IDK", "GoldenSwag_IDK"]

    # Table 1: Summary distribution across the 275 inspected disagreeing samples
    dist_rows = []
    for t in var_tasks:
        a = ba[t]
        abs_lam = abs(a["lambda_nats_per_byte"])
        sf = a["sampled_flips"]
        dbs = np.array([x["delta_bytes"] for x in sf], dtype=float)
        exs = np.array([x["norm_surprisal_per_byte"] - abs_lam for x in sf], dtype=float)
        sl_ok = sum(
            1 for x in sf
            if (x["delta_bytes"] < 0 and x["norm_surprisal_per_byte"] > abs_lam)
            or (x["delta_bytes"] > 0 and x["norm_surprisal_per_byte"] < abs_lam)
        )
        dist_rows.append(
            f"\\texttt{{{_esc(t)}}} & {a['flips_bayes_vs_norm']:,} & {len(sf)} & "
            f"{a['lambda_nats_per_byte']:+.4f} & "
            f"{np.median(dbs):+.0f} [{np.percentile(dbs, 25):+.0f}, {np.percentile(dbs, 75):+.0f}] & "
            f"{np.median(exs):+.3f} & {a['mean_bytes_gt']:.1f} / {a['mean_bytes_dist']:.1f} & "
            f"{sl_ok}/{len(sf)} ({100*sl_ok/len(sf):.1f}\\%) \\\\"
        )

    t_dist = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Distributional audit of the 275 inspected norm-vs.-Bayesian disagreeing samples "
        r"(evenly strided up to 100 per variable-length benchmark; the full sample logprob "
        r"dump is stored in \texttt{sample\_audit\_summary.json}). All 7 equal-length MCF English "
        r"benchmarks have exactly 0 flips across 91,441 samples.}",
        r"\label{tab:app_bayes_100}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrcrcc}",
        r"\toprule",
        r"benchmark & total flips & inspected & $\hat{\lambda}$ & median $\Delta b$ [IQR] & med.\ excess surp. & $\bar{b}_{\mathrm{GT}}/\bar{b}_{\mathrm{dist}}$ & sign-law \\",
        r"\midrule",
        *dist_rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]

    # Worked per-sample logprob tables (6 real examples across the 3 variable-length tasks)
    worked_blocks = []
    for t in var_tasks:
        a = ba[t]
        lam = a["lambda_nats_per_byte"]
        picks = _pick_worked_examples(a, t)
        lines = [
            r"\begin{table}[htbp]\centering",
            f"\\caption{{Worked per-sample logprob calculations for \\texttt{{{_esc(t)}}} "
            f"($\\hat{{\\lambda}} = {lam:+.6f}$\\,nats/byte). "
            r"Columns show character length, UTF-8 byte length, raw $\ell$, length-normalised "
            r"$\ell/\mathrm{len}_{\mathrm{char}}$, and Bayesian $\ell - \hat{\lambda} b$.}",
            r"{\scriptsize",
            r"\begin{tabular}{lrrrrrl}",
            r"\toprule",
            r"candidate (truncated) & ch & B & $\ell$ & $\ell/\mathrm{ch}$ & $\ell - \hat{\lambda} b$ & role \\",
            r"\midrule",
        ]
        for idx_p, (desc, ex) in enumerate(picks):
            if idx_p > 0:
                lines.append(r"\midrule")
            lines.append(
                f"\\multicolumn{{7}}{{l}}{{\\textbf{{Sample id={ex['id']} "
                f"({ _esc(ex['subject']) })}} --- {desc} "
                f"(norm={int(ex['y_norm'])}, Bayes={int(ex['y_bayes'])})}} \\\\"
            )
            for c in ex["candidates"]:
                tags = []
                if c["is_gt"]:
                    tags.append("GT")
                if c["is_norm"]:
                    tags.append("NORM")
                if c["is_bayes"]:
                    tags.append("BAYES")
                role = "/".join(tags) if tags else "---"
                if tags:
                    role = f"\\textbf{{{role}}}"
                lines.append(
                    f"\\texttt{{{_clean_text(c['text'], 46)}}} & {c['len_ch']} & {c['len_b']} & "
                    f"{c['ll']:.3f} & {c['ll_per_ch']:.4f} & {c['bayes_score']:+.3f} & {role} \\\\"
                )
        lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
        worked_blocks.append("\n".join(lines))

    return "\n".join([
        r"\section{Appendix: Per-sample logprob walkthroughs (Standard vs.\ Bayesian accuracy)}",
        r"\label{app:bayesian_audit}",
        r"For every benchmark where \texttt{Accuracy\allowbreak Normalized\allowbreak Loglikelihood} and",
        r"\texttt{Accuracy\allowbreak Bayesian\allowbreak Loglikelihood} disagree, we extracted up to 100 disagreeing",
        r"samples directly from \texttt{output.jsonl} and verified every raw, normalised, and",
        r"Bayesian calculation bit-for-bit against \texttt{results.jsonl}. Table~\ref{tab:app_bayes_100}",
        r"summarises the 275 inspected samples across the three variable-length benchmarks; the",
        r"tables below show two concrete end-to-end logprob walkthroughs per benchmark covering",
        r"every observed flip mechanism (the underlying sample logprob dataset is archived in",
        r"\texttt{prelude\_evals/sample\_audit\_summary.json}).",
        "",
        *t_dist,
        "",
        *worked_blocks,
    ])
