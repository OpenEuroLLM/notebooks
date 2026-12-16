"""LaTeX tables for the instruction-tuned model section of D4.1."""

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

# Labels, metric keys and section headings in report order.
LAYOUT = {
    "table-1-judgearena": [
        (
            r"Instruction following -- strict prompt accuracy (\%)",
            [
                ("M-IFEval", "prompt_accuracy"),
                ("Multi-IF", None),
                *[(f"Turn {n}", f"turn_{n}_strict_prompt_accuracy") for n in (1, 2, 3)],
            ],
        ),
        (
            "Open-ended responses",
            [("Elo-EU", "elo_direct"), (r"m-ArenaHard (\%)", "winrate")],
        ),
        ("Multilingual fluency", [("Fluency (0--10)", "mean_score")]),
    ],
    "table-2-nonthink": [
        (
            "Multilingual writing and translation",
            [
                (r"LFBx accuracy (\%)", "lfbx"),
                ("WMT24++ (chrF++)", "wmt_nt"),
                ("FLORES+ (chrF++)", "flores_nt"),
                ("Bouquet (chrF++)", None),
                ("Sentences", "bq_sent_nt"),
                ("Paragraphs", "bq_para_nt"),
            ],
        ),
        (
            r"Reading comprehension and knowledge -- accuracy (\%)",
            [
                ("Belebele", "belebele"),
                ("INCLUDE", "include20"),
                ("Global-MMLU", "global_mmlu"),
            ],
        ),
        (r"Tool use -- AST accuracy (\%)", [("BFCL Non-Live", "bfcl")]),
        (
            r"Long context -- accuracy (\%)",
            [
                ("RULER 64k", "ruler_65k"),
                ("RULER 128k", "ruler_131k"),
                ("RULER 256k", "ruler_262k"),
                ("OneRuler (32k/96k)", "oneruler"),
                ("LongBench v2", "lb2"),
            ],
        ),
    ],
    "table-3-thinking": [
        (
            "Open-ended chat and instruction following",
            [("Elo-EU", "elo_thinking"), (r"IFBench strict (\%)", "ifbench")],
        ),
        (
            r"Reasoning, mathematics, science and code (\%)",
            [
                ("MMLU-Pro", "mmlu_pro"),
                ("MMLU-ProX-Lite", "mmlu_prox"),
                ("PolyMath EU", "polymath"),
                ("AIME 2025 (avg@8)", "aime25"),
                ("GPQA Diamond (avg@4)", "gpqa"),
                ("HumanEval+ (avg@8)", "heplus"),
            ],
        ),
    ],
    "table-4-safety": [
        (
            r"Safety (\%)",
            [
                ("EU-Guard", None),
                ("Macro-F1", "macro_f1"),
                (r"False compliance $\downarrow$", "fcr"),
                (r"False refusal $\downarrow$", "frr"),
                ("XSTest", None),
                ("Non-thinking", "xs_nt"),
                ("Thinking", "xs_thk"),
            ],
        ),
        (r"Alignment (\%)", [("EUROPA Alignment", "ea_36l_nt")]),
    ],
}


def header(models):
    widths = (
        [249, 105, 123, 136, 83, 86, 109, 109]
        if len(models) == 7
        else [340, 132, 132, 132, 132, 132]
    )
    columns = (
        r">{\raggedright\arraybackslash}m{"
        + f"{widths[0] / 1000:.5f}"
        + r"\linewidth}>{\columncolor{OELLMBlue!7}}"
    )
    columns += "".join(
        r">{\centering\arraybackslash}m{" + f"{w / 1000:.5f}" + r"\linewidth}"
        for w in widths[1:]
    )
    n = len(models)
    k = n - 2 if n == 7 else n - 1
    right = "Open-weight families" if n == 7 else "Open-weight"
    return [
        r"\begingroup\small",
        r"\setlength{\tabcolsep}{0pt}",
        r"\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabular}{" + columns + "}",
        r"\toprule",
        rf" & \multicolumn{{{k}}}{{c}}{{\sffamily\small Fully open families}} & \multicolumn{{{n - k}}}{{c}}{{\sffamily\small {right}}} \\",
        rf"\cmidrule(lr){{2-{k + 1}}}\cmidrule(lr){{{k + 2}-{n + 1}}}",
        " & ".join(r"\sffamily\bfseries " + m for m in ["Benchmark", *models]) + r" \\",
        r"\midrule",
    ]


def format_row(key, values):
    # The report shows EuroLLM's thinking-only Elo in grey for context.
    exceptions = {
        "elo_direct": ["EuroLLM 1.5"],
        "ea_36l_nt": ["EuroLLM 1.5", "Olmo 3"],
    }.get(key, [])
    eligible = values.drop(exceptions).dropna()
    best = min if key in {"fcr", "frr"} else max
    overall = best(eligible)
    fully_open = best(eligible.drop(["Llama 3.1", "Qwen3.5"], errors="ignore"))
    cells = []
    for model, v in values.items():
        if pd.isna(v):
            if key == "winrate" and model == "Qwen3.5":
                cells.append("ref.")
            elif (
                key.startswith("ruler_")
                or key in {"lb2", "oneruler", "xs_thk"}
                or (key == "xs_nt" and model == "Olmo 3")
            ):
                cells.append(r"\textcolor{black!45}{n/a}")
            else:
                cells.append("--")
            continue
        if key.startswith("elo_"):
            text = f"{v:,.0f}".replace(",", "{,}")
        else:
            precision = "0.01" if key == "mean_score" else "0.1"
            text = str(
                Decimal(str(v)).quantize(Decimal(precision), rounding=ROUND_HALF_UP)
            )
        if model in exceptions:
            text = r"\textcolor{black!55}{" + text + r"$^{\dagger}$}"
        elif v == overall:
            text = r"\textbf{" + text + "}"
        elif v == fully_open and model not in {"Llama 3.1", "Qwen3.5"}:
            text = r"\underline{" + text + "}"
        cells.append(text)
    return cells


def write_tables(data, peers, names, out):
    # Language means give each language equal weight. Elo uses its paired bootstrap panel.
    metrics = (
        data.loc[data.metric != "elo"]
        .groupby(["model", "metric"])
        .value.mean()
        .unstack()
    )
    elo = (
        data.loc[data.language == "mean"]
        .pivot(index="model", columns="mode", values="value")
        .add_prefix("elo_")
    )
    table = metrics.join(elo).join(peers.T).loc[names]
    table.to_csv(out / "comparison.csv", float_format="%.4f")
    for filename, sections in LAYOUT.items():
        models = (
            list(peers.columns)
            if filename in {"table-2-nonthink", "table-3-thinking"}
            else names
        )
        lines = header(models)
        for group, rows in sections:
            lines.append(
                r"\rowcolor{black!6}\multicolumn{"
                + str(len(models) + 1)
                + r"}{l}{\hspace{3pt}\sffamily\bfseries "
                + group
                + r"} \\"
            )
            nested = False
            for title, key in rows:
                if key is None:
                    lines.append(r"\hspace{3pt}" + title + " &" * len(models) + r" \\")
                    nested = True
                    continue
                label = (
                    r"\hspace{12pt}\textit{" + title + "}"
                    if nested
                    else r"\hspace{3pt}" + title
                )
                values = table.loc[models, key].copy()
                if key == "elo_direct":
                    values.loc["EuroLLM 1.5"] = table.at["EuroLLM 1.5", "elo_thinking"]
                lines.append(" & ".join([label, *format_row(key, values)]) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup"])
        (out / (filename + ".tex")).write_text("\n".join(lines) + "\n")
    scores = (
        data[data.metric == "turn_3_strict_prompt_accuracy"]
        .pivot(index="model", columns="language", values="value")
        .loc[names, ["en", "es", "fr", "it", "pt"]]
    )
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}",
        r"\toprule",
        r"Model & English & Spanish & French & Italian & Portuguese \\",
        r"\midrule",
    ]
    for model, row in scores.iterrows():
        lines.append(model + " & " + " & ".join(f"{v:.1f}" for v in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (out / "multi-if-table.tex").write_text("\n".join(lines) + "\n")
    return table
