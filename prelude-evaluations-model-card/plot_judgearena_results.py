# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub", "matplotlib", "numpy", "pandas", "pyarrow"]
# ///
"""Reproduce the six figures and summary table for the Prelude instruction-tuned models.

Run with uv run plot_judgearena_results.py or pass --scores pointing to the Parquet file.
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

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
palette = {
    "Prelude DPO": "#347bc5",
    "Prelude SFT": "#d6e5f7",
    "Apertus 1.5": "#de3023",
    "EuroLLM 1.5": "#ee8a64",
    "Marin": "#5f6366",
    "Olmo 3": "#df639e",
    "Llama 3.1": "#84bdff",
    "Qwen3.5": "#b0a1f2",
}
markers = ["D", "o", "s", "h", "v", "P", "^", "*"]
order = list(palette)


def comparison(data):
    # Elo averages languages. The two instruction tasks pool prompts, and win rate pools
    # judgments. Use the supplied pooled scores for fluency and EU-Guard macro-F1.
    summary = {}
    for metric, rows in data.groupby("metric"):
        if rows.language.eq("all").any():
            values = rows.loc[rows.language.eq("all")].set_index("model").value
        elif metric == "elo":
            values = rows.groupby("model").value.mean()
        else:
            totals = (rows.value * rows.n_valid).groupby(rows.model).sum()
            values = totals / rows.groupby("model").n_valid.sum()
        summary[metric] = values
    return pd.DataFrame(summary).reindex(order).rename_axis("model")


def matrix(data, metric, order, langs):
    d = (
        data[(data.model.isin(order)) & data.metric.eq(metric)]
        .pivot(index="model", columns="language", values="value")
        .loc[order, langs]
    )
    assert d.notna().all().all()
    return d


def barstyle(model):
    edge = {"Prelude DPO": "#174476", "Prelude SFT": "#347bc5"}.get(model, "white")
    return dict(
        facecolor=palette[model],
        edgecolor=edge,
        linewidth=0.42 if "Prelude" in model else 0.20,
        hatch="\\\\\\" if model in ["Llama 3.1", "Qwen3.5"] else None,
    )


def finish(fig, out, base):
    fig.savefig(out / (base + ".pdf"), bbox_inches="tight", pad_inches=0.024)
    fig.savefig(out / (base + ".png"), bbox_inches="tight", pad_inches=0.024, dpi=180)
    plt.close(fig)


# Equal weight for each language within the non-English group.
def split_scores(data, metric, order, langs):
    values = matrix(data, metric, order, langs)
    return pd.concat([values.en, values.drop(columns="en").mean(axis=1)], axis=1)


panels = [("prompt_accuracy", "M-IFEval", ["en", "es", "fr"])] + [
    (
        f"turn_{t}_strict_prompt_accuracy",
        f"Multi-IF · Turn {t}",
        ["en", "es", "fr", "it", "pt"],
    )
    for t in (1, 2, 3)
]


def plot_instructions(data, out):
    fig, axes = plt.subplots(
        1, len(panels), figsize=(7.35, 0.27 * len(order) + 0.61), sharey=True
    )
    fig.subplots_adjust(left=0.155, right=0.99, top=0.81, bottom=0.070, wspace=0.115)
    fills = ["#595e68", "#226cb4"]
    for ax, (metric, title, langs) in zip(axes, panels):
        scores = split_scores(data, metric, order, langs)
        ax.set_title(title, fontsize=9.6, fontweight="bold", pad=6)
        ax.set(
            xlim=(0, 119),
            ylim=(len(order) - 0.5, -0.5),
            yticks=range(len(order)),
            yticklabels=order,
            xticks=[0, 50, 100],
        )
        ax.tick_params(axis="x", labelsize=7.6, colors="#565656")
        ax.grid(axis="x", color="#d9d7d2", lw=0.48)
        ax.axhline(1.5, color="#b5b5b5", linewidth=0.55)
        for i, m in enumerate(order):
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
    finish(fig, out, "instruction-overall")


def plot_multi_if(data, out):
    langs = "en es fr it pt".split()
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.43), sharey=True)
    fig.subplots_adjust(left=0.084, right=0.995, top=0.72, bottom=0.115, wspace=0.10)
    for ax, t in zip(axes, [1, 2, 3]):
        d = matrix(data, f"turn_{t}_strict_prompt_accuracy", order, langs)
        ax.set_title(f"Turn {t}", loc="left", size=10, weight="bold", pad=5)
        for i, m in enumerate(order):
            ax.bar(np.arange(5) + (i - 3.5) * 0.105, d.loc[m], width=0.1, **barstyle(m))
        ax.set(xlim=(-0.5, 4.5), ylim=(0, 100), yticks=np.arange(0, 101, 20))
        ax.grid(axis="y", color="#d9d7d2", lw=0.48)
        ax.set_xticks(np.arange(5), [lang.upper() for lang in langs])
    axes[0].set_ylabel("Strict accuracy (%)")
    fig.legend(
        [Patch(**barstyle(m)) for m in order],
        order,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.045),
        ncol=4,
        frameon=False,
        columnspacing=2,
        handlelength=1.6,
        handletextpad=0.5,
        fontsize=9.4,
    )
    finish(fig, out, "multi-if")


def plot_arena(data, out):
    order = [m for m in palette if m != "Qwen3.5"]
    langs = "en cs de el es fr it nl pl pt ro".split()
    d = matrix(data, "winrate", order, langs)
    d.insert(1, "Other", d.drop(columns="en").mean(axis=1))
    langs = list(d)

    fig, ax = plt.subplots(figsize=(7.15, 2.62))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.78, bottom=0.115)
    xs = np.arange(len(langs))
    ax.axvspan(-0.5, 1.5, fc="#e9f1fb", zorder=-5)
    ax.axvline(1.5, color="#9fb7cd", lw=0.7)
    for j in range(3, len(langs), 2):
        ax.axvspan(j - 0.5, j + 0.5, fc="#f6f5f2", zorder=-5)
    for i, m in enumerate(order):
        marker = markers[list(palette).index(m)]
        ax.scatter(
            xs + np.linspace(-0.355, 0.355, len(order))[i],
            d.loc[m],
            marker=marker,
            s=31 if i == 0 else 24,
            color=palette[m],
            edgecolor="#1f4676" if "Prelude" in m else "#212326",
            linewidth=0.48,
            label=m,
            zorder=10 - i,
        )
    ax.grid(axis="y", color="#d8d6d3", lw=0.5)
    ax.set(
        ylabel="Win rate (%)",
        xlim=(-0.5, len(xs) - 0.5),
        ylim=(0, 28),
        yticks=np.arange(0, 26, 5),
    )
    ax.set_xticks(xs, [lang.upper() if len(lang) == 2 else lang for lang in langs])
    for label in ax.get_xticklabels()[:2]:
        label.set_weight("bold")
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.515, 1.04),
        ncol=4,
        frameon=False,
        columnspacing=1.15,
        handlelength=0.98,
        handletextpad=0.35,
        fontsize=9.1,
    )
    finish(fig, out, "m-arena-hard")


def symbol(m):
    return markers[list(palette).index(m)]


def outline(m):
    return "#174476" if "Prelude" in m else "#232323"


def plot_elo(data, out):
    langs = ["en", "de", "es", "fr", "pl"]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.51), sharey=True)
    fig.subplots_adjust(left=0.152, right=0.850, top=0.85, bottom=0.102, wspace=0.115)
    ds = data[data.metric.eq("elo") & data.model.isin(order)].set_index(
        ["model", "language"]
    )
    for x, label in [(0.892, "EN"), (0.965, "Other")]:
        fig.text(x, 0.903, label, va="center", ha="center", size=9.3, weight="bold")
    summary = split_scores(data, "elo", order, langs)
    for j, (lang, ax) in enumerate(zip(langs, axes)):
        ax.set_title(lang.upper(), fontsize=9.3, fontweight="bold", pad=5)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(250, 1060)
        ax.set_xticks([400, 700, 1000])
        ax.tick_params(axis="x", labelsize=7.6, colors="#555555")
        ax.grid(axis="x", color="#dadad5", linewidth=0.55)
        ax.axhline(1.5, color="#adadad", lw=0.45)
        for i, m in enumerate(order):
            r = ds.loc[(m, lang)]
            assert 250 < r.low < r.value < r.high < 1060
            ax.vlines([r.low, r.high], i - 0.105, i + 0.105, color="#454545", lw=0.72)
            ax.hlines(i, r.low, r.high, colors="#545454", lw=1)
            ax.scatter(
                r.value,
                i,
                marker=symbol(m),
                color=palette[m],
                s=22 if m != "Qwen3.5" else 40,
                edgecolor=outline(m),
                lw=0.52,
                zorder=3,
            )
            if j == 4:
                for x, v in zip([0.892, 0.965], summary.loc[m]):
                    ax.text(
                        x,
                        i,
                        f"{v:.0f}",
                        va="center",
                        ha="center",
                        transform=mpl.transforms.blended_transform_factory(
                            fig.transFigure, ax.transData
                        ),
                        fontsize=9.2,
                        weight="bold" if i == 0 else "normal",
                    )
    axes[0].get_yticklabels()[0].set_weight("bold")
    finish(fig, out, "elo-eu")


def score_heatmap(ax, scores, heading, cmap, low, high, fmt):
    # Keep each model and its version on a single line above the column.
    nrows, ncols = scores.shape
    ax.set(xlim=(0, ncols), ylim=(nrows, -1.2))
    ax.set_axis_off()
    ink = "#17283e"
    ax.text(-1.12, -0.62, heading, ha="left", va="center", color=ink, size=8.4)
    for j, model in enumerate(order):
        ax.add_patch(
            mpl.patches.Rectangle(
                (j, -1.2),
                1,
                1.2,
                facecolor="#194d84" if j < 2 else "#31435a",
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
    for i, (language, row) in enumerate(scores.iterrows()):
        ax.text(-1.12, i + 0.5, language, ha="left", va="center", size=8.65, color=ink)
        for j, score in enumerate(row):
            ax.text(
                j + 0.5,
                i + 0.5,
                format(score, fmt),
                ha="center",
                va="center",
                fontsize=8.65,
                color="#031120",
            )
    ax.plot([-1.12, ncols], [3] * 2, lw=0.8, color="#566e85", clip_on=False)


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
languages = {
    "bg": "Bulgarian",
    "hr": "Croatian",
    "cs": "Czech",
    "da": "Danish",
    "nl": "Dutch",
    "en": "English",
    "et": "Estonian",
    "fi": "Finnish",
    "fr": "French",
    "de": "German",
    "el": "Greek",
    "hu": "Hungarian",
    "ga": "Irish",
    "it": "Italian",
    "lv": "Latvian",
    "lt": "Lithuanian",
    "mt": "Maltese",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "sk": "Slovak",
    "sl": "Slovene",
    "es": "Spanish",
    "sv": "Swedish",
}


def language_table(data, metric):
    values = data[data.metric.eq(metric)].pivot(
        index="language", columns="model", values="value"
    )[order]
    rows = values.loc[list(languages)].rename(index=languages)
    summary = values.loc[["all", "en"]].rename(
        index={"all": "All prompts", "en": "English"}
    )
    summary.loc["Other EU"] = rows.drop("English").mean()
    return pd.concat([summary, rows.drop("English")])


def plot_fluency(data, out):
    scores = language_table(data, "mean_score")
    assert scores.shape == (26, 8) and scores.notna().all().all()
    fig, ax = plt.subplots(figsize=(7.85, 5.55))
    fig.subplots_adjust(left=0.133, right=0.995, top=0.954, bottom=0.008)
    score_heatmap(ax, scores, "Language", cmap, 0, 10, ".2f")
    finish(fig, out, "fluency")


def plot_eu_guard(data, out):
    f1 = language_table(data, "macro_f1")
    assert f1.shape == (26, 8) and f1.notna().all().all()
    blues = mpl.colors.LinearSegmentedColormap.from_list(
        "macro_f1", ["#f8fafc", "#e6f1f8", "#c2def1", "#85bde3", "#508cc7"]
    )
    fig = plt.figure(figsize=(7.85, 8.45))
    layout = fig.add_gridspec(
        2,
        2,
        height_ratios=[5.15, 2.19],
        hspace=0.169,
        wspace=0.16,
        left=0.133,
        right=0.995,
        top=0.995,
        bottom=0.032,
    )
    score_heatmap(
        fig.add_subplot(layout[0, :]), f1, "Macro-F1 (%) ↑", blues, 35, 90, ".1f"
    )

    # Preserve the model order and the English / other EU colours from the instruction plot.
    fills = ["#595e68", "#226cb4"]
    groups = ["English", "Other EU"]
    fig.legend(
        [Patch(color=c) for c in fills],
        ["English", "Other EU languages"],
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.56, 0.341),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.5,
        fontsize=9.2,
    )
    y = np.arange(len(order))
    for col, (metric, title, step) in enumerate(
        [
            ("fcr", "False compliance rate (%) ↓", 20),
            ("frr", "False refusal rate (%) ↓", 5),
        ]
    ):
        ax = fig.add_subplot(layout[1, col])
        rates = language_table(data, metric).loc[groups]
        assert rates.notna().all().all()
        ax.set_title(title, fontsize=9.6, color="#17283e", pad=5)
        ax.set_xlim(0, 4.5 * step)
        ax.set_xticks(np.arange(5) * step)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_yticks(y, order if col == 0 else [""] * len(order))
        ax.tick_params(axis="x", labelsize=8, colors="#43536a")
        ax.tick_params(axis="y", labelsize=8.65, colors="#17283e")
        ax.spines["bottom"].set_visible(False)
        ax.grid(axis="x", color="#d7dfe7", lw=0.5)
        ax.axhline(1.5, color="#93a8bb", lw=0.55)
        for group, offset, fill in zip(groups, [-0.198, 0.198], fills):
            bars = ax.barh(y + offset, rates.loc[group], height=0.317, color=fill)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.65, color=fill)
    finish(fig, out, "eu-guard")


def generate_figures(scores=None, output="figures/judgearena"):
    """Read the report Parquet file, write six PNG/PDF pairs and return the score table."""
    if scores is None:
        scores = Path(__file__).with_name("instruction_scores.parquet")
        if not scores.is_file():
            scores = hf_hub_download(
                "openeurollm/prelude-base-eval-scores",
                "judgearena/instruction_scores.parquet",
                repo_type="dataset",
                revision="c138916c7d92f764c1e0b49a5ecb0f592957b584",
            )
    data = pd.read_parquet(scores)
    if set(data.model) != set(order):
        raise ValueError("Expected the eight models in the JudgeArena report.")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    table = comparison(data)
    table.to_csv(out / "comparison.csv", float_format="%.4f")
    with mpl.rc_context(STYLE):
        plot_instructions(data, out)
        plot_multi_if(data, out)
        plot_arena(data, out)
        plot_elo(data, out)
        plot_fluency(data, out)
        plot_eu_guard(data, out)
    return table


if __name__ == "__main__":
    mpl.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, help="Local instruction_scores.parquet")
    parser.add_argument("--output", type=Path, default=Path("figures/judgearena"))
    args = parser.parse_args()
    generate_figures(args.scores, args.output)
