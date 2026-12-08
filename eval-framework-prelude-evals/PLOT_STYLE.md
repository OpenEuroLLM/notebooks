# Plot style

This is the style for the eval-framework figures in Deliverable 4.1 and for their captions. `d41_style.py`, beside this file, holds the same names and colours as values. A figure in this style is saved as `<name>_d41.pdf` next to its original.

The rules in one place:

1. One name per thing, the same in plots, captions and prose.
2. One colour per thing, from seven hues that stay apart under colour-vision deficiency.
3. No title in the plot. The caption carries the message.
4. Large axis labels: 12 pt labels and 11 pt tick labels on the page.
5. Every caption opens with the takeaway in bold, then says enough for the figure to stand alone.

## Names

Use these spellings everywhere. A plot never shows a raw identifier such as `csqa_ellamind_mc_hard_de`.

### Models

| Label in the score files | Name in plots | Macro in `d4.1` | Group | Hue | Marker |
| --- | --- | --- | --- | --- | --- |
| `Prelude 9B` | Prelude-9B-base | `\preludebase` | Fully open | blue | diamond |
| `EuroLLM 1.5 9B` | EuroLLM 1.5 9B | `\eurollm` | Fully open | amber | circle |
| `Apertus 1.5 8B` | Apertus 1.5 8B | `\apertus` | Fully open | red | square |
| `OLMo 3 7B` | Olmo 3 7B | `\olmothree` | Fully open | pink | triangle up |
| `Marin 8B` | Marin 8B | `\marin` | Fully open | grey | plus |
| `Llama 3.1 8B` | Llama 3.1 8B | `\llama` | Open-weight | light blue | triangle down |
| `Qwen 3.5 9B` | Qwen3.5 9B | `\qwenthreefive` | Open-weight | violet | star |

Plot names follow the `d4.1` macros, with one exception. The evaluated Apertus checkpoint is `swiss-ai/Apertus-v1.5-8B-base`, so plots say "Apertus 1.5 8B", while `\apertus` prints "Apertus 8B". That difference is open.

The two groups are "Fully open" and "Open-weight". In a figure that shows models, bar groups and keys list the models in one fixed order, the order of the table above: Prelude-9B-base first, then the other fully open models, then the open-weight models after a gap. The order does not change with the scores, so a reader learns it once. Rows of a ranking plot are still sorted by the data. The overview comparison puts open-weight models first and orders each group strongest to weakest on English scores.

### Metrics

| Logged as | Name | Better |
| --- | --- | --- |
| `Accuracy Normalized Loglikelihood` | accuracy | higher |
| `Accuracy Bayesian Loglikelihood` | Bayesian accuracy | higher |
| `BitsPerByte` | mean-of-ratios BPB | lower |
| `Corpus BPB` | corpus BPB | lower |
| `Prior BPB` | prior BPB | lower |
| `Distributional Correctness Score` | DCS | higher |

Code execution is "pass@1". Generative maths is "exact match". An average over tasks is "Mean accuracy", "Mean prior BPB", and so on. Spell out "bits-per-byte (BPB)" and "Distributional Correctness Score (DCS)" once in each caption that uses them.

A metric where lower is better says so once in the figure: "(lower is better)" in the axis label or the key entry, or "↓" in a column header.

### Everything else

| Thing | Name |
| --- | --- |
| The x-axis of a training curve | Training tokens (T) |
| Run stages | pre-training (0.5 to 8T), annealing (8 to 10T), final checkpoint |
| Language splits | English; Multilingual for all other languages pooled |
| Single languages | Full English name with up to six on an axis, otherwise the capital two-letter code: EN, DE, FR |
| Harnesses | `eval-framework`; `lm-evaluation-harness`, "lm-eval" in a plot; `oellm-eval` |
| Capabilities | Knowledge, Reasoning, Commonsense, Math, Code, Instruction following, Calibration (IDK) |

Benchmarks keep the spelling of their own papers: ARC, MMLU, MMLU-Pro, MMLU-ProX, GlobalMMLU, GPQA, PIQA, CommonsenseQA, SocialIQA, HellaSwag, GoldenSwag, SimpleQA, HLE, GSM8K, MATH, MATH-500, AIME 2024, HumanEval, MBPP, BigCodeBench, LBPP, MultiPL-E, IFEval. A variant is written as benchmark, language code, then the variant in parentheses: "GlobalMMLU DE", "PIQA DE (hard)", "ARC (IDK)".

Axis labels, key entries and tick labels are in sentence case: "Mean accuracy", not "mean accuracy" or "Mean Accuracy".

## Colours

Seven hues. Each has a strong primary shade and a light secondary shade.

| Hue | Primary | Secondary |
| --- | --- | --- |
| blue | `#4c8fd6` | `#a6c7eb` |
| amber | `#f2a03d` | `#f9d09e` |
| red | `#da291c` | `#ed948e` |
| pink | `#e65c95` | `#f3aeca` |
| violet | `#5a3a9e` | `#c6bcf7` |
| green | `#2f8552` | `#84d4a2` |
| grey | `#5e6367` | `#afb1b3` |

Blue also has a deep shade, `#1d4f8c`. Llama uses a separate light-blue fill, `#c6e2f2`.

Lines, markers and solid bars use primaries. A secondary is for a filled area only: a hatched bar, a band, or the paler twin of a bar in the same hue. It is too light for a line or for text.

### What gets which colour

**Models.** A model keeps its hue in every figure. Fully open models are solid bars in the primary shade with a white outline. Open-weight models are bars in the secondary shade with white diagonal hatching and no outline. Prelude-9B-base is the only bar with a deep blue outline, and its name is bold in a key.

**Figures that show only Prelude-9B-base.** These stay in blue.

| Series | Colour |
| --- | --- |
| The main series; English; `eval-framework`; standard accuracy | blue primary, solid line, circles |
| The second series; German or Multilingual; Bayesian accuracy | deep blue, dashed line, squares |
| Three ordered variants of one quantity, such as the three BPB variants | blue secondary, primary, deep, in the order of the metrics table |
| A reference that is not ours: lm-eval scores, chance level, the line y = x | grey primary |
| A series on a second y-axis, with that axis | `#6b6a64`, triangles |

**Categories that are not models**, in a figure without models: capabilities, task families, outcome classes. Take hues in this order and stop at six. With more than six, split into panels or draw the rest in grey secondary and label the lines directly.

| Order | Hue | Capability |
| --- | --- | --- |
| 1 | blue | Knowledge |
| 2 | amber | Reasoning |
| 3 | red | Math |
| 4 | pink | Commonsense |
| 5 | violet | Code |
| 6 | green | Instruction following |
| reference | grey | Calibration (IDK), and anything labelled "other" |

**Ordered values**, such as training tokens seen: `#dcebfa`, `#a6c7eb`, `#4c8fd6`, `#1d4f8c`, `#102a4c`, from low to high.

**Differences around zero**: `#da291c`, `#ed948e`, `#eeeeea`, `#a6c7eb`, `#4c8fd6`, from below zero to above.

**Chrome.**

| Element | Colour |
| --- | --- |
| Axis labels, category labels, key text | `#1f1f1e` |
| Tick numbers, key headers, the baseline | `#6b6a64` |
| Grid lines | `#e4e3dd` |
| Band behind a summary group or a run stage | `#f3f2ee` |

Text is never set in a series colour. A swatch or a marker beside the text carries the colour.

### Colour-vision check

Colour is never the only cue. Models also differ by position, hatching and marker shape. Lines also differ by dash pattern and marker.

The colours are still checked on their own. The seven model colours, and the seven primaries, are each compared pairwise in CAM02-UCS under full colour vision and under simulated deuteranopia, protanopia and tritanopia. The smallest distance in each set has to clear a floor.

| Vision | Floor | Models | Primaries |
| --- | --- | --- | --- |
| Full colour | 15 | 17.9 | 23.7 |
| Deuteranopia | 12 | 12.3 | 15.5 |
| Protanopia | 12 | 14.2 | 14.2 |
| Tritanopia | 10 | 12.5 | 12.8 |

For scale, the seven Okabe-Ito colours score 14.8, 14.0 and 11.0 on the three deficiencies by the same measure.

Run the check after any colour change. It also confirms that this file lists every colour in `d41_style.py`.

```bash
uv run --with colorspacious --with numpy python d41_style.py --check
```

The palette starts from the deliverable's own result plots (`plot_results_*.pdf`). Four model colours are theirs unchanged or nearly so: Prelude, Apertus, Olmo and Marin. Llama uses a lighter blue that stays distinct from Qwen's lavender under deuteranopia. EuroLLM went from salmon to amber, because it sat too close to Olmo's pink under tritanopia (7.1). Qwen's lavender is slightly lighter.

## Layout

**No title.** Nothing is written above a plot. In a figure with several panels, each panel normally carries a bold letter, "(a)", at its top left, and nothing else. The overview comparison uses left-aligned language headings (Multilingual, then English) and omits the letter. What the panel shows goes in the caption.

**Size.** Draw a full-width figure 6.69 in wide, the text width of `d4.1`, and include it with `width=\linewidth`. A point in the figure is then a point on the page. Save with `d41_style.save`, which keeps the drawn size. A main-body figure is as short as the type sizes below allow: close up rows and headings, and never shrink the type.

**Type.** Computer Modern, the body font of `d4.1`.

| Text | Size |
| --- | --- |
| Axis labels, panel letters | 12 pt |
| Tick labels | 11 pt |
| Keys and annotations | 10 pt |

Nothing is smaller than 10 pt. If the text does not fit, make the figure taller or split it. Do not shrink the type.

**Axes.** Both axes have a label that names the quantity and its unit, unless the tick labels are category names that need no heading. Bars start at zero. Draw the bottom axis line only, horizontal grid lines only, and no tick marks. The overview comparison labels each bar directly and omits the bottom scale and axis line. With two y-axes, each axis takes the colour of its series.

**Marks.** Lines are 1.5 pt with 3.5 pt markers. Bars have a 0.6 pt white outline. Model markers in a dot plot are filled, at least 5 pt, with a 0.4 pt outline in `#1f1f1e`.

**Keys.** Put the key beside or below the marks, in the order the marks appear. Group headers are in `#6b6a64`; in the overview comparison, align them with the left edge of the Multilingual column. A per-model number that is not plotted can sit in the key as a right-aligned column.

### Direct-labelled comparisons

The overview figure, `figures/hero_d41.pdf`, is the reference for comparing the same items across two series.

- Use one row per model or benchmark. Keep the row order, bar thickness and zero-based scale the same in both columns.
- Left-align each column heading with its bars. Put any group subheadings on separate rows, aligned with the first column.
- Print values at the bar ends to two decimal places. Use the unrounded scores for bar lengths, rankings and differences.
- Keep the columns close, with enough space for the longest bar's value. Omit an axis line, ticks, grid, repeated metric labels and a legend when direct labels already carry that information. Name the metric in the caption.
- Show only the series needed for the caption's takeaway. Leave supporting metrics and panels in the appendix.

**Harness agreement.** Pair the two bars on each benchmark row. Use a softened [Aleph Alpha chartreuse](https://brandfetch.com/aleph-alpha.com) (`#c9dc55`) for `eval-framework` and Prelude blue for `oellm-eval`, both with the same muted outline. Set harness names in 14 pt Computer Modern Typewriter. Put the signed difference close to the pair in 12 pt under a 14 pt bold heading, and bold only the differences above 2.5 points, which the caption names. Label all values to three decimal places and define the subtraction in the caption. Draw it 3.2 in tall.

**BPB variants.** Use one row per model, ordered from lowest to highest prior BPB across both openness groups. Keep each model's hue. Use a light fill with diagonal hatching for mean-of-ratios BPB and dots for corpus BPB. Use the model's standard fill without a pattern for prior BPB. Match the key to that order and label bar ends to three decimal places. Label the axis “Bits per byte (BPB ↓)”. State the number of shared tasks and languages in the caption. Draw it 3.5 in tall.

**Multilingual prior BPB.** Use full language names and one horizontal line per language, with no vertical offsets between model markers. Keep the model colours and shapes, with translucent fills and solid outlines for overlaps. Give Prelude a larger, more opaque diamond and enlarge Qwen's star for legibility. Put the key inside the axes at the upper right, which the row order leaves empty, on a white ground. Order the key from lowest to highest mean prior BPB over the languages shown. Draw it 3.45 in tall. State the language scope and task count in the caption.

## Captions

A caption opens with the takeaway in bold. A reader who reads only that sentence knows what the figure shows. The rest of the caption lets the figure stand alone.

```latex
\caption{\textbf{The finding, as one sentence with its number.}
(a) What panel (a) plots: the quantity on each axis, and what each series is.
(b) The same for panel (b).
The scope: which models, how many tasks, which checkpoint, which harness.
Where the detail is.}
```

The takeaway:

- states a result, not a topic. "Prelude-9B-base leads every fully open peer" is a takeaway. "Comparison of Prelude-9B-base and its peers" is not.
- is one sentence, with the number that supports it.
- is true of what is drawn. Check it against the data.
- uses the names above, through the `d4.1` macros.

The detail:

- says what each axis measures and which direction is better.
- spells out each abbreviation once.
- gives the scope: models, task count, checkpoint.
- reads the same for the original figure and its restyled variant, so one caption serves both.

Example, the overview figure:

```latex
\caption{\textbf{\preludebase{} leads its nearest fully open peer by 1.1 percentage points on English tasks and 1.3 points on multilingual tasks.}
The training curves show mean English and German rank-choice accuracy (left axis) and mean prior bits-per-byte (BPB, right axis, lower is better) across the 0.5--10\,T-token pre-training and annealing run.
The bars compare the final checkpoint with six open 7--9B base models on mean headline scores (higher is better), averaging each task's primary metric over the shared 43 English and 72 non-English tasks, respectively.
All scores come from the independent \texttt{eval-framework}. Appendix~\ref{efsec:model_comparison} and \cref{eftab:modelcmp} give the per-task detail.}
```

## Before a figure goes in

- Names match the tables above.
- Colours come from `d41_style.py`, and `--check` passes.
- No plot title. Use panel letters only when the caption or prose refers to them.
- Axis labels 12 pt and tick labels 11 pt where shown; nothing under 10 pt. Draw at 6.69 in wide.
- The caption opens with a bold takeaway that the data supports.
- The original `<name>.pdf` is unchanged, and the new file is `<name>_d41.pdf` in both figure folders.
