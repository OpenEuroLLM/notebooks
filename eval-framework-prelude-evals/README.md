# eval-framework Prelude 9B evaluation report

Generates every figure and table in the OpenEuroLLM Prelude 9B `eval-framework`
evaluation report from the published data on Hugging Face, then writes the
LaTeX report that includes them.

All data is read from the
[`openeurollm/prelude-base-eval-scores`](https://huggingface.co/datasets/openeurollm/prelude-base-eval-scores)
dataset: `scores.parquet` (the `lm-evaluation-harness` reference) plus the five
files under `eval_framework/`:

| file | contents |
| --- | --- |
| `eval_framework/eval_framework_scores.parquet` | Prelude 9B training curve (28 checkpoints, 0.5-10T + `main`), 30 English/German tasks |
| `eval_framework/full_suite_scores.parquet` | Final Prelude 9B on the full 208-task, 17-language suite |
| `eval_framework/comparison_full_suite_scores.parquet` | The same suite on Prelude 9B and six open 7-9B base models |
| `eval_framework/version_compare_scores.parquet` | Final Prelude 9B on 25 shared tasks under two `eval-framework` versions |
| `eval_framework/sample_audit_summary.json` | Per-sample harness-discrepancy and Bayesian-flip audit |

## Usage

```bash
# Option A: pull the data from the Hub and build everything
uv run make_report.py
# or, with an existing environment:
pip install -r requirements.txt
python3 make_report.py

# Option B: build fully offline from a local directory that contains
#           scores.parquet and the five eval_framework/ files (flat)
python3 make_report.py --data-dir /path/to/data --out-dir .

# then compile the report
latexmk -pdf report.tex
```

Useful flags:

- `--data-dir DIR` read the six input files from `DIR` instead of the Hub (offline).
- `--out-dir DIR` write `report.tex`, `references.bib`, and `figures/` to `DIR` (default: here).
- `--figures-only` build only `figures/*.pdf` and skip writing `report.tex`.
- `--no-published` skip the `lm-evaluation-harness` reference comparison.

## Outputs

- `figures/*.pdf` all report figures (training curves, cross-model comparison,
  non-English/German suite, code evaluation, BPB analyses, and the harness audits).
- `figures/*_d41.pdf` the same data redrawn for Deliverable 4.1 (see below).
- `references.bib` the bibliography the report cites.
- `report.tex` the standalone write-up; compile it with `latexmk -pdf report.tex`.

## Deliverable 4.1 figures

Deliverable 4.1 (First models) shows the study in its own house style. Those
figures are the `figures/*_d41.pdf` files. They plot the same scores as the
originals and are written beside them; no original is changed.

A full `make_report.py` run builds them. To build only these 15 figures from a
local data directory:

```bash
python3 d41_style.py --data-dir /path/to/data --out-dir .
```

| file | label in the deliverable | where | redraws |
| --- | --- | --- | --- |
| `harness_agreement_d41.pdf` | `effig:harness_agreement` | Section 5 | `compare_final.pdf`, one panel |
| `bpb_variants_d41.pdf` | `effig:bpb_variants` | Section 5 | `model_comparison_bpb_idk.pdf`, BPB panel |
| `multilingual_prior_bpb_d41.pdf` | `effig:multilingual_prior_bpb` | Section 5 | `non_ende_bpb_french.pdf`, prior-BPB panel |
| `hero_d41.pdf` | `effig:hero` | Appendix | `hero.pdf` |
| `ef_vs_lm_audit_d41.pdf` | `effig:harness_audit` | Appendix | `ef_vs_lm_audit.pdf` |
| `idk_scatter_d41.pdf` | `effig:idkscatter` | Appendix | `idk_scatter.pdf` |
| `dcs_curves_d41.pdf` | `effig:dcs` | Appendix | `dcs_curves.pdf` |
| `dcs_models_d41.pdf` | `effig:modelcmp_bpb_idk` | Appendix | `model_comparison_bpb_idk.pdf`, DCS panel |
| `bayesian_flip_mechanics_d41.pdf` | `effig:bayesian_flips` | Appendix | `bayesian_flip_mechanics.pdf` |
| `bpb_rank_slope_d41.pdf` | `effig:candc` | Appendix | `bpb_rank_slope.pdf` |
| `model_comparison_capabilities_d41.pdf` | `effig:modelcmp_cap` | Appendix | `model_comparison_capabilities.pdf` |
| `non_ende_benchmarks_d41.pdf` | `effig:non_ende_bm` | Appendix | `non_ende_benchmarks.pdf` |
| `french_profile_d41.pdf` | `effig:non_ende_bpb` | Appendix | `non_ende_bpb_french.pdf`, French panel |
| `code_execution_breakdown_d41.pdf` | `effig:code_exec` | Appendix | `code_execution_breakdown.pdf` |
| `code_bpb_vs_exec_d41.pdf` | `effig:code_bpb_exec` | Appendix | `code_bpb_vs_exec.pdf` |

`PLOT_STYLE.md` is the style guide. After a colour change, run
`uv run --with colorspacious --with numpy python d41_style.py --check`.

## Files

| file | role |
| --- | --- |
| `make_report.py` | entry point: loads data, builds all figures, writes `report.tex` |
| `lib.py` | shared metadata: token math, per-benchmark language/formulation/type/family, few-shot |
| `report_comparison_section.py` | cross-model full-suite comparison figures, table, and section |
| `report_multilingual_section.py` | non-English, non-German evaluation figures, tables, and section |
| `report_code_section.py` | code evaluation figures, table, and section |
| `report_audit_sections.py` | harness-discrepancy and Bayesian-flip audit figures, sections, and appendices |
| `d41_style.py` | the Deliverable 4.1 renderings of the figures (`figures/*_d41.pdf`) and the style checks |
| `PLOT_STYLE.md` | the style guide those renderings follow: names, colours, layout, captions |
| `checkpoints.csv`, `checkpoints_additional.csv` | Prelude 9B checkpoint manifests (revision, step, commit) |
| `requirements.txt` | Python dependencies |
