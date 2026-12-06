"""Shared metadata helpers for the Prelude eval-framework report.

Reads the local checkpoint manifests (``checkpoints*.csv``) and encodes
per-benchmark metadata (language, formulation, task type, family, few-shot)
keyed by the eval-framework task name.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Prelude was trained at seq_len 4096 with a global batch of 2048 sequences,
# so every optimiser step consumes 4096 * 2048 tokens. Annealing continues the
# same global step counter, so the same formula gives its token totals too.
TOKENS_PER_STEP = 4096 * 2048  # 8_388_608

HERE = Path(__file__).resolve().parent
CHECKPOINTS_CSV = HERE / "checkpoints.csv"
# The 2T-annealing sweep + 256K `main` release point, merged in via
# load_checkpoints(include_additional=True).
CHECKPOINTS_ADDITIONAL_CSV = HERE / "checkpoints_additional.csv"

# Published dataset holding both the lm-evaluation-harness reference scores
# (scores.parquet) and the eval-framework release data (eval_framework/*).
PUBLISHED_DATASET = "openeurollm/prelude-base-eval-scores"


@dataclass(frozen=True)
class Checkpoint:
    phase: str  # "pretrain" | "anneal"
    label: str  # e.g. "500B", "~8.3T"
    revision: str  # HF branch, e.g. "iter_0060000"
    iteration: int  # optimiser step
    commit: str  # full 40-char sha
    commit7: str  # short sha used in the edition
    edition: str  # e.g. "prelude:hf-77e7225"

    @property
    def tokens_trained(self) -> int:
        return self.iteration * TOKENS_PER_STEP


def _read_ckpt_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=4)
def load_checkpoints(include_additional: bool = False) -> list[Checkpoint]:
    rows = _read_ckpt_csv(CHECKPOINTS_CSV)
    if include_additional:
        # The original 3 annealing points come from the earlier 300B anneal
        # (not the released 2T anneal), so relabel them to a distinct series.
        for r in rows:
            if r["phase"] == "anneal":
                r["phase"] = "anneal300b"
        if CHECKPOINTS_ADDITIONAL_CSV.exists():
            rows = rows + _read_ckpt_csv(CHECKPOINTS_ADDITIONAL_CSV)
    return [
        Checkpoint(
            phase=r["phase"],
            label=r["label"],
            revision=r["revision"],
            iteration=int(r["iteration"]),
            commit=r["commit"],
            commit7=r["commit7"],
            edition=r["edition"],
        )
        for r in rows
    ]


@lru_cache(maxsize=4)
def edition_to_checkpoint(include_additional: bool = False) -> dict[str, Checkpoint]:
    """Map both ``prelude:hf-<sha7>`` and the bare ``hf-<sha7>`` edition to the checkpoint."""
    out: dict[str, Checkpoint] = {}
    for c in load_checkpoints(include_additional):
        out[c.edition] = c
        out[c.edition.split(":", 1)[-1]] = c
        out[c.commit7] = c
    return out


# ---------------------------------------------------------------------------
# Benchmark metadata
#
# Keyed by the eval-framework *task name* as it appears in the results JSON
# ("task"), which is also the W&B summary-key prefix. Fields mirror the columns
# in the published dataset so the exported parquet lines up with it:
#   language          "en" | "de"
#   task_formulation  "rank_choice" (loglikelihood MC/cloze) | "generative"
#   task_type         coarse capability bucket
#   family            join key for comparing to published tasks (None = no peer)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchMeta:
    language: str
    task_formulation: str
    task_type: str
    family: str | None  # cross-suite comparison key; None if EF-only


# Note: keys use the *task* name (JSON "task"), which for most OLMES tasks is
# the class/registered name. We also register lowercase aliases at import time
# so lookups are forgiving of case, since the exporter matches leniently.
#
# Keys are the exact benchmark names (== the eval-framework task name emitted in
# the eval artifacts).
_BENCH: dict[str, BenchMeta] = {
    # --- English multiple-choice / cloze (rank_choice) ---
    "mmlu_olmes": BenchMeta("en", "rank_choice", "knowledge", "mmlu"),
    "arc_olmes": BenchMeta("en", "rank_choice", "reasoning", "arc_challenge"),
    "piqa_olmes": BenchMeta("en", "rank_choice", "commonsense", "piqa"),
    "hellaswag": BenchMeta("en", "rank_choice", "commonsense", "hellaswag"),
    "CommonsenseQAMC_OLMES": BenchMeta("en", "rank_choice", "commonsense", "commonsenseqa"),
    "SocialIQAMC_OLMES": BenchMeta("en", "rank_choice", "commonsense", "socialiqa"),
    "SCIQ_OLMES": BenchMeta("en", "rank_choice", "knowledge", "sciq"),
    "COPA_OLMES": BenchMeta("en", "rank_choice", "commonsense", "copa"),
    "MedQAMC_OLMES": BenchMeta("en", "rank_choice", "knowledge", "medqa"),
    "MedMCQAMC_OLMES": BenchMeta("en", "rank_choice", "knowledge", "medmcqa"),
    "WINOGRANDECloze": BenchMeta("en", "rank_choice", "commonsense", "winogrande"),
    "DropMC_OLMES": BenchMeta("en", "rank_choice", "reading", "drop"),
    "NaturalQsOpenMC_OLMES": BenchMeta("en", "rank_choice", "knowledge", "naturalqs"),
    "SquadMC_OLMES": BenchMeta("en", "rank_choice", "reading", "squad"),
    "JeopardyMC_OLMES": BenchMeta("en", "rank_choice", "knowledge", "jeopardy"),
    "CoQAMC": BenchMeta("en", "rank_choice", "reading", "coqa"),
    "BasicSkillsCloze_OLMES": BenchMeta("en", "rank_choice", "reasoning", None),
    "GPQA_OLMES": BenchMeta("en", "rank_choice", "knowledge", "gpqa"),
    # --- English IDK variants (EF-unique) ---
    "ARC_IDK": BenchMeta("en", "rank_choice", "calibration", None),
    "PIQA_IDK": BenchMeta("en", "rank_choice", "calibration", None),
    "GoldenSwag_IDK": BenchMeta("en", "rank_choice", "calibration", None),
    "MMLU_IDK": BenchMeta("en", "rank_choice", "calibration", None),
    # --- English BPB (generative-scored bits-per-byte; EF-unique) ---
    "GSM8KBPB": BenchMeta("en", "generative", "math_bpb", None),
    "MATHMinervaBPB": BenchMeta("en", "generative", "math_bpb", None),
    "HumanEvalBPB_V2": BenchMeta("en", "generative", "code_bpb", None),
    "MBPP_BPB_EvalPlus": BenchMeta("en", "generative", "code_bpb", None),
    # --- German multiple-choice (rank_choice) ---
    "globalmmlu_german": BenchMeta("de", "rank_choice", "knowledge", "mmlu"),
    "arc_ellamind_mc_de": BenchMeta("de", "rank_choice", "reasoning", "arc_challenge"),
    "piqa_ellamind_mc_hard_de": BenchMeta("de", "rank_choice", "commonsense", "piqa"),
    "hellaswag_ellamind_hard_de": BenchMeta("de", "rank_choice", "commonsense", "hellaswag"),
    "csqa_ellamind_mc_hard_de": BenchMeta("de", "rank_choice", "commonsense", "commonsenseqa"),
    "siqa_ellamind_mc_hard_de": BenchMeta("de", "rank_choice", "commonsense", "socialiqa"),
    "simpleqa_ellamind_mc_hard_de": BenchMeta("de", "rank_choice", "knowledge", None),
    "winogrande_ellamind_mc_de": BenchMeta("de", "rank_choice", "commonsense", "winogrande"),
    "gpqa_ellamind_mc_de": BenchMeta("de", "rank_choice", "knowledge", "gpqa"),
    "MMLUProX_LiLab_DE_MC": BenchMeta("de", "rank_choice", "knowledge", "mmlu_pro"),
    # --- German BPB (EF-unique) ---
    "GSM8K_Ellamind_DE_BPB_Platinum": BenchMeta("de", "generative", "math_bpb", None),
    "MATHMinervaDE_BPB_OLMES": BenchMeta("de", "generative", "math_bpb", None),
    "HumanEvalDE_BPB_OLMES_V2": BenchMeta("de", "generative", "code_bpb", None),
    "MBPPDE_BPB_EvalPlus": BenchMeta("de", "generative", "code_bpb", None),
    "MMLUProX_LiLab_DE_BPB": BenchMeta("de", "generative", "knowledge_bpb", None),
    # --- MMLU-Pro variants ---
    "mmlu_pro_olmes": BenchMeta("en", "rank_choice", "knowledge", "mmlu_pro"),
    "MMLU_PRO_IDK": BenchMeta("en", "rank_choice", "calibration", None),
}


# Metrics whose numeric value is "higher is better = False" (loss-like).
_LOWER_IS_BETTER_SUBSTR = (
    "bitsperbyte",
    "bpb",
    "prefixbpb",
    "loss",
    "perplexity",
    "entrycost",
    "rate",
)

# Metrics that are unique to eval-framework relative to the published dataset,
# matched as case-insensitive substrings of the metric name.
_EF_UNIQUE_METRIC_SUBSTR = (
    "bayesian",
    "bitsperbyte",
    "bpb",
    "prefixbpb",
    "prior bpb",
    "corpus bpb",
    "distributional correctness",
    "ternary",
    "confidence-weighted",
    "idk",
)


# Few-shot counts: default is 5-shot; these tasks deviate. Most BPB tasks bake
# their few-shot into the dataset builder (num_fewshot unset), so we record None.
_FEWSHOT_ZERO = {"CoQAMC", "GPQA_OLMES", "gpqa_ellamind_mc_de"}
_FEWSHOT_OVERRIDE = {"DropMC_OLMES": 3, "mmlu_pro_olmes": 4, "MMLU_PRO_IDK": 4}
_FEWSHOT_NONE = {
    "GSM8KBPB",
    "MATHMinervaBPB",
    "HumanEvalBPB_V2",
    "MBPP_BPB_EvalPlus",
    "GSM8K_Ellamind_DE_BPB_Platinum",
    "MATHMinervaDE_BPB_OLMES",
    "HumanEvalDE_BPB_OLMES_V2",
    "MBPPDE_BPB_EvalPlus",
}


def fewshot_for(task: str) -> int | None:
    canonical = None
    if task in _BENCH:
        canonical = task
    else:
        low = task.lower()
        for k in _BENCH:
            if k.lower() == low:
                canonical = k
                break
    if canonical is None:
        # Unknown (full-suite) task: infer. BPB bakes its few-shot; GPQA is 0-shot.
        up = task.upper()
        if _infer_formulation(task) == "bpb":
            return None
        if "GPQA" in up:
            return 0
        return 5
    if canonical in _FEWSHOT_NONE:
        return None
    if canonical in _FEWSHOT_OVERRIDE:
        return _FEWSHOT_OVERRIDE[canonical]
    if canonical in _FEWSHOT_ZERO:
        return 0
    return 5


# ---------------------------------------------------------------------------
# Metadata inference for the full suite.
#
# The explicit _BENCH table above covers the base English/German tasks. The
# full suite adds many more (multilingual MMLU-ProX / GlobalMMLU / ellamind
# legs, LBPP, extra code/math formulations). Rather than hand-enumerate them, we
# infer (language, formulation, type, family) from the task name so the
# full-suite report can group every task. Explicit _BENCH entries always win.
# ---------------------------------------------------------------------------

# Uppercase language tokens that may appear as a name segment.
_LANG_TOKENS = {
    "DE": "de", "GERMAN": "de", "ES": "es", "FR": "fr", "IT": "it", "NL": "nl",
    "PL": "pl", "PT": "pt", "RU": "ru", "UK": "uk", "AR": "ar", "RO": "ro",
    "TR": "tr", "CS": "cs", "DA": "da", "FI": "fi", "HU": "hu",
}

# Base-benchmark -> (task_type, family). family is the cross-suite comparison
# key (None = eval-framework-only, no published peer). Order matters: first match
# on the uppercased task name wins, so put more specific patterns first.
_FAMILY_RULES: list[tuple[str, str, str | None]] = [
    ("MMLUPROX", "knowledge", "mmlu_pro"),
    ("MMLU_PRO", "knowledge", "mmlu_pro"),
    ("MMLUPRO", "knowledge", "mmlu_pro"),
    ("GLOBALMMLU", "knowledge", "mmlu"),
    ("MMLU", "knowledge", "mmlu"),
    ("GPQA", "knowledge", "gpqa"),
    ("SCIQ", "knowledge", "sciq"),
    ("MEDMCQA", "knowledge", "medmcqa"),
    ("MEDQA", "knowledge", "medqa"),
    ("NATURALQ", "knowledge", "naturalqs"),
    ("JEOPARDY", "knowledge", "jeopardy"),
    ("SIMPLEQA", "knowledge", None),
    ("HLE", "knowledge", None),
    ("TRIVIAQA", "knowledge", None),
    ("ARC", "reasoning", "arc_challenge"),
    ("BASICSKILLS", "reasoning", None),
    ("AIME", "math", None),
    ("GSM8K", "math", None),
    ("GSMSYMBOLIC", "math", None),
    ("MATH500", "math", None),
    ("MATHMINERVA", "math", None),
    ("MINERVA", "math", None),
    ("MATH", "math", None),
    ("BIGCODEBENCH", "code", None),
    ("HUMANEVAL", "code", None),
    ("MBPP", "code", None),
    ("MULTIPLE", "code", None),
    ("MULTIPL", "code", None),
    ("LBPP", "code", None),
    ("DS1000", "code", None),
    ("LEETCODE", "code", None),
    ("GOLDENSWAG", "commonsense", "hellaswag"),
    ("HELLASWAG", "commonsense", "hellaswag"),
    ("PIQA", "commonsense", "piqa"),
    ("SIQA", "commonsense", "socialiqa"),
    ("SOCIALIQA", "commonsense", "socialiqa"),
    ("CSQA", "commonsense", "commonsenseqa"),
    ("COMMONSENSEQA", "commonsense", "commonsenseqa"),
    ("COPA", "commonsense", "copa"),
    ("WINOGRANDE", "commonsense", "winogrande"),
    ("DROP", "reading", "drop"),
    ("SQUAD", "reading", "squad"),
    ("SQUAD2", "reading", "squad"),
    ("COQA", "reading", "coqa"),
    ("IFEVAL", "instruction", None),
]


# Benchmark stems that appear in multilingual names with the language code
# concatenated directly (e.g. "HumanEvalDE_OLMES", "MBPPFR_EvalPlus", "IFEvalDe").
_MULTILINGUAL_STEMS = (
    "humaneval", "mbpp", "mathminerva", "math", "ifeval", "gsm8k", "hle", "simpleqa",
)
_LANG_CODE_RE = "|".join(c.lower() for c in _LANG_TOKENS if c != "GERMAN")


# Concatenated all-caps multilingual names the heuristics can't safely resolve
# (e.g. distinguishing ...DEInstruct from the English HumanEvalPlus -> "pl").
_LANG_OVERRIDE = {
    "humanevaldeinstruct": "de",
    "mbppdeevalplusinstruct": "de",
    "mbppfrevalplusinstruct": "fr",
}


def _infer_language(task: str) -> str:
    if task.lower() in _LANG_OVERRIDE:
        return _LANG_OVERRIDE[task.lower()]
    up = task.upper()
    if "GERMAN" in up:
        return "de"
    # 1) language as a standalone name segment: ..._DE_..., ..._FR_...
    for tok in re.split(r"[^A-Z0-9]+", up):
        if tok in _LANG_TOKENS:
            return _LANG_TOKENS[tok]
    # 2) language concatenated onto a known benchmark stem: HumanEvalDE, MBPPFR, IFEvalDe
    low = task.lower()
    for stem in _MULTILINGUAL_STEMS:
        m = re.search(re.escape(stem) + r"(" + _LANG_CODE_RE + r")(?![a-z])", low)
        if m:
            return m.group(1)
    return "en"


def _infer_formulation(task: str) -> str:
    up = task.upper()
    if "IDK" in up:
        return "rank_choice"  # IDK is loglikelihood-scored with an abstain option
    if up.endswith("BPB") or "_BPB" in up or up.endswith("BPB_V2"):
        return "bpb"
    if "COT" in up:
        return "generative"
    if any(k in up for k in ("INSTRUCT", "MULTIPLE", "MULTIPL", "BIGCODEBENCH", "LBPP",
                             "EVALPLUS", "HUMANEVAL", "MBPP")) and "BPB" not in up:
        return "generative"  # code-execution / free-form code
    if any(k in up for k in ("AIME", "MATH500", "REASONING", "IFEVAL", "PLATINUM",
                             "OLMES_NONL")) or up.endswith("_OLMES") and any(
        m in up for m in ("GSM8K", "MATH", "MINERVA", "SQUAD", "DROPCOMPLETION", "NATURALQSOPEN")):
        return "generative"
    return "rank_choice"


def _infer_meta(task: str) -> BenchMeta:
    up = task.upper()
    task_type, family = "other", None
    for pat, ttype, fam in _FAMILY_RULES:
        if pat in up:
            task_type, family = ttype, fam
            break
    if "IDK" in up:
        task_type = "calibration"
        family = None
    language = _infer_language(task)
    formulation = _infer_formulation(task)
    # Non-English variants have no like-for-like published peer in our dataset.
    if language != "en":
        family = None
    return BenchMeta(language, formulation, task_type, family)


def bench_meta(task: str) -> BenchMeta | None:
    if task in _BENCH:
        return _BENCH[task]
    low = task.lower()
    for k, v in _BENCH.items():
        if k.lower() == low:
            return v
    return _infer_meta(task)


def higher_is_better(metric: str) -> bool:
    m = metric.lower()
    return not any(s in m for s in _LOWER_IS_BETTER_SUBSTR)


def is_ef_unique(task: str, metric: str) -> bool:
    """True if this (task, metric) has no analogue in the published dataset.

    Either the whole task is EF-only (IDK / BPB families, ``family is None``)
    or the metric itself is one the published suites never report (Bayesian
    accuracy, BPB variants, distributional-correctness, ...).
    """
    m = metric.lower()
    if any(s in m for s in _EF_UNIQUE_METRIC_SUBSTR):
        return True
    meta = bench_meta(task)
    if meta is not None and meta.family is None:
        return True
    return False
