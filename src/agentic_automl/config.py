"""All configurable defaults in one place.

`Settings` carries everything a run needs. Values can be overridden per run (CLI, GUI)
or via environment variables for the LLM access.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path



def load_dotenv(start: Path | None = None) -> Path | None:
    """Read KEY=VALUE lines from the nearest `.env` (working directory or a parent folder).

    Variables that are already set in the environment win. Returns the file that was read.
    """
    here = (start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        path = folder / ".env"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.removeprefix("export ").strip()
                value = value.strip().strip("'\"")
                if key and value and key not in os.environ:
                    os.environ[key] = value
            return path
    return None


load_dotenv()

# --- reading / sampling -------------------------------------------------------------
CHUNKSIZE = 200_000
MAX_TRAIN_ROWS = 2_000_000
PROFILE_ROWS = 200_000
MISSING_TOKENS = ("", "NA", "N/A", "n/a", "null", "NULL", "None", "NaN", "nan", "-", "?", "#N/A")

# --- type inference -----------------------------------------------------------------
TYPE_PARSE_SHARE = 0.95
TEXT_MIN_MEAN_LEN = 40
TEXT_MIN_UNIQUE_SHARE = 0.5
REGRESSION_MIN_NONINT_VALUES = 50

# --- statistics ---------------------------------------------------------------------
STATS_SUBSAMPLE = 20_000          # rows used for MI / correlations
BASELINE_ROWS = 50_000            # rows for the quick LightGBM baseline
REDUNDANT_THRESHOLD = 0.95
NEAR_CONSTANT_SHARE = 0.999
PROFILE_DETAIL_COLS = 15          # detailed columns when the table has > 40 columns
PROFILE_EXAMPLE_ROWS = 10
CELL_TRUNCATE = 30

# --- cleaning defaults --------------------------------------------------------------
MAX_ROW_DROP_SHARE = 0.05
HIGH_MISSING_SHARE = 0.98
RARE_CATEGORY_MIN = 10
MAX_CATEGORY_LEVELS = 200
MAX_DATE_COLUMNS_FOR_DIFFS = 8
ONEHOT_MAX_LEVELS = 30

# --- split / tuning -----------------------------------------------------------------
SPLIT = (0.7, 0.2, 0.1)
MIN_CLASS_ROWS_PER_PART = 20
CV_FOLDS = 5
SUBSET_THRESHOLD = 100_000
TUNING_PATIENCE = 30
TUNING_MAX_TRIALS = 100
EARLY_STOPPING_ROUNDS = 50
SMOKE_TEST_SECONDS = 10.0
MAX_CANDIDATES = 3

# --- decision rule ------------------------------------------------------------------
DECISION_PASSES = 3
DECISION_STEPS = (0.25, -0.25, 0.5, -0.5)
DECISION_MIN_GAIN = 0.002
DECISION_MAX_FPR = 0.05
DECISION_START_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)   # start weights prior^-alpha; 0 = plain argmax

# --- verdict ------------------------------------------------------------------------
WEAK_RECALL = 0.5
MIN_TEST_ROWS_TO_JUDGE = 5

# --- LLM ----------------------------------------------------------------------------
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen3.8-27b"
LLM_RETRIES = 2
LLM_TIMEOUT_S = 120.0
LLM_MAX_TOKENS = 6000            # cap on the answer length per call (includes reasoning tokens)
LLM_REASONING_EFFORT = "low"     # sent to OpenRouter only; keeps reasoning models fast
TUNING_MIN_SHARE = 0.3           # share of the time limit tuning always gets, even after slow LLM calls
PRICE_IN_PER_M = 0.035           # USD per 1M input tokens, used when the provider reports no cost
PRICE_OUT_PER_M = 1.50           # USD per 1M output tokens

# --- memory -------------------------------------------------------------------------
MEMORY_TEXT_WEIGHT = 0.7
MEMORY_TOP_K = 5


@dataclass
class Settings:
    """Everything one run needs. Paths are resolved relative to the working directory."""

    train_path: str = ""
    target: str = ""
    # LLM access
    base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
    api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))
    model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", DEFAULT_MODEL))
    price_in_per_m: float = field(default_factory=lambda: float(os.environ.get("LLM_PRICE_IN_PER_M", PRICE_IN_PER_M)))
    price_out_per_m: float = field(default_factory=lambda: float(os.environ.get("LLM_PRICE_OUT_PER_M", PRICE_OUT_PER_M)))
    llm_cache: bool = field(default_factory=lambda: os.environ.get("AUTOML_LLM_CACHE", "1") != "0")
    llm_cache_dir: str = ".llm_cache"
    llm_max_tokens: int = LLM_MAX_TOKENS
    llm_reasoning_effort: str = LLM_REASONING_EFFORT
    # optional limits
    max_cost_usd: float | None = None
    max_minutes: float | None = None
    min_quality: float | None = None        # balanced accuracy as a fraction (0.8 = 80 %)
    # optional context
    use_case: str = ""
    extra_info: str = ""
    # advanced
    subset_threshold: int = SUBSET_THRESHOLD
    max_train_rows: int = MAX_TRAIN_ROWS
    seed: int = 42
    profile_rows: int = PROFILE_ROWS
    chunksize: int = CHUNKSIZE
    tuning_patience: int = TUNING_PATIENCE
    tuning_max_trials: int = TUNING_MAX_TRIALS
    # folders
    runs_dir: str = "runs"
    memory_dir: str = field(default_factory=lambda: os.environ.get("AUTOML_MEMORY_DIR", "memory/runs"))
    use_gpu: bool = False

    def run_dir_root(self) -> Path:
        return Path(self.runs_dir)
