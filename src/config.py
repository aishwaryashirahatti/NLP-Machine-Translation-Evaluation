"""Central configuration. Every other module imports its settings from here,
so changing a model name or path means editing exactly one file (or .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY etc. from a local .env file if present

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---- Language pair -------------------------------------------------------
SOURCE_LANG = "en"
TARGET_LANG = "hi"
SOURCE_LANG_NAME = "English"
TARGET_LANG_NAME = "Hindi"

# ---- Dataset -------------------------------------------------------------
DEFAULT_DATASET = DATA_DIR / "sample_en_hi.csv"

# ---- Traditional MT (dedicated neural MT model, not an LLM) --------------
TRADITIONAL_MODEL = os.getenv("TRADITIONAL_MODEL", "Helsinki-NLP/opus-mt-en-hi")
TRADITIONAL_NUM_BEAMS = 4
TRADITIONAL_BATCH_SIZE = 8

# ---- LLM translation -----------------------------------------------------
# LLM_BACKEND: "gemini" (API), "local" (open LLM run on your machine), "none"
LLM_BACKEND = os.getenv("LLM_BACKEND", "gemini").lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# Model ids change over time - if you get a "model not found" error, open
# Google AI Studio, pick a current Flash model and put its id in .env.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_REQUEST_DELAY_S = float(os.getenv("LLM_REQUEST_DELAY_S", "1.0"))  # free-tier rate limits
LLM_MAX_RETRIES = 5

# ---- Metrics -------------------------------------------------------------
BERTSCORE_MODEL = "bert-base-multilingual-cased"  # supports Hindi, ~700 MB download

# ---- Output files --------------------------------------------------------
TRANSLATIONS_CSV = RESULTS_DIR / "translations.csv"
SENTENCE_SCORES_CSV = RESULTS_DIR / "sentence_scores.csv"
SUMMARY_JSON = RESULTS_DIR / "summary.json"
