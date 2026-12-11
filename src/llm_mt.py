"""LLM-based translation systems.

Three interchangeable backends (all return None for sentences that failed):
  * GeminiTranslator        - Google Gemini via API (free tier available)
  * LocalLLMTranslator      - an open instruction-tuned LLM run on your own PC
  * ImportedLLMTranslator   - translations you produced elsewhere (e.g. pasted
                              a prompt into any chatbot) and saved as a CSV;
                              labelled as imported, never as a live API call.
If none is usable the project reports "LLM unavailable" and evaluates only the
traditional system - nothing is faked.
"""
import re
import time
from pathlib import Path
from typing import Callable, List, Optional

import pandas as pd

from src import config
from src.base import Translator

PROMPT_TEMPLATE = (
    "Translate the following {src} sentence into {tgt}. "
    "Reply with ONLY the {tgt} translation: no explanation, no transliteration, "
    "no quotation marks.\n\n{src}: {text}\n{tgt}:"
)


def build_prompt(text: str) -> str:
    return PROMPT_TEMPLATE.format(src=config.SOURCE_LANG_NAME,
                                  tgt=config.TARGET_LANG_NAME, text=text)


def clean_llm_output(raw: str) -> str:
    """Keep only the translation: drop code fences, a leading 'Hindi:' label
    and wrapping quotes; if the model added extra lines, keep the first one."""
    text = (raw or "").replace("```", "\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    line = re.sub(rf"^({config.TARGET_LANG_NAME}|हिन्दी|हिंदी)\s*:\s*", "", lines[0], flags=re.I)
    return line.strip().strip('"“”\'‘’').strip()


class GeminiTranslator(Translator):
    kind = "llm"

    def __init__(self, api_key: str = "", model: str = ""):
        self.api_key = (api_key or config.GEMINI_API_KEY).strip()
        self.model = model or config.GEMINI_MODEL
        self.name = f"LLM (Gemini API: {self.model})"
        self.latencies: List[float] = []
        self.errors: List[str] = []

    def is_available(self):
        if not self.api_key:
            return False, "GEMINI_API_KEY not set (see .env.example)"
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return False, "Package google-genai not installed"
        return True, "ok"

    def _call(self, client, text: str) -> str:
        resp = client.models.generate_content(
            model=self.model, contents=build_prompt(text),
            config={"temperature": 0.0})
        return clean_llm_output(resp.text)

    def translate_batch(self, sentences: List[str],
                        progress: Optional[Callable[[int, int], None]] = None):
        from google import genai

        client = genai.Client(api_key=self.api_key)
        results: List[Optional[str]] = []
        self.latencies, self.errors = [], []
        for i, text in enumerate(sentences):
            out, err, start = None, "", time.perf_counter()
            for attempt in range(config.LLM_MAX_RETRIES):
                try:
                    out = self._call(client, text) or None
                    if out is None:
                        err = "empty response"
                    break
                except Exception as exc:  # rate limit, network, bad model id...
                    err = f"{type(exc).__name__}: {exc}"
                    time.sleep(min(2 ** attempt, 30))  # exponential backoff
            self.latencies.append(time.perf_counter() - start)
            if out is None:
                self.errors.append(f"sentence {i + 1}: {err}")
            results.append(out)
            if progress:
                progress(i + 1, len(sentences))
            time.sleep(config.LLM_REQUEST_DELAY_S)
        return results


class LocalLLMTranslator(Translator):
    """Open instruction-tuned LLM on your machine. Works offline after the first
    download (~3 GB for the 1.5B model). Small models are noticeably weaker at
    Hindi than Gemini - report that honestly."""

    kind = "llm"

    def __init__(self, model: str = ""):
        self.model_name = model or config.LOCAL_LLM_MODEL
        self.name = f"LLM (local: {self.model_name.split('/')[-1]})"
        self._tok = self._model = None
        self.latencies: List[float] = []
        self.errors: List[str] = []

    def is_available(self):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            return False, f"Missing package: {exc.name}"
        return True, "ok (model downloads on first use)"

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device).eval()

    def translate_batch(self, sentences, progress=None):
        import torch

        self._load()
        results: List[Optional[str]] = []
        self.latencies, self.errors = [], []
        for i, text in enumerate(sentences):
            start = time.perf_counter()
            try:
                chat = [{"role": "user", "content": build_prompt(text)}]
                ids = self._tok.apply_chat_template(
                    chat, add_generation_prompt=True, return_tensors="pt").to(self._device)
                with torch.no_grad():
                    out = self._model.generate(ids, max_new_tokens=160, do_sample=False)
                raw = self._tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
                results.append(clean_llm_output(raw) or None)
            except Exception as exc:
                self.errors.append(f"sentence {i + 1}: {exc}")
                results.append(None)
            self.latencies.append(time.perf_counter() - start)
            if progress:
                progress(i + 1, len(sentences))
        return results


class ImportedLLMTranslator(Translator):
    """Reads LLM translations saved either as a CSV (columns: id, translation) or as
    the chatbot's raw numbered reply in a .txt file ("1. ...", "2. ...").
    Rows are matched to sentences through the dataset ids."""

    kind = "llm-imported"

    def __init__(self, csv_path, id_by_source: dict, label: str = "imported chatbot output"):
        self.csv_path = Path(csv_path)
        self.id_by_source = id_by_source
        self.name = f"LLM ({label})"
        self.latencies: List[float] = []
        self.errors: List[str] = []

    def is_available(self):
        if not self.csv_path.exists():
            return False, f"File not found: {self.csv_path}"
        return True, "ok"

    def translate_batch(self, sentences, progress=None):
        if self.csv_path.suffix.lower() == ".txt":
            lookup = {}
            for line in self.csv_path.read_text(encoding="utf-8").splitlines():
                m = re.match(r"^\s*(\d+)\s*[.)]\s*(.+)$", line)
                if m:
                    lookup[int(m.group(1))] = m.group(2)
        else:
            table = pd.read_csv(self.csv_path)
            if not {"id", "translation"} <= set(table.columns):
                raise ValueError("Imported file needs columns: id, translation")
            lookup = dict(zip(table["id"].astype(int), table["translation"]))
        out = []
        for i, s in enumerate(sentences):
            val = lookup.get(int(self.id_by_source.get(s, -1)))
            out.append(clean_llm_output(val) if isinstance(val, str) and val.strip() else None)
            if progress:
                progress(i + 1, len(sentences))
        return out


def get_llm_translator(backend: str = "", **kwargs) -> Optional[Translator]:
    """Return the requested LLM translator, or None when it cannot run."""
    backend = (backend or config.LLM_BACKEND).lower()
    if backend == "none":
        return None
    translator = LocalLLMTranslator() if backend == "local" else GeminiTranslator(**kwargs)
    ok, _ = translator.is_available()
    return translator if ok else None


def export_prompt_file(sentences: List[str], ids: List[int], path) -> Path:
    """Write a copy-paste prompt for any chatbot (manual fallback)."""
    path = Path(path)
    lines = [f"Translate each numbered {config.SOURCE_LANG_NAME} sentence into "
             f"{config.TARGET_LANG_NAME}. Reply with the same numbering, one translation "
             "per line, nothing else.", ""]
    lines += [f"{i}. {s}" for i, s in zip(ids, sentences)]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
