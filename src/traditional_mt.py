"""Traditional MT system: a dedicated neural machine translation model.

Helsinki-NLP/opus-mt-en-hi is a MarianMT encoder-decoder Transformer trained
only for English->Hindi on the OPUS parallel corpus. It is "traditional" in the
sense of being a task-specific translation model (as opposed to a general
instruction-following LLM). It is NOT phrase-based statistical MT - say so in
the viva.
"""
import time
from typing import Callable, List, Optional

from src import config
from src.base import Translator


class MarianTranslator(Translator):
    kind = "traditional-nmt"

    def __init__(self, model_name: str = config.TRADITIONAL_MODEL):
        self.model_name = model_name
        self.name = f"Traditional NMT (MarianMT: {model_name.split('/')[-1]})"
        self._tok = None
        self._model = None
        self.latencies: List[float] = []  # seconds per sentence (batch time / size)

    def is_available(self):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            import sentencepiece  # noqa: F401
        except ImportError as exc:
            return False, f"Missing package: {exc.name}. Run: pip install -r requirements.txt"
        return True, "ok (model downloads on first use, ~300 MB)"

    def _load(self):
        if self._model is None:
            import torch
            from transformers import MarianMTModel, MarianTokenizer

            self._tok = MarianTokenizer.from_pretrained(self.model_name)
            self._model = MarianMTModel.from_pretrained(self.model_name)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device).eval()

    def translate_batch(self, sentences: List[str],
                        progress: Optional[Callable[[int, int], None]] = None):
        import torch

        self._load()
        outputs: List[Optional[str]] = []
        self.latencies = []
        bs = config.TRADITIONAL_BATCH_SIZE
        for i in range(0, len(sentences), bs):
            batch = sentences[i:i + bs]
            start = time.perf_counter()
            enc = self._tok(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=256).to(self._device)
            with torch.no_grad():
                gen = self._model.generate(**enc, num_beams=config.TRADITIONAL_NUM_BEAMS,
                                           max_length=256)
            decoded = self._tok.batch_decode(gen, skip_special_tokens=True)
            per_sentence = (time.perf_counter() - start) / len(batch)
            outputs.extend(d.strip() for d in decoded)
            self.latencies.extend([per_sentence] * len(batch))
            if progress:
                progress(min(i + bs, len(sentences)), len(sentences))
        return outputs
