"""Common interface so the evaluation code can treat every system the same way."""
from abc import ABC, abstractmethod
from typing import Callable, List, Optional


class Translator(ABC):
    """A translation system. translate_batch() returns one entry per input;
    an entry is None when that sentence failed (never an empty fake result)."""

    name: str = "unnamed"
    kind: str = "unknown"  # "traditional-nmt" | "llm" | "llm-imported"

    @abstractmethod
    def is_available(self) -> tuple:
        """Return (ok: bool, reason: str). Must not download anything heavy."""

    @abstractmethod
    def translate_batch(
        self,
        sentences: List[str],
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> List[Optional[str]]:
        """Translate every sentence. progress(done, total) is called as we go."""

    def translate(self, sentence: str) -> Optional[str]:
        return self.translate_batch([sentence])[0]
