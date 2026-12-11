"""Shared test helpers: tiny stub translators so tests need no models or internet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from src.base import Translator
from src.data_loader import load_csv


class StubTranslator(Translator):
    """Returns the reference with an optional corruption. FOR TESTS ONLY."""

    def __init__(self, name, kind, refs_by_source, corrupt=None, fail_on=()):
        self.name, self.kind = name, kind
        self.refs, self.corrupt, self.fail_on = refs_by_source, corrupt, set(fail_on)
        self.latencies, self.errors = [], []

    def is_available(self):
        return True, "ok"

    def translate_batch(self, sentences, progress=None):
        out = []
        for i, s in enumerate(sentences):
            if s in self.fail_on:
                out.append(None)
                self.errors.append(f"sentence {i + 1}: simulated failure")
            else:
                ref = self.refs[s]
                out.append(self.corrupt(ref) if self.corrupt else ref)
            self.latencies.append(0.01)
            if progress:
                progress(i + 1, len(sentences))
        return out


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    return load_csv(n=12)


@pytest.fixture()
def stubs(dataset):
    refs = dict(zip(dataset["source"], dataset["reference"]))
    first_words = lambda r: " ".join(r.split()[:3]) + "।"   # truncated translation
    return {
        "traditional": StubTranslator("Stub NMT", "traditional-nmt", refs, corrupt=first_words),
        "llm": StubTranslator("Stub LLM", "llm", refs, fail_on=[dataset["source"][2]]),
    }
