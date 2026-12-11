"""Text normalisation and tokenisation for English (source) and Hindi (target).

Why not nltk.word_tokenize or a plain \\w+ regex?
Python's \\w does NOT match Devanagari vowel signs (matras such as ै in "है"),
so \\w+ would cut Hindi words into pieces. We therefore split on whitespace and
peel punctuation (including the Hindi danda "।") off the word edges instead.
"""
import re
import unicodedata
from typing import List

_PUNCT = r'.,!?;:()"“”‘’।॥'
_TOKEN_RE = re.compile(rf"[{re.escape(_PUNCT)}]|[^\s{re.escape(_PUNCT)}]+")


def normalize_text(text: str) -> str:
    """Unicode NFC + collapse whitespace. Keeps case (METEOR/BLEU handle it)."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\u200b", "")  # zero-width space
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    """Language-independent tokeniser used for BLEU, METEOR and POS tagging."""
    return _TOKEN_RE.findall(normalize_text(text))


def to_tokenized_string(text: str) -> str:
    """'आज मौसम अच्छा है।' -> 'आज मौसम अच्छा है ।' (what the metrics compare)."""
    return " ".join(tokenize(text))


def devanagari_ratio(text: str) -> float:
    """Share of letters that are Devanagari. A low value on Hindi output means
    the system left English words untranslated or answered in the wrong script."""
    letters = [c for c in str(text) if c.isalpha() or "\u0900" <= c <= "\u097f"]
    if not letters:
        return 0.0
    dev = sum(1 for c in letters if "\u0900" <= c <= "\u097f")
    return dev / len(letters)
