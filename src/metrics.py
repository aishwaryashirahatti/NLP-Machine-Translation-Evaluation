"""Evaluation metrics: BLEU, chrF, METEOR, BERTScore (all reported on a 0-100 scale).

All metrics see the SAME pre-processed strings:
  hypothesis/reference -> normalize_text -> tokenize (danda split off) -> joined by spaces.

BLEU    : sacreBLEU, tokenize="none" because we already tokenised. Corpus BLEU is
          computed from pooled n-gram counts (NOT the mean of sentence BLEU).
chrF    : sacreBLEU chrF (character 6-grams, beta=2). Robust for Hindi's rich morphology.
METEOR  : NLTK. Uses exact + stem + WordNet-synonym matching; the stemmer and WordNet
          are ENGLISH resources, so on Hindi it effectively reduces to exact-match
          unigram F-mean with a fragmentation penalty. State this limitation in the report.
BERTScore: contextual-embedding similarity with multilingual BERT (semantic, not surface).
"""
from typing import Dict, List, Optional, Tuple

import nltk
import numpy as np
import pandas as pd
import sacrebleu
from nltk.translate.meteor_score import meteor_score

from src import config
from src.preprocessing import to_tokenized_string, tokenize

_bert_scorer = None  # cached: loading BERT is slow


def _ensure_wordnet() -> None:
    for res in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{res}")
        except LookupError:
            nltk.download(res, quiet=True)


# ---------------------------------------------------------------- sentence level
def sentence_bleu(hyp: str, ref: str) -> float:
    return sacrebleu.sentence_bleu(to_tokenized_string(hyp), [to_tokenized_string(ref)],
                                   tokenize="none").score


def sentence_chrf(hyp: str, ref: str) -> float:
    return sacrebleu.sentence_chrf(to_tokenized_string(hyp), [to_tokenized_string(ref)]).score


def sentence_meteor(hyp: str, ref: str) -> float:
    _ensure_wordnet()
    h, r = tokenize(hyp), tokenize(ref)
    if not h or not r:
        return 0.0
    return 100.0 * meteor_score([r], h)


def bertscore_batch(hyps: List[str], refs: List[str]) -> Tuple[List[float], List[float], List[float]]:
    """Returns (precision, recall, F1) lists on a 0-100 scale."""
    global _bert_scorer
    from bert_score import BERTScorer  # lazy: heavy import

    if _bert_scorer is None:
        _bert_scorer = BERTScorer(model_type=config.BERTSCORE_MODEL, lang=config.TARGET_LANG)
    p, r, f = _bert_scorer.score(hyps, refs)
    return [100 * float(x) for x in p], [100 * float(x) for x in r], [100 * float(x) for x in f]


# ---------------------------------------------------------------- whole system
def compute_metrics(hyps: List[str], refs: List[str], use_bertscore: bool = True
                    ) -> Tuple[Dict[str, Optional[float]], pd.DataFrame, List[str]]:
    """Score one system. Returns (corpus_scores, per_sentence_dataframe, warnings)."""
    if len(hyps) != len(refs) or not hyps:
        raise ValueError("hypotheses and references must be non-empty and equally long")
    warnings: List[str] = []
    h_tok = [to_tokenized_string(h) for h in hyps]
    r_tok = [to_tokenized_string(r) for r in refs]

    sent = pd.DataFrame({
        "BLEU": [sentence_bleu(h, r) for h, r in zip(hyps, refs)],
        "chrF": [sentence_chrf(h, r) for h, r in zip(hyps, refs)],
        "METEOR": [sentence_meteor(h, r) for h, r in zip(hyps, refs)],
    })
    corpus: Dict[str, Optional[float]] = {
        "BLEU": sacrebleu.corpus_bleu(h_tok, [r_tok], tokenize="none").score,
        "chrF": sacrebleu.corpus_chrf(h_tok, [r_tok]).score,
        "METEOR": float(sent["METEOR"].mean()),
    }

    if use_bertscore:
        try:
            _, _, f1 = bertscore_batch(list(hyps), list(refs))
            sent["BERTScore_F1"] = f1
            corpus["BERTScore_F1"] = float(np.mean(f1))
        except Exception as exc:  # no internet / missing package
            sent["BERTScore_F1"] = np.nan
            corpus["BERTScore_F1"] = None
            warnings.append(f"BERTScore skipped: {type(exc).__name__}: {exc}")
    return corpus, sent, warnings
