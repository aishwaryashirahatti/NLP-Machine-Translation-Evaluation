"""Runs every available translation system on the SAME sentences, scores them
with the SAME metrics, attaches source-side linguistic features, and saves results.

Fairness rule: a sentence is evaluated only if EVERY system that ran produced a
translation for it. Otherwise a failed API call would be scored as 0 and unfairly
punish one system. The number of excluded sentences is reported.
"""
import json
import time
from datetime import datetime
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from src import config
from src.base import Translator
from src.linguistics import SourceAnalyzer
from src.metrics import compute_metrics
from src.preprocessing import devanagari_ratio, tokenize

METRIC_COLS = ["BLEU", "chrF", "METEOR", "BERTScore_F1"]


def run_experiment(df: pd.DataFrame, systems: Dict[str, Optional[Translator]],
                   use_bertscore: bool = True, analyzer: Optional[SourceAnalyzer] = None,
                   progress: Optional[Callable[[str, int, int], None]] = None) -> Dict:
    """systems maps a short key ("traditional", "llm") to a Translator or None.
    Returns a dict with 'summary', 'translations' (wide) and 'sentence_scores' (long)."""
    sources = df["source"].tolist()
    notes, outputs, info = [], {}, {}

    for key, tr in systems.items():
        if tr is None:
            notes.append(f"'{key}' system not available - skipped.")
            continue
        ok, reason = tr.is_available()
        if not ok:
            notes.append(f"{key}: unavailable ({reason}) - skipped.")
            continue
        cb = (lambda d, t, k=key: progress(k, d, t)) if progress else None
        t0 = time.perf_counter()
        try:
            hyps = tr.translate_batch(sources, cb)
        except Exception as exc:
            notes.append(f"{key}: failed with {type(exc).__name__}: {exc}")
            continue
        lat = list(getattr(tr, "latencies", []) or [])
        outputs[key] = {"hyps": hyps, "latency": lat if len(lat) == len(hyps) else [np.nan] * len(hyps)}
        info[key] = {"name": tr.name, "kind": tr.kind,
                     "wall_time_s": round(time.perf_counter() - t0, 2),
                     "failed_sentences": int(sum(h is None for h in hyps)),
                     "errors": list(getattr(tr, "errors", []) or [])[:10]}

    if not outputs:
        raise RuntimeError("No translation system could run. " + " | ".join(notes))

    # ---- same-sentence filter -------------------------------------------------
    keep = np.array([all(o["hyps"][i] is not None for o in outputs.values())
                     for i in range(len(df))])
    if keep.sum() == 0:
        raise RuntimeError("Every sentence failed for at least one system.")
    data = df[keep].reset_index(drop=True)
    refs = data["reference"].tolist()

    # ---- source-side linguistics ---------------------------------------------
    analyzer = analyzer or SourceAnalyzer()
    feats = [analyzer.analyze(s) for s in data["source"]]
    features = pd.DataFrame({
        "id": data["id"],
        "n_tokens": [f["n_tokens"] for f in feats],
        "parse_depth": [f["parse_depth"] for f in feats],
        "n_clauses": [f["n_clauses"] for f in feats],
    })
    features["length_bucket"] = features["n_tokens"].map(SourceAnalyzer.length_bucket)

    # ---- scoring ---------------------------------------------------------------
    corpus_scores, long_parts, warnings = {}, [], []
    wide = data[["id", "source", "reference", "category"]].merge(features, on="id")
    for key, out in outputs.items():
        hyps = [h for h, k in zip(out["hyps"], keep) if k]
        lats = [l for l, k in zip(out["latency"], keep) if k]
        corpus, sent, warn = compute_metrics(hyps, refs, use_bertscore)
        corpus_scores[key] = corpus
        warnings += [f"{key}: {w}" for w in warn]
        sent.insert(0, "id", data["id"].values)
        sent.insert(1, "system", key)
        sent["hypothesis"] = hyps
        sent["latency_s"] = lats
        sent["hyp_tokens"] = [len(tokenize(h)) for h in hyps]
        sent["devanagari_ratio"] = [devanagari_ratio(h) for h in hyps]
        long_parts.append(sent)
        wide[f"hyp_{key}"] = hyps
        info[key]["mean_latency_s"] = float(np.nanmean(lats)) if len(lats) else None
        info[key]["mean_devanagari_ratio"] = float(np.mean(sent["devanagari_ratio"]))

    sentence_scores = pd.concat(long_parts, ignore_index=True)
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "language_pair": f"{config.SOURCE_LANG}->{config.TARGET_LANG}",
        "n_input": int(len(df)), "n_evaluated": int(keep.sum()),
        "n_excluded_failures": int((~keep).sum()),
        "systems": info, "corpus_scores": corpus_scores,
        "parser": analyzer.parser_name, "notes": notes, "warnings": warnings,
        "bertscore_model": config.BERTSCORE_MODEL if use_bertscore else None,
    }
    return {"summary": summary, "translations": wide, "sentence_scores": sentence_scores}


def save_results(result: Dict) -> None:
    result["translations"].to_csv(config.TRANSLATIONS_CSV, index=False, encoding="utf-8-sig")
    result["sentence_scores"].to_csv(config.SENTENCE_SCORES_CSV, index=False, encoding="utf-8-sig")
    config.SUMMARY_JSON.write_text(json.dumps(result["summary"], indent=2, ensure_ascii=False),
                                   encoding="utf-8")


def load_results() -> Optional[Dict]:
    """Load the last saved experiment, or None if there is none yet."""
    if not (config.SUMMARY_JSON.exists() and config.SENTENCE_SCORES_CSV.exists()
            and config.TRANSLATIONS_CSV.exists()):
        return None
    return {
        "summary": json.loads(config.SUMMARY_JSON.read_text(encoding="utf-8")),
        "translations": pd.read_csv(config.TRANSLATIONS_CSV),
        "sentence_scores": pd.read_csv(config.SENTENCE_SCORES_CSV),
    }


def corpus_table(summary: Dict) -> pd.DataFrame:
    """Rows = systems, columns = metrics (for display and the report)."""
    rows = {}
    for key, scores in summary["corpus_scores"].items():
        rows[summary["systems"][key]["name"]] = {m: scores.get(m) for m in METRIC_COLS}
    return pd.DataFrame(rows).T.round(2)
