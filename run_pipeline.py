"""Command-line entry point: translate, evaluate, save results and figures.

Examples
  python run_pipeline.py                          # both systems, all 4 metrics
  python run_pipeline.py --n 10 --no-bertscore    # quick smoke test
  python run_pipeline.py --llm-backend local      # open LLM on your own PC
  python run_pipeline.py --llm-backend none       # traditional system only
  python run_pipeline.py --export-prompt          # make a copy-paste prompt for any chatbot
  python run_pipeline.py --llm-csv data/llm_outputs.csv   # use chatbot outputs you saved
"""
import argparse
import sys

from src import analysis, config
from src.data_loader import load_csv
from src.evaluation import corpus_table, run_experiment, save_results
from src.llm_mt import (GeminiTranslator, ImportedLLMTranslator, LocalLLMTranslator,
                        export_prompt_file)
from src.traditional_mt import MarianTranslator


def build_llm(args, df):
    if args.llm_csv:
        return ImportedLLMTranslator(args.llm_csv, dict(zip(df["source"], df["id"])))
    backend = args.llm_backend or config.LLM_BACKEND
    if backend == "none":
        return None
    llm = LocalLLMTranslator() if backend == "local" else GeminiTranslator()
    ok, reason = llm.is_available()
    if not ok:
        print(f"[!] LLM backend '{backend}' unavailable: {reason}\n"
              "    Continuing with the traditional system only (no fake LLM output).")
        return None
    return llm


def main() -> int:
    ap = argparse.ArgumentParser(description="MT evaluation: traditional NMT vs LLM")
    ap.add_argument("--dataset", default=str(config.DEFAULT_DATASET))
    ap.add_argument("--n", type=int, default=None, help="use only the first N sentences")
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--llm-backend", choices=["gemini", "local", "none"], default=None)
    ap.add_argument("--llm-csv", default=None, help="LLM outputs: CSV (id,translation) or numbered .txt reply")
    ap.add_argument("--export-prompt", action="store_true")
    ap.add_argument("--skip-traditional", action="store_true")
    args = ap.parse_args()

    df = load_csv(args.dataset, args.n)
    print(f"Loaded {len(df)} sentence pairs ({config.SOURCE_LANG}->{config.TARGET_LANG})")

    if args.export_prompt:
        path = export_prompt_file(df["source"].tolist(), df["id"].tolist(),
                                  config.DATA_DIR / "llm_prompt.txt")
        print(f"Prompt written to {path}. Paste it into a chatbot, save the reply as "
              "data/llm_outputs.txt (or a CSV with id,translation) and run with --llm-csv.")
        return 0

    systems = {"traditional": None if args.skip_traditional else MarianTranslator(),
               "llm": build_llm(args, df)}

    def progress(key, done, total):
        print(f"\r  {key:<12} {done}/{total}", end="", flush=True)
        if done == total:
            print()

    try:
        result = run_experiment(df, systems, use_bertscore=not args.no_bertscore,
                                progress=progress)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 1

    save_results(result)
    figs = analysis.save_all_figures(result, config.RESULTS_DIR / "figures")
    summary = result["summary"]

    print("\n=== Corpus-level scores (0-100, higher is better) ===")
    print(corpus_table(summary).to_string())
    print(f"\nEvaluated {summary['n_evaluated']}/{summary['n_input']} sentences "
          f"(parser: {summary['parser']})")
    for k, v in summary["systems"].items():
        print(f"  {v['name']}: mean latency {v.get('mean_latency_s', float('nan')):.2f}s, "
              f"failed sentences {v['failed_sentences']}")
    for msg in summary["notes"] + summary["warnings"]:
        print("  note:", msg)

    if {"traditional", "llm"} <= set(summary["systems"]):
        scores = analysis.attach_features(result["sentence_scores"], result["translations"])
        print("\n=== Paired bootstrap (traditional minus LLM) ===")
        for m in analysis._metrics_present(scores):
            b = analysis.paired_bootstrap(scores, m, "traditional", "llm")
            print(f"  {m:<13} diff {b['mean_difference']:+6.2f}  95% CI "
                  f"[{b['ci95_low']:+.2f}, {b['ci95_high']:+.2f}]  "
                  f"wins trad/llm/tie = {b['a_wins']}/{b['b_wins']}/{b['ties']}")
    print(f"\nSaved to {config.RESULTS_DIR} (CSV, JSON, figures/: {', '.join(figs)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
