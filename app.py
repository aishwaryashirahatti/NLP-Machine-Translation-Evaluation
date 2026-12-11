"""Streamlit demo: Traditional NMT vs LLM machine translation (English -> Hindi).
Run with:  python -m streamlit run app.py
Heavy models are loaded only when you press a button, never at start-up."""
import pandas as pd
import streamlit as st

from src import analysis, config
from src.data_loader import load_csv, load_dataframe
from src.evaluation import corpus_table, load_results, run_experiment, save_results
from src.linguistics import SourceAnalyzer
from src.llm_mt import GeminiTranslator, LocalLLMTranslator
from src.metrics import compute_metrics
from src.traditional_mt import MarianTranslator

st.set_page_config(page_title="MT Evaluation Studio", page_icon="🌐", layout="wide")


# ------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading POS tagger / parser...")
def get_analyzer() -> SourceAnalyzer:
    return SourceAnalyzer()


@st.cache_resource(show_spinner=False)
def get_traditional() -> MarianTranslator:
    return MarianTranslator()


@st.cache_resource(show_spinner=False)
def get_llm(backend: str, api_key: str):
    if backend == "none":
        return None
    return LocalLLMTranslator() if backend == "local" else GeminiTranslator(api_key=api_key)


# ------------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
backend = st.sidebar.selectbox("LLM backend", ["gemini", "local", "none"],
                               index=["gemini", "local", "none"].index(
                                   config.LLM_BACKEND if config.LLM_BACKEND in ("gemini", "local", "none") else "gemini"))
api_key = st.sidebar.text_input("Gemini API key (optional if set in .env)", type="password",
                                value="") or config.GEMINI_API_KEY
use_bert = st.sidebar.checkbox("Compute BERTScore (downloads ~700 MB once)", value=True)

trad = get_traditional()
llm = get_llm(backend, api_key)
for label, tr in [("Traditional NMT", trad), ("LLM", llm)]:
    if tr is None:
        st.sidebar.warning(f"{label}: disabled")
    else:
        ok, reason = tr.is_available()
        (st.sidebar.success if ok else st.sidebar.error)(f"{label}: {reason}")

st.title("🌐 Machine Translation Evaluation Studio")
st.caption(f"{config.SOURCE_LANG_NAME} → {config.TARGET_LANG_NAME} · Traditional NMT vs LLM · "
           "BLEU · chrF · METEOR · BERTScore")

tab_try, tab_run, tab_res, tab_ling, tab_about = st.tabs(
    ["Try a sentence", "Run experiment", "Results", "Linguistic analysis", "About"])

# ------------------------------------------------------------ 1. single sentence
with tab_try:
    text = st.text_area("English sentence", "Although the exam was difficult, most of the students passed.")
    ref = st.text_input("Hindi reference (optional - enables scores)")
    if st.button("Analyse and translate", type="primary") and text.strip():
        analysis_result = get_analyzer().analyze(text)
        st.subheader("POS tags and parse")
        st.caption(f"Parser: {analysis_result['parser']} · depth {analysis_result['parse_depth']} · "
                   f"clauses {analysis_result['n_clauses']}")
        st.dataframe(pd.DataFrame(analysis_result["parse"]), use_container_width=True, hide_index=True)

        outputs = {}
        for key, tr in [("traditional", trad), ("llm", llm)]:
            if tr is None or not tr.is_available()[0]:
                outputs[key] = (None, "system unavailable")
                continue
            with st.spinner(f"Translating with {tr.name}..."):
                try:
                    outputs[key] = (tr.translate(text), "")
                except Exception as exc:
                    outputs[key] = (None, f"{type(exc).__name__}: {exc}")

        cols = st.columns(2)
        for col, (key, tr) in zip(cols, [("traditional", trad), ("llm", llm)]):
            hyp, err = outputs[key]
            with col:
                st.markdown(f"**{tr.name if tr else 'LLM (disabled)'}**")
                if hyp:
                    st.success(hyp)
                    if ref.strip():
                        scores, _, warn = compute_metrics([hyp], [ref], use_bert)
                        st.json({k: (round(v, 2) if v is not None else None) for k, v in scores.items()})
                        for w in warn:
                            st.warning(w)
                else:
                    st.error(err or "No translation produced")

# ------------------------------------------------------------ 2. experiment
with tab_run:
    st.write("Both systems translate the **same** sentences; metrics are computed against the same references.")
    source = st.radio("Dataset", ["Bundled sample (40 sentences)", "Upload CSV (id, source, reference)"],
                      horizontal=True)
    df = None
    if source.startswith("Bundled"):
        df = load_csv()
    else:
        up = st.file_uploader("CSV file", type="csv")
        if up:
            try:
                df = load_dataframe(pd.read_csv(up))
            except Exception as exc:
                st.error(f"Could not read dataset: {exc}")
    if df is not None:
        n = st.slider("Number of sentences", 5, len(df), min(len(df), 40))
        st.dataframe(df.head(n), use_container_width=True, hide_index=True)
        if st.button("Run full evaluation", type="primary"):
            bar, status = st.progress(0.0), st.empty()

            def progress(key, done, total):
                bar.progress(done / total)
                status.write(f"{key}: {done}/{total} sentences")

            try:
                result = run_experiment(df.head(n), {"traditional": trad, "llm": llm},
                                        use_bertscore=use_bert, analyzer=get_analyzer(),
                                        progress=progress)
                save_results(result)
                st.session_state["result"] = result
                st.success("Done - open the Results tab.")
            except Exception as exc:
                st.error(f"Experiment failed: {exc}")

# ------------------------------------------------------------ 3. results
result = st.session_state.get("result") or load_results()
with tab_res:
    if not result:
        st.info("No results yet. Run an experiment first (or run `python run_pipeline.py`).")
    else:
        summary = result["summary"]
        st.caption(f"Created {summary['created']} · evaluated {summary['n_evaluated']}/"
                   f"{summary['n_input']} sentences")
        for msg in summary["notes"] + summary["warnings"]:
            st.warning(msg)
        st.subheader("Corpus-level scores")
        st.dataframe(corpus_table(summary), use_container_width=True)
        c1, c2 = st.columns(2)
        c1.pyplot(analysis.plot_corpus_metrics(summary))
        c2.pyplot(analysis.plot_latency(summary))

        scores = analysis.attach_features(result["sentence_scores"], result["translations"])
        if {"traditional", "llm"} <= set(summary["systems"]):
            st.subheader("Is the difference real? (paired bootstrap, traditional − LLM)")
            rows = [analysis.paired_bootstrap(scores, m, "traditional", "llm")
                    for m in analysis._metrics_present(scores)]
            st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True, hide_index=True)
            st.caption("If the 95% interval contains 0, the data do not show a clear winner.")

        st.subheader("Quality by sentence complexity")
        grp = st.selectbox("Group by", ["length_bucket", "category", "n_clauses", "parse_depth"])
        metric = st.selectbox("Metric", analysis._metrics_present(scores))
        st.pyplot(analysis.plot_group(scores, grp, metric))
        st.dataframe(analysis.group_table(scores, grp, metric), use_container_width=True)

        st.subheader("Translations")
        st.dataframe(result["translations"], use_container_width=True, hide_index=True)
        if {"traditional", "llm"} <= set(summary["systems"]):
            st.subheader("Sentences where the systems differ most (error analysis)")
            st.dataframe(analysis.biggest_gaps(scores, result["translations"], "traditional", "llm", metric),
                         use_container_width=True, hide_index=True)
        st.subheader("Metric agreement (Spearman)")
        st.dataframe(analysis.metric_correlation(scores), use_container_width=True)
        st.download_button("Download translations CSV",
                           result["translations"].to_csv(index=False).encode("utf-8-sig"),
                           "translations.csv", "text/csv")
        st.download_button("Download sentence scores CSV",
                           result["sentence_scores"].to_csv(index=False).encode("utf-8-sig"),
                           "sentence_scores.csv", "text/csv")

# ------------------------------------------------------------ 4. linguistics
with tab_ling:
    sample = load_csv()
    an = get_analyzer()
    analyses = [an.analyze(s) for s in sample["source"]]
    st.caption(f"Parser in use: {an.parser_name}")
    st.pyplot(analysis.plot_pos_distribution(SourceAnalyzer.pos_distribution(analyses)))
    feat = pd.DataFrame({"sentence": sample["source"],
                         "tokens": [a["n_tokens"] for a in analyses],
                         "parse depth": [a["parse_depth"] for a in analyses],
                         "clauses": [a["n_clauses"] for a in analyses]})
    st.dataframe(feat, use_container_width=True, hide_index=True)

# ------------------------------------------------------------ 5. about
with tab_about:
    st.markdown(f"""
**Traditional system:** `{config.TRADITIONAL_MODEL}` - a task-specific MarianMT neural translation model.
**LLM system:** Gemini API (or a local open LLM). If no LLM is available the app evaluates only the
traditional system; it never substitutes fake output.

**Metrics:** BLEU and chrF (sacreBLEU), METEOR (NLTK - its stemmer/WordNet are English-only, so on Hindi it
behaves like exact matching), BERTScore (multilingual BERT).

**Caveats:** the bundled references are a single human translation per sentence, so any metric
penalises valid paraphrases. 40 sentences give wide confidence intervals; use `--dataset` with a larger
benchmark for stronger claims.
""")
