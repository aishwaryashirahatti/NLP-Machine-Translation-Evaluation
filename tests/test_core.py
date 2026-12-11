import pandas as pd
import pytest

from src import analysis
from src.data_loader import load_csv, load_dataframe
from src.evaluation import corpus_table, load_results, run_experiment, save_results
from src.linguistics import SourceAnalyzer
from src.llm_mt import ImportedLLMTranslator, build_prompt, clean_llm_output
from src.metrics import compute_metrics, sentence_chrf
from src.preprocessing import devanagari_ratio, normalize_text, tokenize


def test_hindi_tokenizer_keeps_matras_and_splits_danda():
    assert tokenize("आज मौसम बहुत सुहावना है।") == ["आज", "मौसम", "बहुत", "सुहावना", "है", "।"]
    assert tokenize("Don't stop, please.") == ["Don't", "stop", ",", "please", "."]


def test_normalize_and_script_ratio():
    assert normalize_text("  a \n  b ") == "a b"
    assert devanagari_ratio("नमस्ते") == 1.0
    assert devanagari_ratio("hello") == 0.0


def test_dataset_shape_and_validation():
    df = load_csv()
    assert len(df) == 40 and {"id", "source", "reference", "category"} <= set(df.columns)
    with pytest.raises(ValueError):
        load_dataframe(pd.DataFrame({"source": ["a"]}))


def test_metrics_identical_vs_different():
    same, _, _ = compute_metrics(["आज मौसम बहुत सुहावना है।"], ["आज मौसम बहुत सुहावना है।"], False)
    diff, _, _ = compute_metrics(["बिल्कुल अलग बात"], ["आज मौसम बहुत सुहावना है।"], False)
    assert same["BLEU"] == pytest.approx(100) and same["chrF"] == pytest.approx(100)
    assert same["METEOR"] > 90
    assert diff["BLEU"] < 5 and diff["chrF"] < same["chrF"]
    assert sentence_chrf("x", "x") == pytest.approx(100)


def test_metrics_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics(["a"], ["a", "b"], False)


@pytest.mark.parametrize("prefer_spacy", [True, False])
def test_linguistic_analysis(prefer_spacy):
    a = SourceAnalyzer(prefer_spacy=prefer_spacy)
    r = a.analyze("Although the exam was difficult, most of the students passed.")
    assert r["n_tokens"] == 12 and r["n_clauses"] >= 2 and r["parse_depth"] >= 2
    assert any(tag == "NOUN" for _, tag in r["pos_tags"])


def test_llm_output_cleaning_and_prompt():
    assert clean_llm_output('```\nHindi: "आज मौसम अच्छा है।"\n```') == "आज मौसम अच्छा है।"
    assert "Hindi" in build_prompt("Hello")


def test_full_experiment_same_sentences_and_failures(dataset, stubs, tmp_path, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "TRANSLATIONS_CSV", tmp_path / "t.csv")
    monkeypatch.setattr(config, "SENTENCE_SCORES_CSV", tmp_path / "s.csv")
    monkeypatch.setattr(config, "SUMMARY_JSON", tmp_path / "s.json")

    result = run_experiment(dataset, stubs, use_bertscore=False)
    s = result["summary"]
    assert s["n_input"] == 12 and s["n_evaluated"] == 11 and s["n_excluded_failures"] == 1
    # both systems scored on exactly the same ids
    ids = result["sentence_scores"].groupby("system")["id"].apply(set)
    assert ids["traditional"] == ids["llm"]
    # LLM stub returns the reference -> perfect; truncated NMT stub is worse
    table = corpus_table(s)
    assert table.loc["Stub LLM", "chrF"] == pytest.approx(100, abs=0.01)
    assert table.loc["Stub NMT", "chrF"] < 100

    save_results(result)
    loaded = load_results()
    assert loaded["summary"]["n_evaluated"] == 11

    scores = analysis.attach_features(result["sentence_scores"], result["translations"])
    boot = analysis.paired_bootstrap(scores, "chrF", "llm", "traditional", n_resamples=200)
    assert boot["mean_difference"] > 0 and boot["n"] == 11
    assert not analysis.group_table(scores, "length_bucket").empty
    assert not analysis.biggest_gaps(scores, result["translations"], "llm", "traditional").empty
    assert analysis.save_all_figures(result, tmp_path / "figs")


def test_single_system_when_llm_missing(dataset, stubs):
    result = run_experiment(dataset, {"traditional": stubs["traditional"], "llm": None},
                            use_bertscore=False)
    assert list(result["summary"]["systems"]) == ["traditional"]
    assert any("not available" in n for n in result["summary"]["notes"])


def test_imported_llm_translator(tmp_path):
    csv = tmp_path / "llm.csv"
    pd.DataFrame({"id": [1, 2], "translation": ["नमस्ते", None]}).to_csv(csv, index=False)
    t = ImportedLLMTranslator(csv, {"Hello": 1, "Bye": 2})
    assert t.translate_batch(["Hello", "Bye", "Unknown"]) == ["नमस्ते", None, None]


def test_imported_numbered_txt(tmp_path):
    f = tmp_path / "reply.txt"
    f.write_text("1. नमस्ते\n2) अलविदा\nextra line\n", encoding="utf-8")
    t = ImportedLLMTranslator(f, {"Hello": 1, "Bye": 2})
    assert t.translate_batch(["Hello", "Bye"]) == ["नमस्ते", "अलविदा"]
