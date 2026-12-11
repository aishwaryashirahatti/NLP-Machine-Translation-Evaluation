"""Smoke-test the Streamlit app headlessly using saved stub results."""
from streamlit.testing.v1 import AppTest

from src import config
from src.evaluation import run_experiment, save_results


def test_app_renders_results_tab(dataset, stubs, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRANSLATIONS_CSV", tmp_path / "t.csv")
    monkeypatch.setattr(config, "SENTENCE_SCORES_CSV", tmp_path / "s.csv")
    monkeypatch.setattr(config, "SUMMARY_JSON", tmp_path / "s.json")
    save_results(run_experiment(dataset, stubs, use_bertscore=False))

    at = AppTest.from_file(str(config.ROOT_DIR / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 5
    assert any("Corpus-level" in s.value for s in at.subheader)
