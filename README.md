
# Machine Translation Evaluation Studio

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?style=flat-square&logo=googlegemini&logoColor=white)

An interactive NLP framework for evaluating and comparing Neural Machine Translation (NMT) and Large Language Model (LLM) based translation systems for English-to-Hindi translation.

## Overview

Machine translation quality cannot be reliably assessed using a single evaluation metric. This project provides a unified evaluation framework that compares task-specific neural translation models with LLM-based translation using quantitative metrics, linguistic analysis and statistical methods.

The application combines an interactive Streamlit interface with a modular Python evaluation pipeline.

## Key Features

- Side-by-side comparison of NMT and LLM translations.
- Interactive Streamlit application for translation and evaluation.
- Support for Gemini API, local LLMs and imported chatbot outputs.
- Multi-metric evaluation using BLEU, chrF, METEOR and BERTScore.
- Linguistic analysis using tokenization, POS tagging and dependency parsing.
- Sentence-level and dataset-level translation evaluation.
- Statistical comparison using paired bootstrap analysis.
- Performance analysis across sentence length, category and complexity.
- Automated tests for core application functionality.
- Export of evaluation results in CSV and JSON formats.

## System Architecture

```mermaid
flowchart TD
    A[User Input / Dataset] --> B[Streamlit UI / CLI]
    B --> C[Input Processing]
    C --> D[MarianMT]
    C --> E[LLM Translation Backend]
    D --> F[Evaluation Engine]
    E --> F
    R[Reference Translations] --> F
    F --> G[BLEU / chrF / METEOR / BERTScore]
    C --> H[Linguistic Analysis]
    G --> I[Statistical Analysis]
    H --> I
    I --> J[Results and Visualizations]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Neural Machine Translation | MarianMT |
| LLM Integration | Google Gemini API |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Natural Language Processing | spaCy, NLTK |
| Evaluation | sacreBLEU, METEOR, BERTScore |
| Testing | Pytest |

## Translation Systems

| System | Implementation |
|---|---|
| Neural Machine Translation | Helsinki-NLP/opus-mt-en-hi |
| LLM Translation | Google Gemini API |
| Local Translation | Configurable local LLM |
| Imported Translation | External chatbot-generated outputs |

## Evaluation Metrics

| Metric | Evaluation Criteria |
|---|---|
| BLEU | Word-level n-gram overlap |
| chrF | Character-level n-gram similarity |
| METEOR | Token alignment and matching |
| BERTScore | Contextual semantic similarity |

The framework uses multiple metrics to provide a broader assessment of translation quality rather than relying on a single score.

## Project Structure

```text
machine-translation-evaluation/
├── data/
│   └── sample_en_hi.csv
├── results/
├── src/
│   ├── __init__.py
│   ├── analysis.py
│   ├── base.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── linguistics.py
│   ├── llm_mt.py
│   ├── metrics.py
│   ├── preprocessing.py
│   └── traditional_mt.py
├── tests/
│   ├── conftest.py
│   ├── test_app.py
│   └── test_core.py
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
├── run_pipeline.py
└── README.md
```

## Getting Started

### 1. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Download NLP Resources

```bash
python -m spacy download en_core_web_sm
```

```bash
python -c "import nltk; [nltk.download(r) for r in ('wordnet','omw-1.4','averaged_perceptron_tagger_eng','universal_tagset')]"
```

### 4. Configure Environment Variables

Create a local `.env` file using the provided template.

```powershell
Copy-Item .env.example .env
```

Obtain a Gemini API key from [Google AI Studio](https://aistudio.google.com/) and configure it in `.env`.

Set `GEMINI_MODEL` to a model available to your API account.

The `.env` file contains private credentials and must not be committed to version control.

## Running the Application

### Streamlit Interface

```bash
python -m streamlit run app.py
```

Open the application at:

http://localhost:8501

### Quick Evaluation

```bash
python run_pipeline.py --n 5 --no-bertscore
```

### Full Evaluation

```bash
python run_pipeline.py
```

The first execution downloads the required translation and evaluation models. Subsequent executions can reuse cached models.

## Alternative Translation Backends

### Local LLM

```bash
python run_pipeline.py --llm-backend local
```

### Traditional Translation Only

```bash
python run_pipeline.py --llm-backend none
```

### Import External Chatbot Outputs

Generate the translation prompt:

```bash
python run_pipeline.py --export-prompt
```

Submit `data/llm_prompt.txt` to a chatbot and save its response as `data/llm_outputs.txt`.

Run the evaluation:

```bash
python run_pipeline.py --llm-csv data/llm_outputs.txt
```

Imported outputs are identified separately from live API-generated translations.

## Dataset and Evaluation

The included dataset contains 40 English sentences with corresponding Hindi reference translations.

Both translation systems are evaluated on comparable sentence samples using the same reference translations.

The evaluation pipeline supports:

- Sentence-level evaluation
- Aggregate metric comparison
- Paired bootstrap analysis
- Linguistic complexity analysis
- Category-based performance analysis
- Translation error analysis

Generated evaluation outputs are stored in the `results/` directory.

## Testing

Run the automated test suite:

```bash
python -m pytest -q
```

The test suite covers core processing, evaluation functionality and application behavior without requiring live translation API calls.

## Troubleshooting

| Issue | Resolution |
|---|---|
| Gemini model not found | Update `GEMINI_MODEL` in `.env` |
| API quota or rate limit | Increase `LLM_REQUEST_DELAY_S` |
| Missing spaCy model | Download `en_core_web_sm` |
| BERTScore model download failure | Run with `--no-bertscore` |
| High model memory requirements | Consider a CPU-compatible PyTorch installation |

## Limitations

- The sample dataset contains only 40 sentences, limiting the generalizability of evaluation results.
- A single reference translation may penalize valid alternative translations.
- METEOR has limited language-specific stemming and synonym support for Hindi.
- Translation quality depends on model configuration and reference quality.
- Local LLM performance depends on available computational resources.

## Future Improvements

- Evaluation on larger multilingual datasets.
- Support for additional language pairs.
- Human evaluation of translation quality.
- Expanded translation model benchmarking.


