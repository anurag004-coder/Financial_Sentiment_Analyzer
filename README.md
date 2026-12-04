# Context-Aware Financial Sentiment Analyzer

Streamlit web application deploying a pre-trained financial DistilRoBERTa sequence classifier to evaluate corporate earnings statements and news polarity.

![Financial Sentiment Analyzer batch evaluation UI](Screenshot%202026-06-04%20191938.png)

## Live demo

- **Streamlit Cloud:** https://financialsentimentanalyzer04.streamlit.app/

## Problem

General-purpose sentiment classifiers misinterpret corporate finance idioms, frequently scoring phrases like *"slashing operating costs"* or *"restructuring"* as negative sentiment when financial markets interpret them positively.

## Approach

Deployed and evaluated the pre-trained `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` 3-class sequence classification model (`Positive`, `Negative`, `Neutral`) on CPU via Hugging Face `transformers` and Streamlit. Built both single-sentence scoring with softmax confidence output and a dynamic batch evaluation harness (`1–50` items slider) reading `financial_phrasebank.csv` (`ISO-8859-1` encoding).

## Results

| Metric | Evaluated Value | Dataset & Notes |
|---|---:|---|
| 3-Class Classification Accuracy | **98.23%** | `Financial PhraseBank` (`sentences_allagree` split, 1–50 item interactive batch evaluation) |

> **Attribution note:** The underlying `DistilRoBERTa` weights were fine-tuned by `mrm8488`; this repository implements the Streamlit deployment, `ISO-8859-1` data ingestion pipeline, and interactive batch evaluation harness.

## Architecture

1. **Text Ingestion:** Single text area or slider-controlled batch rows (`1–50` samples) from `financial_phrasebank.csv`.
2. **Model Inference (`@st.cache_resource`):** Loads `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` once in memory on CPU.
3. **Output & Table Styling:** Assigns `Positive` / `Negative` / `Neutral` labels and confidence probabilities with side-by-side ground-truth comparison.

## Tech stack

- **Language & NLP:** Python 3.11, PyTorch (`2.2.0` CPU), Hugging Face Transformers (`4.37.2`)
- **Frontend & Data:** Streamlit (`1.31.0`), Pandas (`2.2.0`)

## Run locally

**Prerequisites:** Python 3.11+

```bash
git clone https://github.com/anurag004-coder/Financial_Sentiment_Analyzer.git
cd Financial_Sentiment_Analyzer

cp .env.example .env
python -m venv venv
# Windows: .\venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
# Open http://localhost:8501
```

## Limitations and future work

- Pre-trained weights were not custom fine-tuned in this repository; domain drift on SEC 10-K risk disclosures vs. headline news is unmeasured.
- Batch inference runs synchronously on CPU, capping UI interactive batches to 50 rows per run to avoid timeouts on Streamlit Community Cloud.
- Future additions: confusion matrix summary chart per batch run and exported CSV report download.
