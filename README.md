# Research Topic Classifier

## 1. What it does

A Streamlit app suggests one of three topics for an English biomedical paper title: pulmonary fibrosis, heart failure, or type 2 diabetes. It is a prototype for sorting literature for manual review. FastAPI runs a TF–IDF and logistic regression pipeline. The chart shows the scores for all three topics.

## 2. Where it runs

Run locally with FastAPI at http://127.0.0.1:8000 and Streamlit at http://localhost:8501. The Streamlit client reads the optional RESEARCH_API_URL environment variable if the API uses a different address.

## 3. What is in this repository

- `client/` contains the Streamlit app and its dependencies.
- `server/` contains the FastAPI server, model training script, and server dependencies.
- `data/titles.csv` contains PubMed identifiers, article titles, and dataset labels.
- `data/collect.py` records how the dataset was collected. Training uses the included CSV and can run without querying PubMed.

The records come from [PubMed](https://pubmed.ncbi.nlm.nih.gov/) via [NCBI E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/). The collection script queries English papers published in 2018–2024 in the PMC Open Access subset. Each topic comes from a matching MeSH Major Topic search, excluding records indexed under either of the other two major headings. It removes repeated normalized titles. The CSV contains bibliographic metadata. Each paper has its own licensing terms.

## 4. How to run it locally

With Python 3.12, run these commands from the repository root:

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```sh
python -m pip install -r server/requirements.txt -r client/requirements.txt
python server/train.py
python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
```

In a second terminal at the repository root, activate the same environment and run:

```sh
python -m streamlit run client/app.py --server.port 8501
```

Open http://localhost:8501. Select a held-out title or enter your own title, then click **Classify title**. Training uses a stratified 75/25 split and writes the trained model and `server/evaluation.json` locally. The evaluation file includes accuracy, per-class results, a confusion matrix, and some observed errors. The trained file is generated after cloning.

## 5. Limits

The model only represents three topics and uses titles alone. MeSH labels reflect the indexed article, which may have more information than the title. Evaluation holds out papers from the collected sample, so the scores may change on newer papers, unrelated topics, or other sources. Scores are relative to the three classes and their calibration was not tested. The app flags a top-two score gap below 15 percentage points or fewer than three recognized features. These are display heuristics and need validation before use outside this prototype. Even a large score gap can be wrong. The app does not provide clinical advice.

## 6. AI use

I used ChatGPT to brainstorm project ideas, help with translation, and coding and generate the initial README draft. I chose the research-title classification idea because it connects to my research interests.