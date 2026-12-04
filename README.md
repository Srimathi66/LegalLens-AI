# LegalLens AI — Legal Contract Intelligence System

A Flask-based educational prototype for contract text extraction, clause detection, transparent rule-based risk flags, obligation/date/amount extraction, TF-IDF comparison, retrieval-based contract Q&A, SQLite history, and PDF reports.

## Requirements
- Python 3.11 or 3.12 recommended
- Windows, macOS, or Linux

## Windows installation (VS Code terminal / Command Prompt)

```bat
cd path\to\legallens_ai
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If `py -3.11` is not available, try:
```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## macOS / Linux

```bash
cd path/to/legallens_ai
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

## Features
1. PDF, DOCX, and TXT uploads (15 MB limit)
2. Clause detection using regex patterns
3. Explainable heuristic risk flags
4. Dates, amounts, party-pair patterns, and obligation phrase extraction
5. TF-IDF / cosine similarity comparison for two documents
6. Retrieval-based contract question-answering with supporting passages
7. SQLite analysis history
8. Downloadable PDF report

## Folder structure
- `app.py`: Flask routes, database, upload and report handling
- `analyzer.py`: extraction and NLP logic
- `templates/`: HTML pages
- `static/style.css`: website styling
- `uploads/`: temporary/stored uploaded documents
- `reports/`: generated PDF reports
- `legallens.db`: created automatically on first run

## Important limitations
- Scanned PDFs may require OCR; this prototype extracts embedded PDF text.
- Clause detection uses keyword patterns and may miss clauses or return false positives.
- The risk score is a heuristic for prioritizing human review, not a probability or legal conclusion.
- The Q&A feature retrieves similar passages; it is not a generative legal AI.
- Similarity is not legal equivalence and does not reliably detect contradictions.
- Before using real client documents, add authentication, access controls, encryption, retention/deletion policies, secure secret management, and legal/privacy review. Do not expose the Flask development server publicly.
