# Traffic Mitra 2.0 — Capstone Project 2

An educational road-safety awareness platform extending the original Traffic Mitra RAG chatbot.

## Capstone 1 foundation retained
- FastAPI backend and responsive browser UI
- Google Gemini embeddings and grounded answer generation
- FAISS semantic retrieval over local PDF/Markdown resources
- Source filenames, PDF page numbers, similarity scores and retrieved excerpts
- Refusal when the knowledge base does not contain sufficiently relevant evidence

## Capstone 2 additions
- Road-safety learning dashboard with topic progress
- Interactive road-safety quiz with score and explanations
- Personal safety checklist that can be marked complete
- Road-observation / hazard log with category, severity, description and optional area label
- SQLite persistence for quiz attempts, checklist progress and observations
- Knowledge document upload endpoint for PDF/Markdown files
- Searchable RAG source panel and API health diagnostics

The observation log is a private local record in this prototype. It does not publish reports, dispatch responders, verify hazards, or replace official reporting channels.

## Requirements
- Python 3.10+
- Google Gemini API key from Google AI Studio
- Internet access for Gemini embeddings and (unless local excerpt mode is selected) answer generation

## Setup — macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY
python build_knowledge_base.py --force
uvicorn app:app --reload
```

## Setup — Windows PowerShell
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY
python build_knowledge_base.py --force
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. API documentation: http://127.0.0.1:8000/docs

## Configuration
See `.env.example`. `TEMPORARY_LOCAL_MODE=true` displays retrieved excerpts without Gemini answer generation. Gemini embeddings are still required for semantic retrieval. The relevance threshold is a cosine similarity, not a probability.

## Knowledge sources
Place appropriately licensed `.pdf` and `.md` files in `data/`, then run:
```bash
python build_knowledge_base.py --force
```
PDF page numbers are retained. Scanned/image-only PDFs require OCR before they can be indexed. Do not upload confidential or personal documents.

## Tests
```bash
python -m pytest -q
```
Tests use local fake embeddings and do not call Gemini or consume API credits.

## Safety and privacy
Traffic Mitra is for education and general awareness only. It is not legal advice, emergency dispatch, a live traffic feed, an official road-condition service, or a substitute for local authorities. It intentionally avoids stating fines or legal requirements. For current requirements, consult official authorities. In an emergency, contact locally verified emergency services. Do not enter sensitive personal data in the observation log.
