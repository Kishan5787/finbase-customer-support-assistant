# FinBase AI Customer Support Assistant

A Python + React Retrieval-Augmented Generation (RAG) application for answering FinBase financial-policy questions using the six supplied PDFs. Answers are grounded in retrieved passages and display source filename, page, section and retrieval relevance.

## Assignment alignment
- PDF ingestion and preprocessing with PyMuPDF.
- Section-aware chunking with source/page/category metadata.
- `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Persistent ChromaDB vector store.
- Top-K semantic retrieval with a configurable distance threshold.
- Gemini generation with a low-temperature, context-only prompt; safe abstention when retrieval is insufficient.
- Server-generated citations from actual retrieved metadata.
- Session conversation history and lightweight follow-up resolution.
- React customer support interface, source cards, loading/error states and responsive layout.
- Retrieval evaluation set and Precision@4, Recall@4 and MRR script.

## Architecture
See `docs/architecture.mmd` and the extraction verification in `docs/data_quality_report.md`.

## Requirements
- Python 3.11+
- Node.js LTS + npm
- Git
- Gemini API key for natural-language LLM responses (optional for initial extractive mode)

## Run locally

### Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY to backend/.env for Gemini responses
uvicorn app.main:app --reload
```
First startup downloads the embedding model and indexes the six PDFs. This may take several minutes. API docs: http://localhost:8000/docs

### Frontend
```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```
Open the Vite URL, normally http://localhost:5173.

## Configuration
| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini API key; never commit it |
| `GEMINI_MODEL` | Gemini model name |
| `EMBEDDING_MODEL` | Sentence Transformers model |
| `VECTOR_DB_PATH` | Persistent ChromaDB directory |
| `DATA_DIR` | Folder containing six PDFs |
| `TOP_K` | Number of retrieved chunks |
| `MAX_DISTANCE` | Maximum accepted cosine distance; tune with evaluation |
| `FRONTEND_URL` | Allowed production frontend origin |

If no Gemini key is configured, the app returns retrieved excerpts in extractive fallback mode and labels that mode explicitly. It does not pretend an LLM was used.

## API
`POST /api/chat`
```json
{
  "question": "What are the personal loan foreclosure charges?",
  "conversation_id": "optional-session-id"
}
```
Response includes `answer`, `sources`, `grounded`, `mode`, `conversation_id`, and `retrieved_count`.

- `GET /api/health`
- `GET /api/categories`
- `GET /docs`

## Evaluation
Run after the knowledge base is indexed:
```bash
cd backend
python -m app.evaluation.evaluate
```
The script reports retrieval Precision@4, Recall@4 and MRR against the expected source labels in `app/evaluation/test_questions.json`. It also flags the unanswerable case for manual abstention verification.

Do not report illustrative or unrun metrics as measured results. Answer correctness, groundedness, completeness and citation accuracy require manual review against the original PDF pages. Adjust chunk size, overlap, Top-K and `MAX_DISTANCE` based on actual test outcomes.

Run unit tests:
```bash
cd backend
pytest
```

## Deployment
- Deploy the FastAPI backend from `backend/` using the included Dockerfile or `render.yaml`.
- Configure a persistent disk for ChromaDB; ephemeral filesystem storage can erase the index on restart.
- Set `GEMINI_API_KEY`, `FRONTEND_URL`, and `VECTOR_DB_PATH` in the backend host.
- Deploy `frontend/` to Vercel or Netlify; set `VITE_API_URL` to the public backend URL.
- Re-test all six knowledge-base categories, source references, follow-up questions and an unsupported question in an incognito browser.

The included Render blueprint uses a persistent disk. Check the host's current pricing and plan requirements before deployment.

## Security and limitations
- Keep API keys in environment variables.
- Retrieved PDF content is treated as data, not instructions.
- Financial values should be verified against the cited policy page before operational use.
- Conversation memory is in-process and resets on backend restart; use a persistent store for production.
- The simple relevance threshold is a starting point, not a calibrated confidence probability.
- The extractive fallback is deliberately explicit and is not represented as LLM-generated output.

## Five-minute demo outline
1. Problem and six source documents.
2. Ingestion → cleaning → chunking → embeddings → ChromaDB.
3. Query retrieval, threshold and grounded Gemini prompt.
4. Ask one question each from FD, UPI, loan and KYC; open source references.
5. Ask an unsupported question and show abstention.
6. Explain evaluation metrics, limitations and improvements.

## Original assignment
`AIML_Engineering_Assignment.docx` and all six supplied source PDFs are included in `backend/data/`.
