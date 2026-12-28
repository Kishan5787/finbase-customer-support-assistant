from uuid import uuid4
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.config import FRONTEND_URL, DATA_DIR
from app.schemas import ChatRequest
from app.services.vector_store import KnowledgeBase
from app.services.chat_service import answer_question

app = FastAPI(
    title="FinBase AI Customer Support Assistant",
    description="Grounded financial support using retrieval-augmented generation.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:5173"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
kb = None
startup_status = {"ready": False, "message": "Knowledge base is initializing."}

@app.on_event("startup")
def startup():
    global kb, startup_status
    try:
        kb = KnowledgeBase()
        result = kb.ingest_if_needed(DATA_DIR)
        startup_status = {"ready": True, **result}
    except Exception as exc:
        startup_status = {"ready": False, "message": str(exc)}

@app.get("/")
def root():
    return {"service": "FinBase AI Customer Support Assistant", "docs": "/docs"}

@app.get("/api/health")
def health():
    return {**startup_status, "vector_records": kb.collection.count() if kb else 0}

@app.get("/api/categories")
def categories():
    return [
        {"id":"fixed_deposits_wealth","label":"Fixed Deposits & Wealth"},
        {"id":"payments_upi","label":"Payments, UPI & Refunds"},
        {"id":"credit_cards","label":"Credit Cards"},
        {"id":"savings_banking","label":"Savings & Banking"},
        {"id":"personal_loans","label":"Personal Loans"},
        {"id":"kyc_security","label":"KYC & Security"},
    ]

@app.post("/api/chat")
def chat(payload: ChatRequest):
    global kb
    if not payload.question.strip():
        raise HTTPException(status_code=422, detail="Please enter a question.")
    if kb is None or not startup_status.get("ready"):
        raise HTTPException(status_code=503, detail="Knowledge base is not ready. Check backend logs.")
    conversation_id = payload.conversation_id or str(uuid4())
    try:
        return answer_question(payload.question.strip(), conversation_id, kb)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to process question: {exc}")
