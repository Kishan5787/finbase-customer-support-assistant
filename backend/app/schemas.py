from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None

class SourceReference(BaseModel):
    document: str
    page: int
    section: str
    category: str
    relevance: float

class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    grounded: bool
    mode: str
    conversation_id: str
    retrieved_count: int
