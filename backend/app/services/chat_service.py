
from collections import defaultdict, deque

from app.config import TOP_K, MAX_DISTANCE
from app.services.llm_service import generate_answer, ABSTENTION


_HISTORY = defaultdict(lambda: deque(maxlen=8))


def is_product_mismatch(question: str, hits: list[dict]) -> bool:
    """
    Reject questions about financial products that are not
    represented in the retrieved document categories.
    """

    q = question.lower()

    categories = {
        str(hit.get("metadata", {}).get("category", "")).lower()
        for hit in hits
    }

    product_requirements = {
        "home_loan": [
            "home loan",
            "housing loan",
            "mortgage",
            "home mortgage",
        ],
        "car_loan": [
            "car loan",
            "vehicle loan",
            "auto loan",
        ],
        "education_loan": [
            "education loan",
            "student loan",
        ],
    }

    supported_categories = {
        "home_loan": {
            "home_loans",
            "home_loan",
            "mortgages",
        },
        "car_loan": {
            "car_loans",
            "car_loan",
            "vehicle_loans",
        },
        "education_loan": {
            "education_loans",
            "education_loan",
            "student_loans",
        },
    }

    for product, terms in product_requirements.items():
        if any(term in q for term in terms):
            if not categories.intersection(
                supported_categories[product]
            ):
                return True

    return False


def resolve_follow_up(question: str, history) -> str:
    """Resolve short follow-up questions using conversation history."""

    standalone = question
    q = question.lower().strip()

    follow_up_terms = [
        "what about",
        "and",
        "there",
        "that",
        "those",
        "it",
        "same",
    ]

    if (
        history
        and len(question.split()) <= 7
        and any(term in q for term in follow_up_terms)
    ):
        previous = history[-1]["question"]
        standalone = (
            f"Follow-up to '{previous}': {question}"
        )

    return standalone


def answer_question(question: str, conversation_id: str, kb):
    history = _HISTORY[conversation_id]

    # Resolve follow-up questions.
    standalone = resolve_follow_up(question, history)

    # Retrieve relevant document chunks.
    hits = kb.search(standalone, TOP_K)

    # Apply the configured distance threshold.
    useful = [
        hit for hit in hits
        if hit["distance"] <= MAX_DISTANCE
    ]

    # Reject unsupported financial product categories.
    if useful and is_product_mismatch(standalone, useful):
        useful = []

    # Generate a grounded answer or abstain.
    if not useful:
        answer = ABSTENTION
        mode = "abstained"
    else:
        answer, mode = generate_answer(standalone, useful)

    # Consider an answer grounded only when generation succeeds.
    grounded = (
        bool(useful)
        and mode != "abstained"
        and answer != ABSTENTION
    )

    # Prepare source citations only for non-abstained answers.
    sources = []
    seen = set()

    if grounded:
        for hit in useful:
            metadata = hit["metadata"]

            key = (
                metadata.get("source"),
                metadata.get("page"),
                metadata.get("section"),
            )

            if key in seen:
                continue

            seen.add(key)

            sources.append({
                "document": metadata.get("source"),
                "page": metadata.get("page"),
                "section": metadata.get("section"),
                "category": metadata.get("category"),
                "relevance": round(
                    hit["relevance"], 4
                ),
            })

    # Store conversation history.
    history.append({
        "question": question,
        "answer": answer,
    })

    return {
        "answer": answer,
        "sources": sources,
        "grounded": grounded,
        "mode": mode,
        "conversation_id": conversation_id,
        "retrieved_count": len(sources),
    }
