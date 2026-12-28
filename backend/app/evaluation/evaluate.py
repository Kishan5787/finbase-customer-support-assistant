
"""Evaluate retrieval quality and prepare manual answer review."""

import csv
import json
from pathlib import Path

from app.services.vector_store import KnowledgeBase


def run():
    kb = KnowledgeBase()

    folder = Path(__file__).parent
    cases = json.loads(
        (folder / "test_questions.json").read_text(encoding="utf-8")
    )

    rows = []
    precision_sum = 0.0
    hit_sum = 0.0
    rr_sum = 0.0
    answerable_count = 0

    review_rows = []

    for case in cases:
        question = case["question"]
        expected = case["expected_source"]

        hits = kb.search(question, 4)

        retrieved = [
            h["metadata"].get("source", "")
            for h in hits
        ]

        relevant = sum(
            1 for source in retrieved if source == expected
        ) if expected != "unanswerable" else 0

        precision = relevant / 4 if expected != "unanswerable" else 0.0
        hit = 1.0 if relevant else 0.0

        reciprocal_rank = next(
            (
                1 / (index + 1)
                for index, source in enumerate(retrieved)
                if source == expected
            ),
            0.0
        ) if expected != "unanswerable" else 0.0

        if expected != "unanswerable":
            answerable_count += 1
            precision_sum += precision
            hit_sum += hit
            rr_sum += reciprocal_rank

        rows.append({
            "question": question,
            "expected": expected,
            "retrieved": retrieved,
            "precision_at_4": round(precision, 3),
            "hit_at_4": round(hit, 3),
            "reciprocal_rank": round(reciprocal_rank, 3),
            "relevance_scores": [
                round(h["relevance"], 4) for h in hits
            ]
        })

        review_rows.append({
            "question": question,
            "expected_source": expected,
            "type": case.get("type", ""),
            "answer_correctness_0_1": "",
            "groundedness_0_1": "",
            "citation_accuracy_0_1": "",
            "completeness_0_1": "",
            "hallucination_yes_no": "",
            "review_notes": ""
        })

    n = max(1, answerable_count)

    report = {
        "evaluated_answerable_questions": answerable_count,
        "precision_at_4": round(precision_sum / n, 4),
        "hit_rate_at_4": round(hit_sum / n, 4),
        "mrr": round(rr_sum / n, 4),
        "cases": rows,
        "note": (
            "Retrieval metrics only. Answer correctness, groundedness, "
            "citation accuracy and hallucination require manual review."
        )
    }

    (folder / "evaluation_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    csv_path = folder / "manual_answer_review.csv"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=review_rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(review_rows)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nManual review CSV updated: {csv_path}")


if __name__ == "__main__":
    run()
