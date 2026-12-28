from app.services.document_pipeline import clean_text, chunk_records

def test_clean_text_preserves_financial_values():
    text = "Section 4: Fees\n\n₹1,00,000   3.49% per month\nPage 2"
    cleaned = clean_text(text)
    assert "₹1,00,000" in cleaned
    assert "3.49% per month" in cleaned
    assert "Section 4: Fees" in cleaned

def test_chunk_metadata_is_preserved():
    records = [{"text":"Section 2: Policy\n" + ("financial policy text " * 100),
                "metadata":{"source":"sample_5.pdf","page":4,"category":"personal_loans"}}]
    chunks = chunk_records(records, chunk_size=180, overlap=30)
    assert chunks
    assert all(c["metadata"]["source"] == "sample_5.pdf" for c in chunks)
    assert all(c["metadata"]["page"] == 4 for c in chunks)
