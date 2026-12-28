"""PDF extraction, conservative cleaning, section-aware chunking and metadata."""
import re
import hashlib
from pathlib import Path
import fitz

CATEGORY_BY_FILE = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}

def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\ufeff", "")
    # Preserve line boundaries first; normalize whitespace within each line.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    # Remove only isolated page-number lines; preserve all financial values and headings.
    lines = [line for line in lines if not re.fullmatch(r"(?:Page\s+)?\d{1,3}", line, re.I)]
    return "\n".join(lines).strip()

def extract_pdf(path: Path) -> list[dict]:
    records = []
    with fitz.open(path) as pdf:
        for page_idx, page in enumerate(pdf):
            raw = page.get_text("text", sort=True)
            # PyMuPDF table extraction is best-effort; serialize rows so values retain column context.
            table_blocks = []
            if hasattr(page, "find_tables"):
                try:
                    for table_index, table in enumerate(page.find_tables().tables, start=1):
                        rows = table.extract() or []
                        rendered = []
                        for row in rows:
                            cells = [str(cell).strip() for cell in row if cell is not None and str(cell).strip()]
                            if cells:
                                rendered.append(" | ".join(cells))
                        if rendered:
                            table_blocks.append(f"TABLE {table_index}:\n" + "\n".join(rendered))
                except Exception:
                    # Text extraction remains available if table detection fails on a page.
                    pass
            if table_blocks:
                raw += "\n\n" + "\n\n".join(table_blocks)
            cleaned = clean_text(raw)
            if not cleaned:
                continue
            doc_code_match = re.search(r"Document Code:\s*([^\n]+)", cleaned, re.I)
            records.append({
                "text": cleaned,
                "metadata": {
                    "source": path.name,
                    "page": page_idx + 1,
                    "category": CATEGORY_BY_FILE.get(path.name, "general"),
                    "document_code": doc_code_match.group(1).strip() if doc_code_match else "",
                }
            })
    return records

def _section_for(text: str, current: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 140 and (
            re.match(r"^(section|chapter)\s+[\w.-]+", line, re.I)
            or re.match(r"^\d+(?:\.\d+){0,3}\s+[A-Z]", line)
            or line.isupper() and 4 <= len(line.split()) <= 12
        ):
            return line[:180]
    return current or "General"

def chunk_records(records: list[dict], chunk_size: int = 900, overlap: int = 140) -> list[dict]:
    """Split page records while keeping headings, overlap and traceable page metadata."""
    chunks = []
    for record in records:
        text = record["text"]
        meta = record["metadata"]
        section = "General"
        current = ""
        paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
        for para in paragraphs:
            detected = _section_for(para, section)
            if detected != section and current:
                chunks.append(_make_chunk(current, meta, section))
                current = current[-overlap:] if overlap else ""
            section = detected
            if len(para) > chunk_size:
                if current.strip():
                    chunks.append(_make_chunk(current, meta, section))
                    current = ""
                start = 0
                while start < len(para):
                    piece = para[start:start + chunk_size]
                    chunks.append(_make_chunk(piece, meta, section))
                    if start + chunk_size >= len(para):
                        break
                    start += chunk_size - overlap
                continue
            candidate = f"{current}\n{para}".strip() if current else para
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(_make_chunk(current, meta, section))
                tail = current[-overlap:] if overlap and current else ""
                current = f"{tail}\\n{para}".strip() if tail else para
        if current.strip():
            chunks.append(_make_chunk(current, meta, section))
    return chunks

def _make_chunk(text: str, meta: dict, section: str) -> dict:
    payload = f'{meta["source"]}|{meta["page"]}|{section}|{text}'
    chunk_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {
        "id": chunk_id,
        "text": text,
        "metadata": {**meta, "section": section, "chunk_id": chunk_id},
    }

def load_all_documents(data_dir: Path) -> list[dict]:
    records = []
    for path in sorted(data_dir.glob("*.pdf")):
        records.extend(extract_pdf(path))
    return records
