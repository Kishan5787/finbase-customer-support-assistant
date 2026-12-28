
"""Persistent Chroma vector store with hybrid semantic and BM25 retrieval."""

from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import re

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import VECTOR_DB_PATH, EMBEDDING_MODEL, COLLECTION_NAME
from app.services.document_pipeline import load_all_documents, chunk_records


class KnowledgeBase:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(VECTOR_DB_PATH)
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def ingest_if_needed(self, data_dir: Path):
        manifest_path = VECTOR_DB_PATH / "index_manifest.json"

        current_hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(data_dir.glob("*.pdf"))
        }

        previous = {}

        if manifest_path.exists():
            try:
                previous = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
            except Exception:
                previous = {}

        if self.collection.count() > 0 and previous == current_hashes:
            return {
                "indexed": False,
                "chunks": self.collection.count(),
                "reason": "existing_index"
            }

        if self.collection.count() > 0:
            self.client.delete_collection(COLLECTION_NAME)

            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )

        records = load_all_documents(data_dir)
        chunks = chunk_records(records)

        if not chunks:
            raise RuntimeError(
                "No readable PDF content found in the data directory."
            )

        batch_size = 64

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]

            embeddings = self.model.encode(
                [x["text"] for x in batch],
                normalize_embeddings=True
            ).tolist()

            self.collection.add(
                ids=[x["id"] for x in batch],
                documents=[x["text"] for x in batch],
                metadatas=[x["metadata"] for x in batch],
                embeddings=embeddings
            )

        manifest_path.write_text(
            json.dumps(current_hashes, indent=2),
            encoding="utf-8"
        )

        return {
            "indexed": True,
            "chunks": len(chunks),
            "pages": len(records)
        }

    @staticmethod
    def _tokenize(text: str):
        """Normalize words and retain financial numbers."""
        return re.findall(
            r"[a-z]+|[0-9]+(?:[.,][0-9]+)*",
            text.lower()
        )

    def _bm25_scores(self, query, documents):
        """Calculate BM25 keyword relevance over retrieved documents."""

        tokenized_docs = [
            self._tokenize(doc or "")
            for doc in documents
        ]

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return [0.0] * len(documents)

        total_docs = len(tokenized_docs)

        if total_docs == 0:
            return []

        doc_lengths = [
            len(tokens) for tokens in tokenized_docs
        ]

        avg_length = sum(doc_lengths) / max(1, total_docs)

        document_frequency = Counter()

        for tokens in tokenized_docs:
            document_frequency.update(set(tokens))

        k1 = 1.5
        b = 0.75

        scores = []

        for tokens, doc_length in zip(
            tokenized_docs, doc_lengths
        ):
            frequencies = Counter(tokens)
            score = 0.0

            for term in query_tokens:
                frequency = frequencies.get(term, 0)

                if frequency == 0:
                    continue

                df = document_frequency.get(term, 0)

                idf = math.log(
                    1 + (
                        total_docs - df + 0.5
                    ) / (df + 0.5)
                )

                denominator = frequency + k1 * (
                    1 - b + b * doc_length / max(avg_length, 1)
                )

                score += idf * (
                    frequency * (k1 + 1)
                ) / denominator

            scores.append(score)

        return scores

    def search(self, query: str, top_k: int = 4):
        """
        Hybrid retrieval:
        1. Semantic similarity through ChromaDB.
        2. BM25 keyword matching.
        3. Reciprocal Rank Fusion.
        """

        total = self.collection.count()

        if total == 0:
            return []

        # Fetch stored indexed chunks.
        stored = self.collection.get(
            include=["documents", "metadatas"]
        )

        documents = stored["documents"] or []
        metadatas = stored["metadatas"] or []
        ids = stored["ids"] or []

        if not documents:
            return []

        # Semantic retrieval.
        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True
        ).tolist()

        semantic_result = self.collection.query(
            query_embeddings=query_vector,
            n_results=min(total, max(20, top_k * 5)),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        semantic_ranks = {}

        if semantic_result["ids"] and semantic_result["ids"][0]:
            for rank, (doc_id, distance) in enumerate(
                zip(
                    semantic_result["ids"][0],
                    semantic_result["distances"][0]
                ),
                start=1
            ):
                semantic_ranks[doc_id] = {
                    "rank": rank,
                    "distance": float(distance)
                }

        # BM25 keyword retrieval.
        bm25_scores = self._bm25_scores(
            query,
            documents
        )

        lexical_order = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )

        lexical_ranks = {
            ids[index]: rank
            for rank, index in enumerate(
                lexical_order,
                start=1
            )
            if bm25_scores[index] > 0
        }

        # Reciprocal Rank Fusion.
        rrf_k = 60
        combined = []

        for index, doc_id in enumerate(ids):
            semantic = semantic_ranks.get(doc_id)
            lexical_rank = lexical_ranks.get(doc_id)

            semantic_rank = (
                semantic["rank"] if semantic else None
            )

            if semantic_rank is None and lexical_rank is None:
                continue

            fusion_score = 0.0

            if semantic_rank is not None:
                fusion_score += 1 / (
                    rrf_k + semantic_rank
                )

            if lexical_rank is not None:
                fusion_score += 1 / (
                    rrf_k + lexical_rank
                )

            original_distance = (
                semantic["distance"]
                if semantic
                else 0.70
            )

            # Preserve compatibility with chat_service.py.
            hybrid_distance = min(
                original_distance,
                1.0 - min(fusion_score * 30, 0.99)
            )

            combined.append({
                "id": doc_id,
                "text": documents[index],
                "metadata": metadatas[index],
                "distance": float(hybrid_distance),
                "relevance": max(
                    0.0,
                    min(1.0, 1.0 - hybrid_distance)
                ),
                "semantic_rank": semantic_rank,
                "keyword_rank": lexical_rank,
                "hybrid_score": fusion_score
            })

        # Intent-aware reranking for comparison questions.
        query_lower = query.lower()

        if "minimum" in query_lower and any(
            word in query_lower for word in ["deposit", "amount"]
        ):
            for item in combined:
                text = item["text"].lower()

                if "minimum deposit" in text:
                    item["hybrid_score"] += 0.05

                if "maximum deposit" in text:
                    item["hybrid_score"] -= 0.05

        elif "maximum" in query_lower and any(
            word in query_lower for word in ["deposit", "amount"]
        ):
            for item in combined:
                text = item["text"].lower()

                if "maximum deposit" in text:
                    item["hybrid_score"] += 0.05

                if "minimum deposit" in text:
                    item["hybrid_score"] -= 0.05

        combined.sort(
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        return combined[:top_k]
