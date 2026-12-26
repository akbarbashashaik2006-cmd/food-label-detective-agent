"""
RAG Vector Store for Food Safety & Nutrition Guidelines (FSSAI, WHO, ICMR-NIN).

Grounds the LLM reasoner in official regulatory thresholds for sugar,
salt, saturated fat, additives, and NOVA classification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


# Embedded statutory nutrition guidance snippets
_DEFAULT_GUIDANCE = [
    {
        "id": "fssai_sugar_2024",
        "title": "FSSAI Sugar Thresholds",
        "content": (
            "FSSAI guidelines mandate bold labeling for foods containing "
            "added sugar exceeding 10g per 100g. Products with >12.5g sugar "
            "per 100g are classified as high sugar foods requiring warning labels."
        ),
    },
    {
        "id": "fssai_salt_2024",
        "title": "FSSAI Sodium/Salt Thresholds",
        "content": (
            "FSSAI recommends limiting daily sodium intake to 2000mg (5g salt). "
            "Packaged foods with >1.5g salt per 100g are high sodium items."
        ),
    },
    {
        "id": "who_nova_classification",
        "title": "WHO & NOVA Food Processing Classification",
        "content": (
            "NOVA Group 4 includes ultra-processed food and drink products "
            "formulated with industrial additives (emulsifiers, flavor enhancers, "
            "artificial colors) and hydrogenated oils. Ultra-processed foods are "
            "linked to higher non-communicable disease risks."
        ),
    },
    {
        "id": "icmr_nin_dietary_guidelines_2024",
        "title": "ICMR-NIN Dietary Guidelines India",
        "content": (
            "ICMR-NIN 2024 guidelines emphasize avoiding hidden sugars in fruit juices "
            "and health drinks. Saturated fat should account for under 7% of daily calories."
        ),
    },
]


class NutritionRAGStore:
    """
    ChromaDB-backed vector store for regulatory food guidance retrieval.
    """

    def __init__(self, persist_dir: str | Path | None = None) -> None:
        self.client = None
        self.collection = None

        if CHROMADB_AVAILABLE:
            try:
                if persist_dir:
                    self.client = chromadb.PersistentClient(path=str(persist_dir))
                else:
                    self.client = chromadb.Client()

                self.collection = self.client.get_or_create_collection(
                    name="nutrition_guidelines"
                )
                self._seed_data()
            except Exception:
                self.client = None
                self.collection = None

    def _seed_data(self) -> None:
        if not self.collection:
            return

        if self.collection.count() == 0:
            ids = [g["id"] for g in _DEFAULT_GUIDANCE]
            documents = [g["content"] for g in _DEFAULT_GUIDANCE]
            metadatas = [{"title": g["title"]} for g in _DEFAULT_GUIDANCE]

            self.collection.add(
                ids=ids, documents=documents, metadatas=metadatas
            )

    def retrieve_guidance(self, query: str, n_results: int = 2) -> list[str]:
        """
        Retrieve relevant regulatory passages for a query.
        """
        if not self.collection:
            # Fallback to keyword matching
            query_lower = query.lower()
            matches = []
            for g in _DEFAULT_GUIDANCE:
                if any(
                    word in g["content"].lower()
                    for word in query_lower.split()
                ):
                    matches.append(f"[{g['title']}] {g['content']}")
            return matches[:n_results]

        try:
            results = self.collection.query(
                query_texts=[query], n_results=n_results
            )
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            retrieved = []
            for doc, meta in zip(docs, metas):
                title = meta.get("title", "Guideline") if meta else "Guideline"
                retrieved.append(f"[{title}] {doc}")
            return retrieved
        except Exception:
            return []
