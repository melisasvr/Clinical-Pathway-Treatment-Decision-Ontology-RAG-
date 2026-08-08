"""
embedding_retriever.py  (Phase 2 — optional upgrade)
------------------------------------------------------
Drop-in replacement for TextRetriever (text_retriever.py) that uses
sentence-transformers' all-MiniLM-L6-v2 model (~80MB, CPU-friendly) instead
of TF-IDF. Better at matching paraphrased/semantically-similar questions
that don't share exact keywords with the source text.

Only switch to this once TF-IDF retrieval quality feels limiting it adds
a one-time model download and slightly higher RAM/startup cost.

Usage: identical interface to TextRetriever, so you can swap it into rag.py
by changing one import line:
    from embedding_retriever import EmbeddingRetriever as TextRetriever
"""

import os
import glob
import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    doc_id: str
    text: str


class EmbeddingRetriever:
    def __init__(self, chunks_dir: str, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "EmbeddingRetriever requires sentence-transformers. "
                "Install with: pip install sentence-transformers --break-system-packages"
            ) from e

        self.model = SentenceTransformer(model_name)
        self.chunks: List[Chunk] = self._load_chunks(chunks_dir)
        self._embeddings = self.model.encode(
            [c.text for c in self.chunks], normalize_embeddings=True
        )

    @staticmethod
    def _load_chunks(chunks_dir: str) -> List[Chunk]:
        chunks = []
        for path in sorted(glob.glob(os.path.join(chunks_dir, "*.txt"))):
            doc_id = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                text = f.read().strip()
            for i, para in enumerate(text.split("\n\n")):
                para = para.strip()
                if para:
                    chunks.append(Chunk(doc_id=f"{doc_id}#{i}", text=para))
        return chunks

    def retrieve(self, question: str, top_k: int = 3, min_score: float = 0.25):
        q_emb = self.model.encode([question], normalize_embeddings=True)[0]
        scores = self._embeddings @ q_emb  # cosine similarity (vectors are normalized)
        ranked_idx = np.argsort(-scores)[:top_k]
        results = [(self.chunks[i], float(scores[i])) for i in ranked_idx
                   if scores[i] >= min_score]
        return results


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    retriever = EmbeddingRetriever(os.path.join(here, "data", "chunks"))

    test_q = "Which drug should be avoided in kidney problems for diabetics?"
    results = retriever.retrieve(test_q)
    print(f"Question: {test_q}\n")
    for chunk, score in results:
        print(f"[{chunk.doc_id}] score={score:.3f}")
        print(chunk.text[:200] + "...\n")
