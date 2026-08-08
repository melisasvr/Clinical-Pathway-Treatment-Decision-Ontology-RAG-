"""
text_retriever.py
------------------
The "unstructured text" half of hybrid retrieval.

Phase 1 uses TF-IDF (scikit-learn) zero model downloads, works fully offline,
near-instant on small corpora. This is intentional: at MVP scale (a handful of
conditions, a few thousand words), TF-IDF retrieval quality is close enough to
embedding models, and it avoids the ~80MB sentence-transformers download plus
the extra RAM for loading a transformer model.

Swap in `embedding_retriever.py` (Phase 2) if you want semantic matching once
your corpus grows or your questions get more paraphrase-heavy.
"""

import os
import glob
from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    doc_id: str        # filename without extension, e.g. "t2dm"
    text: str


class TextRetriever:
    def __init__(self, chunks_dir: str):
        self.chunks: List[Chunk] = self._load_chunks(chunks_dir)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    @staticmethod
    def _load_chunks(chunks_dir: str) -> List[Chunk]:
        chunks = []
        for path in sorted(glob.glob(os.path.join(chunks_dir, "*.txt"))):
            doc_id = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                text = f.read().strip()
            # Split into paragraphs so retrieval can return a focused chunk
            # rather than the whole document every time.
            for i, para in enumerate(text.split("\n\n")):
                para = para.strip()
                if para:
                    chunks.append(Chunk(doc_id=f"{doc_id}#{i}", text=para))
        return chunks

    def retrieve(self, question: str, top_k: int = 3, min_score: float = 0.05):
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self._matrix).flatten()
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        results = [(c, s) for c, s in ranked[:top_k] if s >= min_score]
        return results


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    retriever = TextRetriever(os.path.join(here, "data", "chunks"))

    test_q = "Is metformin safe for a patient with renal impairment?"
    results = retriever.retrieve(test_q)
    print(f"Question: {test_q}\n")
    for chunk, score in results:
        print(f"[{chunk.doc_id}] score={score:.3f}")
        print(chunk.text[:200] + "...\n")
