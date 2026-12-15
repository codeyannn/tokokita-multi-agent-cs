"""Policy Agent (RAG): chunks SOP markdown files by clause and retrieves top-k via cosine similarity."""

import hashlib
import json
import re
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SOP_DIR = BASE_DIR / "data" / "sop"
CACHE_DIR = BASE_DIR / "cache"

INTENT_TO_SOP = {
    "cancel_order": "pesanan.md",
    "track_order": "pengiriman.md",
    "delivery_period": "pengiriman.md",
    "delivery_options": "pengiriman.md",
    "change_shipping_address": "alamat.md",
    "get_refund": "refund.md",
    "track_refund": "refund.md",
    "check_refund_policy": "refund.md",
    "payment_issue": "pembayaran.md",
    "complaint": "komplain.md",
}


def load_sop_chunks(sop_dir: Path = SOP_DIR) -> list[dict]:
    """Split each SOP markdown file into clause-level chunks (## Poin ...)."""
    chunks = []
    for md_path in sorted(sop_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8").strip()
        parts = re.split(r"(?=^## )", raw, flags=re.MULTILINE)
        doc_title = parts[0].strip().lstrip("#").strip() if parts else md_path.stem
        for part in parts[1:]:
            text = part.strip()
            if not text:
                continue
            header = text.splitlines()[0].lstrip("#").strip()
            chunks.append(
                {
                    "source": md_path.name,
                    "doc_title": doc_title,
                    "header": header,
                    "text": f"[{md_path.name} - {doc_title}]\n{text}",
                }
            )
    return chunks


def _chunks_hash(chunks: list[dict]) -> str:
    payload = json.dumps([c["text"] for c in chunks], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _cosine_sim(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    # shortcut: brute-force cosine over ~20 chunks, upgrade to FAISS/Chroma if >1000 chunks
    q_norm = np.linalg.norm(query_vec) + 1e-10
    m_norms = np.linalg.norm(matrix, axis=1) + 1e-10
    return (matrix @ query_vec) / (m_norms * q_norm)


class PolicyRAG:
    """Retrieves relevant SOP clauses using cached Gemini embeddings (with local TF-IDF fallback)."""

    def __init__(self, sop_dir: Path = SOP_DIR, use_embeddings: bool = True):
        self.chunks = load_sop_chunks(sop_dir)
        self.use_embeddings = use_embeddings
        self.mode = "uninitialized"
        self._emb_matrix: np.ndarray | None = None
        self._tfidf_vec = None
        self._tfidf_mat = None

    def _ensure_index(self):
        if self.mode != "uninitialized":
            return
        if self.use_embeddings:
            try:
                self._emb_matrix = self._load_or_build_embeddings()
                self.mode = "gemini_embedding"
                return
            except Exception:
                # Fall back to local TF-IDF if API key is missing or offline
                pass
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tfidf_vec = TfidfVectorizer(ngram_range=(1, 2))
        self._tfidf_mat = self._tfidf_vec.fit_transform([c["text"] for c in self.chunks]).toarray()
        self.mode = "tfidf_fallback"

    def _load_or_build_embeddings(self) -> np.ndarray:
        from src.llm import embed_texts

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = CACHE_DIR / f"sop_emb_{_chunks_hash(self.chunks)}.npz"
        if cache_path.exists():
            return np.load(cache_path)["embeddings"]
        vecs = np.asarray(embed_texts([c["text"] for c in self.chunks]), dtype=np.float32)
        np.savez_compressed(cache_path, embeddings=vecs)
        return vecs

    def search(self, query: str, intent: str | None = None, k: int = 3) -> list[dict]:
        """Search all SOP clauses; intent gives a soft +0.10 boost rather than hard filtering."""
        self._ensure_index()
        if self.mode == "gemini_embedding":
            from src.llm import embed_texts

            q_vec = np.asarray(embed_texts([query])[0], dtype=np.float32)
            scores = _cosine_sim(q_vec, self._emb_matrix)
        else:
            q_vec = self._tfidf_vec.transform([query]).toarray()[0]
            scores = _cosine_sim(q_vec, self._tfidf_mat)

        preferred_file = INTENT_TO_SOP.get(intent or "")
        ranked = []
        for idx, chunk in enumerate(self.chunks):
            score = float(scores[idx])
            boosted = score + (0.10 if preferred_file and chunk["source"] == preferred_file else 0.0)
            ranked.append({**chunk, "score": round(boosted, 4), "raw_score": round(score, 4), "rag_mode": self.mode})
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:k]


def load_all_sop_text(sop_dir: Path = SOP_DIR) -> str:
    """Concatenate all SOP files (used by fair single-prompt baseline in evaluation)."""
    return "\n\n---\n\n".join(p.read_text(encoding="utf-8").strip() for p in sorted(sop_dir.glob("*.md")))


def _self_check():
    rag = PolicyRAG(use_embeddings=False)
    assert len(rag.chunks) >= 15, f"Expected >=15 SOP clauses, got {len(rag.chunks)}"
    top_refund = rag.search("batas waktu pengajuan refund barang sudah diterima", intent="check_refund_policy", k=3)
    assert top_refund[0]["source"] == "refund.md", f"Expected refund.md on top, got {top_refund[0]['source']}"
    top_addr = rag.search("ubah alamat pengiriman paket sudah shipped", intent="change_shipping_address", k=3)
    assert top_addr[0]["source"] == "alamat.md", f"Expected alamat.md on top, got {top_addr[0]['source']}"
    # Even with wrong intent, cosine search across all SOPs should still find refund clause
    cross = rag.search("berapa lama pencairan dana refund kartu kredit", intent="payment_issue", k=3)
    assert any(c["source"] == "refund.md" for c in cross), "Soft boost failed to keep refund.md reachable"
    print(f"src.policy_rag self-check PASSED ({len(rag.chunks)} clauses indexed, mode={rag.mode}).")


if __name__ == "__main__":
    _self_check()
