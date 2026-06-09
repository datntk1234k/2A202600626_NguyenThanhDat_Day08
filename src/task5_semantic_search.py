"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Phải dùng ĐÚNG vector store + embedding model như Task 4
CHROMA_DIR = str(Path(__file__).parent.parent / "data" / "chroma_db")
COLLECTION_NAME = "drug_law_docs"
EMBEDDING_MODEL = "gemini-embedding-001"

load_dotenv()

# Cache client/collection để không phải mở lại ChromaDB mỗi lần gọi
_collection = None
_genai_client = None


def _get_collection():
    global _collection
    if _collection is None:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def _embed_query(text: str) -> list[float]:
    """Embed query bằng cùng Gemini model đã dùng để index ở Task 4."""
    global _genai_client
    if _genai_client is None:
        from google import genai
        _genai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = _genai_client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
    return resp.embeddings[0].values


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score
            'metadata': dict     # source, doc_type, chunk_index
        }
        Sorted by score descending.
    """
    # Bước 1: Embed query bằng cùng model ở Task 4
    query_embedding = _embed_query(query)

    # Bước 2: Query ChromaDB (trả về theo khoảng cách tăng dần = gần nhất trước)
    collection = _get_collection()
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # Bước 3: Đổi distance → score (nhỏ hơn = gần hơn = score cao hơn) và trả về
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    results = [
        {
            "content": doc,
            "score": 1.0 / (1.0 + dist),  # monotonic giảm theo distance → score giảm dần
            "metadata": meta or {},
        }
        for doc, meta, dist in zip(docs, metas, dists)
    ]
    # ChromaDB đã sort theo distance tăng dần nên score đã giảm dần, sort lại cho chắc
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


if __name__ == "__main__":
    # Test
    results = semantic_search("hình phạt cho tội tàng trữ ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
