"""
Task 4 — Chunking & Indexing vào Vector Store.

Hướng dẫn:
    1. Đọc toàn bộ markdown files từ data/standardized/
    2. Chọn 1 chunking strategy (giải thích lý do)
    3. Chọn 1 embedding model (giải thích lý do)
    4. Index vào vector store (Weaviate khuyến cáo)

Chunking options (langchain-text-splitters):
    - RecursiveCharacterTextSplitter: an toàn, phổ biến
    - MarkdownHeaderTextSplitter: tốt cho file có heading
    - SemanticChunker: dùng embedding để tách (nâng cao)

Embedding model options:
    - sentence-transformers/all-MiniLM-L6-v2 (384 dim, nhẹ)
    - BAAI/bge-m3 (1024 dim, multilingual, tốt cho tiếng Việt)
    - OpenAI text-embedding-3-small (1536 dim, API)

Vector store options:
    - Weaviate (khuyến cáo: hỗ trợ hybrid search built-in)
    - ChromaDB (đơn giản, local)
    - FAISS (chỉ dense search)

Cài đặt:
    pip install langchain-text-splitters sentence-transformers weaviate-client
"""

from pathlib import Path

STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn của bạn trong comment
# =============================================================================

# --- Chunking ---
# Chọn RecursiveCharacterTextSplitter: an toàn, không phụ thuộc cấu trúc heading,
# hoạt động tốt cho cả văn bản luật (đoạn dài) lẫn bài báo.
CHUNK_SIZE = 500        # 500 ký tự ~ đủ 1 ý trọn vẹn, không quá to để embedding bị loãng nghĩa
CHUNK_OVERLAP = 50      # overlap 10% để câu bị cắt giữa chừng vẫn còn ngữ cảnh ở chunk kế
CHUNKING_METHOD = "recursive"  # "recursive" | "markdown_header" | "semantic"

# --- Embedding ---
# Dùng Gemini API (gemini-embedding-001) thay vì tải model local ~2GB.
# Multilingual, tốt cho tiếng Việt, không cần GPU. Key đọc từ .env (GEMINI_API_KEY).
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 3072
EMBED_BATCH_SIZE = 16   # free tier giới hạn rate → embed theo lô nhỏ, nghỉ giữa các lô

# --- Vector store: ChromaDB (local, persistent, không cần Docker) ---
VECTOR_STORE = "chromadb"  # "weaviate" | "chromadb" | "faiss"
CHROMA_DIR = str(Path(__file__).parent.parent / "data" / "chroma_db")
COLLECTION_NAME = "drug_law_docs"


# =============================================================================
# IMPLEMENTATION
# =============================================================================

def load_documents() -> list[dict]:
    """
    Đọc toàn bộ markdown files từ data/standardized/.

    Returns:
        List of {'content': str, 'metadata': {'source': str, 'type': str}}
    """
    documents = []
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        doc_type = "legal" if "legal" in str(md_file) else "news"
        documents.append({
            "content": content,
            "metadata": {"source": md_file.name, "type": doc_type}
        })
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk documents theo strategy đã chọn.

    Returns:
        List of {'content': str, 'metadata': dict} — mỗi item là 1 chunk
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["content"])
        for i, chunk_text in enumerate(splits):
            chunks.append({
                "content": chunk_text,
                "metadata": {**doc["metadata"], "chunk_index": i}
            })
    return chunks


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embed toàn bộ chunks bằng model đã chọn.

    Returns:
        Mỗi chunk dict được thêm key 'embedding': list[float]
    """
    import os
    import time
    from google import genai
    from dotenv import load_dotenv

    load_dotenv()
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    texts = [c["content"] for c in chunks]
    embeddings: list = []
    total = len(texts)
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        # Retry với backoff nếu dính rate-limit (429)
        for attempt in range(5):
            try:
                resp = client.models.embed_content(
                    model=EMBEDDING_MODEL, contents=batch
                )
                embeddings.extend(e.values for e in resp.embeddings)
                break
            except Exception as exc:
                if "429" in str(exc) and attempt < 4:
                    wait = 10 * (attempt + 1)
                    print(f"  ⏳ Rate-limit, chờ {wait}s rồi thử lại...")
                    time.sleep(wait)
                else:
                    raise
        print(f"  Embedded {min(start + EMBED_BATCH_SIZE, total)}/{total}")
        time.sleep(1)  # nghỉ giữa các lô để tránh rate-limit

    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb
    return chunks


def index_to_vectorstore(chunks: list[dict]):
    """
    Lưu chunks vào vector store đã chọn.
    """
    import chromadb

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Xoá collection cũ nếu chạy lại để tránh trùng lặp
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=[c["content"] for c in chunks],
        embeddings=[c["embedding"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"  ✓ Indexed {len(chunks)} chunks vào ChromaDB tại {CHROMA_DIR}")


def run_pipeline():
    """Chạy toàn bộ pipeline: load → chunk → embed → index."""
    print("=" * 50)
    print("Task 4: Chunking & Indexing")
    print(f"  Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"  Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    print(f"  Vector Store: {VECTOR_STORE}")
    print("=" * 50)

    docs = load_documents()
    print(f"\n✓ Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"✓ Created {len(chunks)} chunks")

    chunks = embed_chunks(chunks)
    print(f"✓ Embedded {len(chunks)} chunks")

    index_to_vectorstore(chunks)
    print("✓ Indexed to vector store")


if __name__ == "__main__":
    run_pipeline()
