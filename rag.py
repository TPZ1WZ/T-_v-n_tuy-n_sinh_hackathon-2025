import os
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from agents import function_tool

# === Load FAISS và metadata
INDEX_PATH = "faiss_faq_tv_ts.index"
META_PATH = "faiss_faq_tv_ts_metadata.pkl"

if os.path.exists(INDEX_PATH):
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadatas = pickle.load(f)
else:
    raise RuntimeError("❌ FAISS index not found, hãy build index trước!")

# === Khởi tạo mô hình embedding
model = SentenceTransformer("all-MiniLM-L6-v2")
DIM = 384

# === Hàm tạo embedding
def get_embedding(text: str) -> np.ndarray:
    embedding = model.encode(text).astype("float32")
    faiss.normalize_L2(embedding.reshape(1, -1))
    return embedding.reshape(1, -1)

# === Hàm tìm kiếm trong FAISS
def search_faiss(query: str, top_k: int = 10, similarity_threshold: float = 0.25) -> str:
    """
    Search FAISS index and return relevant answers with similarity filtering.
    
    Args:
        query: User query
        top_k: Number of candidates to retrieve (default 10)
        similarity_threshold: Minimum cosine similarity (0-1, default 0.25)
    
    Returns:
        Formatted string with top relevant answers, or error message if none found
    """
    query_embedding = get_embedding(query)
    D, I = index.search(query_embedding, top_k)
    
    # D contains cosine similarity scores for IndexFlatIP (higher = more similar)
    # Filter by threshold and collect results
    results = []
    for distance, idx in zip(D[0], I[0]):
        if distance < similarity_threshold:
            continue  # Skip low-similarity results
            
        if 0 <= idx < len(metadatas):
            meta = metadatas[idx]
            # Skip dict entries (conversation history - shouldn't exist after rebuild)
            if isinstance(meta, dict):
                continue
            
            answer_text = str(meta).strip()
            results.append(f"- {answer_text}")
            
        # Limit to top 5 results to give Gemini more context
        if len(results) >= 5:
            break
    
    if not results:
        return "Không tìm thấy thông tin phù hợp."
    
    return "\n\n".join(results)

# === Tool dùng chung
@function_tool
def admission_policy_rag(query: str) -> str:
    return search_faiss(query)

@function_tool
def training_program_rag(query: str) -> str:
    return search_faiss(query)