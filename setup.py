import pandas as pd
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm
# === 1. Đọc dữ liệu và gom nhóm câu hỏi-câu trả lời
raw_df = pd.read_csv("faq_tv_ts_final_2024_2025.csv")
raw_df = raw_df[raw_df["information"].notna()].reset_index(drop=True)

# Group questions with their answers
qa_pairs = []
current_question = None
current_answers = []

for text in raw_df["information"]:
    text = str(text).strip()
    if text.startswith("---Hỏi:") and text.endswith("---"):
        # Save previous QA pair if exists
        if current_question and current_answers:
            full_answer = "\n".join(current_answers)
            qa_pairs.append({
                "question": current_question,
                "answer": full_answer,
                "information": full_answer  # Only store answer for embedding
            })
        # Start new question
        current_question = text.replace("---Hỏi:", "").replace("---", "").strip()
        current_answers = []
    else:
        # This is an answer line
        if current_question:
            # Remove surrounding quotes if present
            text = text.strip('"').strip()
            if text:  # Skip empty lines
                current_answers.append(text)

# Don't forget the last QA pair
if current_question and current_answers:
    full_answer = "\n".join(current_answers)
    qa_pairs.append({
        "question": current_question,
        "answer": full_answer,
        "information": full_answer
    })

df = pd.DataFrame(qa_pairs)
print(f"✅ Grouped {len(df)} Q&A pairs from {len(raw_df)} raw lines")
print(f"Sample entry:\n  Question: {df.iloc[0]['question'][:80]}...\n  Answer: {df.iloc[0]['answer'][:80]}...")

# === 2. Khởi tạo model embedding 384 chiều
model = SentenceTransformer("all-MiniLM-L6-v2")
DIM = 384

# === 3. Tạo embedding cho toàn bộ dữ liệu
df["embedding"] = df["information"].apply(lambda x: model.encode(x).tolist())

# === 4. Build FAISS index
embedding_array = np.array(df["embedding"].tolist()).astype("float32")
faiss.normalize_L2(embedding_array)
index = faiss.IndexFlatIP(DIM)
index.add(embedding_array)

# === 5. Lưu lại FAISS index và metadata
faiss.write_index(index, "faiss_faq_tv_ts.index")
with open("faiss_faq_tv_ts_metadata.pkl", "wb") as f:
    pickle.dump(df["information"].tolist(), f)

# === 6. Khởi tạo ChromaDB client
client = chromadb.PersistentClient(path="chroma_faq_store")  # thư mục lưu dữ liệu
collection = client.get_or_create_collection("faq_tv_ts")

# === 7. Đưa dữ liệu vào ChromaDB
try:
    collection.add(
        documents=df["information"].tolist(),
        embeddings=df["embedding"].tolist(),
        ids=[f"faq_{i}" for i in range(len(df))],
        metadatas=[{"index": i} for i in range(len(df))]
    )
    print("✅ Đã thêm vào ChromaDB.")
except Exception as e:
    print("❌ Lỗi khi thêm vào ChromaDB:", e)
results = collection.peek()
print(f"Có {len(results['documents'])} tài liệu đầu tiên trong collection.")
print(f" Đã lưu FAISS và ChromaDB cho {len(df)} dòng với embedding {DIM} chiều.")
