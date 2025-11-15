# 🎓 Hệ thống Tư vấn Tuyển sinh Thông minh

> **Powered by AI** | RAG System | ML Prediction | OCR Analysis

Hệ thống tư vấn tuyển sinh đại học thông minh sử dụng AI, Machine Learning và OCR để hỗ trợ học sinh trong quá trình chọn ngành và dự đoán điểm chuẩn.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red.svg)](https://streamlit.io/)
[![Flask](https://img.shields.io/badge/Flask-3.x-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Mục lục

- [✨ Tính năng chính](#-tính-năng-chính)
- [🏗️ Kiến trúc hệ thống](#️-kiến-trúc-hệ-thống)
- [🚀 Cài đặt](#-cài-đặt)
- [💻 Sử dụng](#-sử-dụng)
- [📊 Dữ liệu](#-dữ-liệu)
- [🛠️ Công nghệ](#️-công-nghệ)
- [🤝 Đóng góp](#-đóng-góp)

---

## ✨ Tính năng chính

### 1. 💭 **Chat Tư vấn AI (RAG)**
- Chatbot thông minh với RAG (Retrieval-Augmented Generation)
- Trả lời câu hỏi về tuyển sinh, ngành học, điểm chuẩn
- Phân loại câu hỏi tự động (5 categories)
- Vector search với FAISS và ChromaDB
- Ghi âm giọng nói (Web Speech API)
- Lịch sử chat và export

### 2. 📈 **Dự đoán Điểm chuẩn 2026**
- Machine Learning prediction (Linear Regression, R² > 97%)
- Dữ liệu thực từ Bộ GD&ĐT (2020-2025)
- Dự đoán cho 87 ngành tại 4 trường
- Visualization với Plotly
- Tính điểm xét tuyển (khu vực + ưu tiên, max 30 điểm)
- Phân tích xác suất trúng tuyển (5 levels)

### 3. ⚖️ **So sánh Trường**
- So sánh điểm chuẩn giữa các trường
- Biểu đồ bar chart tương tác
- Phân tích xu hướng qua các năm

### 4. 🎯 **AI Đọc Học bạ & Tư vấn (OCR)**
- OCR tự động đọc ảnh học bạ (Gemini Vision AI)
- Trích xuất điểm số 9 môn học
- Tính top 5 tổ hợp môn phù hợp (A00, A01, B00, C00, D01...)
- AI phân tích và tư vấn ngành học
- So sánh với điểm chuẩn dự đoán
- Hỗ trợ JPG, PNG, JPEG

---

## 🏗️ Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────┐
│              STREAMLIT FRONTEND (client.py)             │
│  4 Tabs: 💭 Chat | 📈 Predict | ⚖️ Compare | 🎯 OCR   │
└────────────────┬────────────────────────────────────────┘
                 │ HTTP/REST API
┌────────────────▼────────────────────────────────────────┐
│           FLASK BACKEND (serve.py - Port 5000)          │
└─┬──────────┬──────────┬──────────┬──────────┬──────────┘
  │          │          │          │          │
┌─▼──────┐ ┌▼────────┐ ┌▼───────┐ ┌▼───────┐ ┌▼──────────┐
│ RAG    │ │   ML    │ │  OCR   │ │ Data   │ │  Vector  │
│ System │ │ Predict │ │Analyzer│ │Loader  │ │  Store   │
└────────┘ └─────────┘ └────────┘ └────────┘ └───────────┘

AI/ML Engines: Gemini 2.5 Flash | Sentence Transformers | scikit-learn
```

---

## 🚀 Cài đặt

### Yêu cầu
- Python 3.9+
- RAM: 4GB+ (khuyến nghị 8GB)
- Disk: 1GB free space

### Bước 1: Clone & Setup

```bash
git clone https://github.com/TranNhatPhi/AI_chatbot_rag_v2.git
cd AI_chatbot_rag_v2

# Tạo virtual environment
python -m venv .venv
.\.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Cài đặt dependencies
pip install -r requirements.txt
```

### Bước 2: Cấu hình API Keys

Tạo file `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
FLASK_PORT=5000
STREAMLIT_PORT=8501
```

**Lấy Gemini API Key:** https://makersuite.google.com/app/apikey

### Bước 3: Chạy ứng dụng

**Terminal 1 - Backend:**
```bash
python serve.py
```

**Terminal 2 - Frontend:**
```bash
streamlit run client.py
```

**Truy cập:** http://localhost:8501

### Docker (Optional)

```bash
docker-compose up -d
```

---

## 💻 Sử dụng

### Chat Tư vấn
1. Mở tab "💭 Chat Tư vấn"
2. Nhập câu hỏi hoặc dùng nút mic 🎤
3. Nhấn "Gửi ✨"

**Ví dụ:** "Điểm chuẩn ngành CNTT năm ngoái?"

### Dự đoán Điểm chuẩn
1. Nhập thông tin (họ tên, điểm, khu vực, ưu tiên)
2. Chọn trường
3. Nhấn "🔮 Dự đoán" hoặc "✨ Gợi ý tất cả trường"

### AI Đọc Học bạ
1. Upload ảnh học bạ
2. Nhấn "🚀 Phân tích"
3. Xem kết quả OCR + tư vấn AI

---

## 📊 Dữ liệu

### Điểm chuẩn (`data_diem_chuan.csv`)
- **4 trường:** HUFLIT, UEH, HCMUTE, HUTECH
- **87 ngành** đa dạng
- **6 năm:** 2020-2025
- **Nguồn:** Bộ GD&ĐT

### FAQ (`faq_tv_ts_final_2024_2025.csv`)
- Câu hỏi thường gặp về tuyển sinh
- Thông tin ngành học, học phí

### Vector DB
- **FAISS:** `faiss_faq_tv_ts.index` (384 dim)
- **ChromaDB:** `chroma_faq_store/`

---

## 🛠️ Công nghệ

### Core Stack
- **Backend:** Flask 3.x, Python 3.9+
- **Frontend:** Streamlit 1.x
- **AI/ML:** Google Gemini 2.5 Flash, scikit-learn
- **Vector Search:** FAISS, ChromaDB, Sentence Transformers
- **Visualization:** Plotly
- **OCR:** Gemini Vision AI, Pillow

### Dependencies
```
streamlit
flask
flask_cors
google-generativeai
scikit-learn
pandas
numpy
plotly
sentence-transformers
faiss-cpu
chromadb
Pillow
python-dotenv
```

---

## 📁 Cấu trúc Project

```
AI_chatbot_rag_v2/
├── client.py                      # ⭐ Streamlit frontend
├── serve.py                       # ⭐ Flask backend API
├── ocr_analyzer.py               # ⭐ OCR & AI analysis
├── admission_score_data.py       # ⭐ Data loader
├── score_prediction.py           # ⭐ ML prediction
├── rag.py                        # ⭐ RAG system
├── prompt.py                     # Prompt templates
├── tool.py                       # Utilities
├── requirements.txt              # Dependencies
├── Dockerfile                    # Docker config
├── docker-compose.yml            # Orchestration
├── .env                          # ⚠️ Environment vars
│
├── data_diem_chuan.csv           # Main data
├── faq_tv_ts_final_2024_2025.csv # FAQ data
├── faiss_faq_tv_ts.index         # Vector index
├── chroma_faq_store/             # ChromaDB
│
└── FILES_TO_DELETE.md            # Cleanup guide
```

---

## 🐛 Troubleshooting

### Lỗi API Key
```bash
# Check .env file
GEMINI_API_KEY=your_key_here
```

### Port đã dùng
```bash
# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F
```

### Module not found
```bash
pip install -r requirements.txt --upgrade
```

---