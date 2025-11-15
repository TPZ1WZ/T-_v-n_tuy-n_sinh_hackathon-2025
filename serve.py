from flask import Flask, request, jsonify
from flask_cors import CORS
import asyncio
import os
import time
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import google.generativeai as genai
import traceback

# Import modules dự đoán điểm chuẩn
try:
    from admission_score_data import (
        get_all_schools,
        calculate_admission_score,
        get_admission_probability
    )
    from score_prediction import get_predictor_for_school
    PREDICTION_ENABLED = True
except ImportError:
    PREDICTION_ENABLED = False
    print("⚠️ Module dự đoán điểm chuẩn không khả dụng")

# ========= LOAD ENV =========
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("❌ GEMINI_API_KEY not found in .env")

genai.configure(api_key=GEMINI_API_KEY)

# ========= FAISS CONFIG =========
INDEX_PATH = "faiss_faq_tv_ts.index"
META_PATH = "faiss_faq_tv_ts_metadata.pkl"
DIM = 384

model = SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS
if os.path.exists(INDEX_PATH):
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadatas = pickle.load(f)
else:
    index = faiss.IndexFlatIP(DIM)
    metadatas = []

if index.d != DIM:
    print("⚠️ FAISS index sai kích thước, reset!")
    index = faiss.IndexFlatIP(DIM)
    metadatas = []

if index.ntotal == 0:
    print("⚠️ FAISS trống. Khuyến nghị nạp dữ liệu!")

# ========= ChromaDB =========
chroma_client = chromadb.PersistentClient(path="chroma_faq_store")
chroma_collection = chroma_client.get_or_create_collection("faq_tv_ts")

# ========= Flask App =========
app = Flask(__name__)
CORS(app)

conversation_history = {}

@app.errorhandler(Exception)
def handle_exception(e):
    return jsonify({"error": str(e)}), 500

@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok", "message": "Gemini RAG chatbot is running!"})


# ============================================
# PREDICTION API ENDPOINTS
# ============================================
@app.route("/api/schools", methods=["GET"])
def api_get_schools():
    """Lấy danh sách tất cả các trường"""
    if not PREDICTION_ENABLED:
        return jsonify({"error": "Prediction module not available"}), 503
    
    try:
        schools = get_all_schools()
        return jsonify({"schools": schools})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict_scores():
    """Dự đoán điểm chuẩn cho trường cụ thể"""
    if not PREDICTION_ENABLED:
        return jsonify({"error": "Prediction module not available"}), 503
    
    try:
        data = request.json
        school_name = data.get("school", "ĐH Luật TP.HCM")
        year = data.get("year", 2026)
        student_score = data.get("student_score", None)  # Optional
        
        predictor = get_predictor_for_school(school_name)
        if not predictor:
            return jsonify({"error": f"School '{school_name}' not found"}), 404
        
        predictions = predictor.predict_all_majors(year)
        
        # Thêm xác suất nếu có điểm học sinh
        if student_score:
            predictions["probability"] = predictions["Điểm dự đoán 2025"].apply(
                lambda x: get_admission_probability(student_score, x)[0]
            )
            predictions["status"] = predictions["Điểm dự đoán 2025"].apply(
                lambda x: get_admission_probability(student_score, x)[1]
            )
        
        return jsonify({
            "school": school_name,
            "year": year,
            "predictions": predictions.to_dict(orient="records")
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/calculate_admission_score", methods=["POST"])
def api_calculate_admission():
    """Tính điểm xét tuyển sau khi cộng ưu tiên"""
    if not PREDICTION_ENABLED:
        return jsonify({"error": "Prediction module not available"}), 503
    
    try:
        data = request.json
        base_score = float(data.get("base_score", 0))
        area = data.get("area", "Khu vực 1")
        priority = data.get("priority", "Không")
        
        admission_score = calculate_admission_score(base_score, area, priority)
        
        return jsonify({
            "base_score": base_score,
            "area": area,
            "priority": priority,
            "admission_score": admission_score
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================
# CALL GEMINI
# ============================================
def call_gemini(prompt: str) -> str:
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0.7,
            "max_output_tokens": 2048,
        }
    )

    return response.text if response else "⚠️ No response from Gemini."



# ============================================
# SAVE TO CHROMA ONLY (not FAISS - keep FAQ index clean)
# ============================================
def save_to_vector_store(message, thread_id, role="user"):
    try:
        embedding = model.encode(message).astype("float32")

        # Save Chroma only - do NOT pollute FAISS FAQ index
        chroma_collection.add(
            documents=[message],
            embeddings=[embedding.tolist()],
            ids=[f"{thread_id}_{int(time.time()*1000)}"],
            metadatas=[{
                "thread_id": thread_id,
                "role": role,
                "timestamp": time.time()
            }]
        )

    except Exception as e:
        print("Vector store error:", e)


# ============================================
# /chat ENDPOINT
# ============================================
@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    query = data.get("message", "")
    thread_id = data.get("thread_id", "1")

    if not query:
        return jsonify({"error": "Missing message"}), 400

    if thread_id not in conversation_history:
        conversation_history[thread_id] = []

    # Build conversation history
    conversation_history[thread_id].append({"role": "user", "content": query})

    # ========================================================
    # STEP 1: LLM ANALYZES QUERY AND DECIDES ACTION
    # ========================================================
    
    # Build conversation context for LLM
    conv_context = ""
    recent_history = conversation_history[thread_id][-4:]  # Last 2 exchanges
    if len(recent_history) > 1:
        conv_context = "Lịch sử hội thoại:\n"
        for turn in recent_history[:-1]:
            conv_context += f"- {turn['role']}: {turn['content']}\n"
    
    # LLM decides what to do
    decision_prompt = (
        "Bạn là trợ lý thông minh phân tích câu hỏi của sinh viên về Trường Đại học Luật TP.HCM.\n\n"
        f"{conv_context}\n"
        f"Câu hỏi hiện tại: {query}\n\n"
        "Hãy phân loại câu hỏi này vào 1 trong 5 loại:\n"
        "1. SMALL_TALK - Chào hỏi, cảm ơn, tạm biệt (hello, xin chào, cảm ơn, ok, bye)\n"
        "2. LAW_SCHOOL_FAQ - Câu hỏi về tuyển sinh/đào tạo Trường Luật (xét tuyển, học phí, ngành học, ký túc xá, chuẩn đầu ra...)\n"
        "3. PREDICTION - Câu hỏi DỰ ĐOÁN/XÁC SUẤT điểm chuẩn các năm tới (dự đoán, dự báo, xu hướng, khả năng đỗ, xác suất trúng tuyển)\n"
        "4. OTHER_SCHOOL - Câu hỏi về trường đại học KHÁC (Sư Phạm Kỹ Thuật, Bách Khoa, UEH...)\n"
        "5. GENERAL - Câu hỏi chung về giáo dục/nghề nghiệp\n\n"
        "CHỈ TRẢ LỜI MỘT TỪ: SMALL_TALK hoặc LAW_SCHOOL_FAQ hoặc PREDICTION hoặc OTHER_SCHOOL hoặc GENERAL"
    )
    
    try:
        decision = call_gemini(decision_prompt).strip().upper()
        print(f"[LLM DECISION] {decision}")
    except Exception as e:
        print(f"Decision error: {e}")
        decision = "LAW_SCHOOL_FAQ"  # Default to FAQ
    
    # ========================================================
    # STEP 2: EXECUTE ACTION BASED ON LLM DECISION
    # ========================================================
    
    answer = ""
    
    # CASE 1: Small Talk
    if "SMALL_TALK" in decision:
        small_talk_prompt = (
            "Bạn là trợ lý tư vấn tuyển sinh thân thiện của Trường Đại học Luật TP.HCM.\n"
            f"Sinh viên nói: {query}\n\n"
            "Trả lời thân thiện, tự nhiên. Nếu là lời chào, giới thiệu bản thân. Nếu cảm ơn, đáp lại lịch sự.\n"
            "Trả lời:"
        )
        try:
            answer = call_gemini(small_talk_prompt)
        except Exception as e:
            print(f"Small talk error: {e}")
            answer = "Xin chào! Tôi là trợ lý tư vấn tuyển sinh của Trường Đại học Luật TP.HCM. Bạn cần hỗ trợ gì nhé?"
    
    # CASE 2: Prediction questions -> Use ML model
    elif "PREDICTION" in decision and PREDICTION_ENABLED:
        try:
            print("[PREDICTION MODE] Using ML predictor")
            
            # Extract school name and student info from query
            extract_prompt = (
                f"Từ câu hỏi: '{query}'\n\n"
                "Trích xuất thông tin:\n"
                "1. Trường (ĐH Luật TP.HCM, ĐH Kinh tế - Luật, ĐH Khoa học Xã hội và Nhân văn, ĐH Sư phạm TP.HCM, ĐH Kinh tế TP.HCM)\n"
                "2. Điểm số học sinh (nếu có)\n"
                "3. Ngành học (nếu có)\n\n"
                "Trả lời theo format JSON:\n"
                '{"school": "tên trường", "student_score": số hoặc null, "major": "tên ngành" hoặc null}\n'
                "Nếu không nói rõ trường, mặc định là 'ĐH Luật TP.HCM'"
            )
            
            extraction = call_gemini(extract_prompt).strip()
            # Parse JSON (simple parsing)
            import json
            try:
                info = json.loads(extraction)
            except:
                info = {"school": "ĐH Luật TP.HCM", "student_score": None, "major": None}
            
            school_name = info.get("school", "ĐH Luật TP.HCM")
            student_score = info.get("student_score")
            major = info.get("major")
            
            predictor = get_predictor_for_school(school_name)
            if predictor:
                predictions = predictor.predict_all_majors(2026)
                
                # Format prediction results
                result_text = f"📊 **Dự đoán điểm chuẩn {school_name} năm 2026:**\n\n"
                
                for _, row in predictions.iterrows():
                    major_name = row['Ngành']
                    # Get last year column dynamically
                    last_year_col = [c for c in row.index if 'Điểm chuẩn' in c and c != 'Điểm dự đoán 2026'][0]
                    score_last = row[last_year_col]
                    score_2026 = row['Điểm dự đoán 2026']
                    trend = row['Tốc độ tăng']
                    confidence = row['Độ tin cậy']
                    
                    result_text += f"🔹 **{major_name}**\n"
                    result_text += f"   - {last_year_col}: {score_last}\n"
                    result_text += f"   - Dự đoán 2026: **{score_2026}** (độ tin cậy {confidence})\n"
                    result_text += f"   - Xu hướng: {trend}\n"
                    
                    # Nếu có điểm học sinh
                    if student_score:
                        prob, icon = get_admission_probability(student_score, score_2026)
                        diff = student_score - score_2026
                        result_text += f"   - Với điểm {student_score}: {icon} {prob} (chênh lệch: {diff:+.1f})\n"
                    
                    result_text += "\n"
                
                result_text += "\n💡 **Lưu ý:** Dự đoán dựa trên dữ liệu chính thức từ Bộ GD&ĐT (2020-2024). Điểm chuẩn thực tế có thể thay đổi tùy số lượng thí sinh đăng ký năm 2026.\n"
                
                # LLM adds analysis
                analysis_prompt = (
                    f"Dữ liệu dự đoán:\n{result_text}\n\n"
                    f"Câu hỏi: {query}\n\n"
                    "Hãy:\n"
                    "1. Tóm tắt ngắn gọn thông tin quan trọng\n"
                    "2. Đưa ra 2-3 lời khuyên cụ thể cho học sinh\n"
                    "3. Giữ nguyên bảng dữ liệu ở trên\n\n"
                    "Trả lời:"
                )
                
                answer = result_text + "\n---\n\n" + call_gemini(analysis_prompt)
            else:
                answer = f"Xin lỗi, hiện tại chưa có dữ liệu dự đoán cho {school_name}."
        
        except Exception as e:
            print(f"Prediction error: {e}")
            traceback.print_exc()
            answer = "Xin lỗi, có lỗi khi dự đoán điểm chuẩn. Bạn có thể thử lại hoặc vào tab 'Dự đoán Điểm chuẩn' để xem chi tiết."
    
    # CASE 3: FAQ about Law School -> Query RAG
    elif "LAW_SCHOOL_FAQ" in decision:
        try:
            from rag import search_faiss
            retrieved = search_faiss(query)
            
            if retrieved and not retrieved.strip().startswith("Không tìm thấy"):
                retrieved_docs = [doc.strip() for doc in retrieved.split("\n\n- ") if doc.strip()]
                print(f"[RAG] Found {len(retrieved_docs)} documents")
                
                # Format RAG context
                rag_context = "\n\n".join([f"[Doc {i+1}]: {doc}" for i, doc in enumerate(retrieved_docs)])
                
                # LLM synthesizes with RAG + own knowledge
                synthesis_prompt = (
                    "Bạn là trợ lý tư vấn tuyển sinh của Trường Đại học Luật TP.HCM.\n\n"
                    f"=== DỮ LIỆU TỪ HỆ THỐNG ===\n{rag_context}\n\n"
                    f"{conv_context}\n"
                    f"=== CÂU HỎI ===\n{query}\n\n"
                    "YÊU CẦU:\n"
                    "- ƯU TIÊN dùng dữ liệu từ hệ thống\n"
                    "- Nếu dữ liệu KHÔNG ĐẦY ĐỦ: Bổ sung kiến thức chung về tuyển sinh VN (điểm chuẩn tham khảo, quy trình...)\n"
                    "- NÊU RÕ phần nào từ hệ thống, phần nào là tham khảo chung\n"
                    "- Trả lời thân thiện, đầy đủ\n\n"
                    "Trả lời:"
                )
                answer = call_gemini(synthesis_prompt)
            else:
                # No RAG data -> LLM uses general knowledge
                print("[NO RAG] Using LLM general knowledge")
                general_prompt = (
                    f"Bạn là trợ lý giáo dục. Sinh viên hỏi về Trường Đại học Luật TP.HCM:\n{query}\n\n"
                    "Trả lời dựa trên kiến thức chung về tuyển sinh đại học VN. "
                    "Nói rõ 'Theo thông tin chung' và khuyên liên hệ phòng Đào tạo."
                )
                answer = call_gemini(general_prompt)
        except Exception as e:
            print(f"RAG error: {e}")
            answer = "Xin lỗi, thông tin này chưa có trong hệ thống. Bạn có thể liên hệ phòng Đào tạo để được tư vấn cụ thể."
    
    # CASE 4: Other schools -> LLM general knowledge
    elif "OTHER_SCHOOL" in decision:
        other_school_prompt = (
            f"Bạn là trợ lý giáo dục am hiểu về hệ thống đại học Việt Nam.\n"
            f"Câu hỏi: {query}\n\n"
            "Trả lời ngắn gọn dựa trên kiến thức chung. Bắt đầu bằng 'Theo thông tin chung' "
            "và khuyên liên hệ trực tiếp với trường để chắc chắn."
        )
        try:
            answer = call_gemini(other_school_prompt)
        except Exception as e:
            print(f"Other school error: {e}")
            answer = "Xin lỗi, tôi chỉ có thông tin chi tiết về Trường Đại học Luật TP.HCM. Bạn nên liên hệ trực tiếp với trường bạn quan tâm nhé!"
    
    # CASE 5: General questions -> LLM direct answer
    else:
        general_prompt = f"Bạn là trợ lý giáo dục. Câu hỏi: {query}\n\nTrả lời ngắn gọn, thân thiện bằng tiếng Việt."
        try:
            answer = call_gemini(general_prompt)
        except Exception as e:
            print(f"General error: {e}")
            answer = "Xin lỗi, tôi không thể trả lời câu hỏi này. Bạn có thể hỏi về tuyển sinh Trường Đại học Luật TP.HCM nhé!"

    conversation_history[thread_id].append({"role": "assistant", "content": answer})

    # Save to FAISS + Chroma
    save_to_vector_store(query, thread_id, role="user")
    save_to_vector_store(answer, thread_id, role="assistant")

    return jsonify({
        "role": "assistant",
        "content": answer
    })


# ============================================
# RUN THE APP
# ============================================
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
