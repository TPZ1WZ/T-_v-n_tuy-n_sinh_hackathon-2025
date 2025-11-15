"""
Module OCR và AI Analyzer cho học bạ
Đọc ảnh học bạ, trích xuất điểm số, phân tích và tư vấn ngành học phù hợp
"""

import os
from PIL import Image
import base64
from io import BytesIO
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini AI
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

def extract_transcript_info(image):
    """
    Sử dụng Gemini Vision để đọc và phân tích học bạ
    
    Args:
        image: PIL Image object
    
    Returns:
        dict: Thông tin trích xuất từ học bạ
    """
    try:
        # Khởi tạo model Gemini với vision
        model = genai.GenerativeModel('models/gemini-2.5-flash')
        
        # Prompt để trích xuất thông tin học bạ
        prompt = """
        Bạn là chuyên gia phân tích học bạ THPT Việt Nam. 
        
        Hãy phân tích ảnh học bạ này và trích xuất các thông tin sau:
        
        1. **Thông tin cá nhân:**
           - Họ và tên học sinh
           - Lớp/Khóa
           - Trường THPT
        
        2. **Điểm số các môn học (năm lớp 12 hoặc trung bình 3 năm):**
           - Toán
           - Văn (Ngữ Văn)
           - Tiếng Anh
           - Vật Lý
           - Hóa Học
           - Sinh Học
           - Lịch Sử
           - Địa Lý
           - GDCD (Giáo dục công dân)
        
        3. **Tổ hợp môn phù hợp (dựa trên điểm cao):**
           - A00: Toán, Lý, Hóa
           - A01: Toán, Lý, Anh
           - B00: Toán, Hóa, Sinh
           - C00: Văn, Sử, Địa
           - D01: Toán, Văn, Anh
           - Các tổ hợp khác
        
        4. **Đánh giá:**
           - Điểm mạnh của học sinh
           - Điểm yếu cần cải thiện
           - Xu hướng học tập (Khoa học tự nhiên/Khoa học xã hội/Cả hai)
        
        Trả về kết quả dưới dạng JSON với cấu trúc:
        ```json
        {
            "student_info": {
                "name": "...",
                "class": "...",
                "school": "..."
            },
            "scores": {
                "toan": 0.0,
                "van": 0.0,
                "anh": 0.0,
                "ly": 0.0,
                "hoa": 0.0,
                "sinh": 0.0,
                "su": 0.0,
                "dia": 0.0,
                "gdcd": 0.0
            },
            "recommended_combinations": [
                {
                    "code": "A00",
                    "name": "Toán - Lý - Hóa",
                    "total_score": 0.0,
                    "subjects": ["Toán", "Lý", "Hóa"]
                }
            ],
            "analysis": {
                "strengths": ["..."],
                "weaknesses": ["..."],
                "trend": "Khoa học tự nhiên/Khoa học xã hội/Cả hai"
            }
        }
        ```
        
        Nếu không đọc được thông tin nào, trả về null hoặc 0.
        Chỉ trả về JSON, không thêm text giải thích.
        """
        
        # Gửi request đến Gemini Vision
        response = model.generate_content([prompt, image])
        
        # Parse JSON response
        import json
        response_text = response.text.strip()
        
        # Remove markdown code blocks if present
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        
        result = json.loads(response_text.strip())
        return result
        
    except Exception as e:
        return {
            "error": str(e),
            "message": "Không thể đọc học bạ. Vui lòng thử lại hoặc nhập thủ công."
        }


def analyze_and_recommend_majors(transcript_data, all_schools_data):
    """
    Phân tích học bạ và gợi ý ngành học phù hợp dựa trên AI
    
    Args:
        transcript_data: Dict chứa thông tin học bạ đã trích xuất
        all_schools_data: Dict chứa dữ liệu điểm chuẩn các trường
    
    Returns:
        dict: Gợi ý chi tiết về ngành học và trường phù hợp
    """
    try:
        model = genai.GenerativeModel('models/gemini-2.5-flash')
        
        # Chuẩn bị context
        student_info = transcript_data.get("student_info", {})
        scores = transcript_data.get("scores", {})
        combinations = transcript_data.get("recommended_combinations", [])
        analysis = transcript_data.get("analysis", {})
        
        # Tính điểm các tổ hợp
        combinations_text = "\n".join([
            f"- {combo['code']} ({combo['name']}): {combo['total_score']:.1f} điểm"
            for combo in combinations
        ])
        
        prompt = f"""
        Bạn là chuyên gia tư vấn tuyển sinh đại học tại Việt Nam.
        
        **Thông tin học sinh:**
        - Họ tên: {student_info.get('name', 'N/A')}
        - Trường: {student_info.get('school', 'N/A')}
        - Lớp: {student_info.get('class', 'N/A')}
        
        **Điểm số các môn:**
        {', '.join([f"{k.capitalize()}: {v}" for k, v in scores.items() if v > 0])}
        
        **Tổ hợp môn phù hợp:**
        {combinations_text}
        
        **Phân tích:**
        - Điểm mạnh: {', '.join(analysis.get('strengths', []))}
        - Xu hướng: {analysis.get('trend', 'N/A')}
        
        Hãy đưa ra tư vấn chi tiết:
        
        1. **Top 5 ngành học PHÙ HỢP NHẤT** với hồ sơ này (dựa trên điểm số và xu hướng)
        2. **Lý do** tại sao mỗi ngành phù hợp
        3. **Triển vọng nghề nghiệp** của từng ngành
        4. **Lời khuyên** để cải thiện cơ hội trúng tuyển
        5. **Cảnh báo** về những ngành KHÔNG phù hợp (nếu có)
        
        Trả lời dưới dạng văn bản thân thiện, dễ hiểu, có cấu trúc rõ ràng với emoji.
        Tập trung vào việc TƯ VẤN CHÂN THÀNH, không chỉ liệt kê thông tin.
        """
        
        response = model.generate_content(prompt)
        
        return {
            "success": True,
            "recommendation": response.text,
            "combinations": combinations
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "recommendation": "Không thể tạo tư vấn. Vui lòng thử lại."
        }


def calculate_best_combinations(scores):
    """
    Tính toán các tổ hợp môn tốt nhất dựa trên điểm số
    
    Args:
        scores: Dict chứa điểm các môn
    
    Returns:
        list: Danh sách các tổ hợp được sắp xếp theo điểm giảm dần
    """
    combinations = [
        {"code": "A00", "name": "Toán - Lý - Hóa", "subjects": ["toan", "ly", "hoa"]},
        {"code": "A01", "name": "Toán - Lý - Anh", "subjects": ["toan", "ly", "anh"]},
        {"code": "B00", "name": "Toán - Hóa - Sinh", "subjects": ["toan", "hoa", "sinh"]},
        {"code": "C00", "name": "Văn - Sử - Địa", "subjects": ["van", "su", "dia"]},
        {"code": "D01", "name": "Toán - Văn - Anh", "subjects": ["toan", "van", "anh"]},
        {"code": "D07", "name": "Toán - Hóa - Anh", "subjects": ["toan", "hoa", "anh"]},
        {"code": "D08", "name": "Toán - Sinh - Anh", "subjects": ["toan", "sinh", "anh"]},
    ]
    
    results = []
    for combo in combinations:
        total = sum([scores.get(subject, 0) for subject in combo["subjects"]])
        if total > 0:  # Chỉ thêm nếu có điểm
            results.append({
                **combo,
                "total_score": total
            })
    
    # Sắp xếp theo điểm giảm dần
    results.sort(key=lambda x: x["total_score"], reverse=True)
    
    return results[:5]  # Top 5 tổ hợp
