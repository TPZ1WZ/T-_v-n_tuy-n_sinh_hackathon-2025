import streamlit as st
import requests
import uuid
from datetime import datetime
import pandas as pd

# Import modules dự đoán điểm chuẩn
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    st.warning("⚠️ Chưa cài đặt plotly. Chạy: pip install plotly")

try:
    from admission_score_data import (
        get_all_schools, 
        get_school_dataframe,
        calculate_admission_score,
        get_admission_probability,
        PRIORITY_AREA,
        PRIORITY_OBJECT
    )
    from score_prediction import get_predictor_for_school
    PREDICTION_AVAILABLE = True
except ImportError:
    PREDICTION_AVAILABLE = False

# === Cấu hình trang
st.set_page_config(
    page_title="Hệ thống Tư vấn Tuyển sinh Thông minh",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# === CSS giao diện
st.markdown("""
<style>
    .header-container {
        background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
        color: white;
        padding: 2rem;
        border-radius: 1rem;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
        color: white !important;
    }
    .header-subtitle {
        font-size: 1.1rem;
        opacity: 0.9;
        color: white !important;
    }
    .chat-message {
        display: flex;
        padding: 1.25rem;
        margin-bottom: 1rem;
        border-radius: 1rem;
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .chat-message.user {
        background: rgba(59, 130, 246, 0.1);
        border-left: 4px solid #3b82f6;
        margin-left: 3rem;
        color: inherit;
    }
    .chat-message.assistant {
        background: rgba(16, 185, 129, 0.1);
        border-left: 4px solid #10b981;
        margin-right: 3rem;
        color: inherit;
    }
    .avatar {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        margin-right: 1rem;
        border: 2px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    .message-content {
        flex: 1;
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
        color: inherit;
    }
    .message-timestamp {
        font-size: 0.75rem;
        opacity: 0.7;
        margin-top: 0.25rem;
    }
    .stForm {
        background: var(--background-color);
        padding: 1rem;
        border-radius: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        margin-top: 2rem;
    }
    .sidebar-section {
        background: var(--background-color);
        padding: 1.5rem;
        border-radius: 1rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        color: inherit;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {visibility: hidden;}
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        margin-bottom: 1rem;
    }
    .prediction-card {
        background: rgba(59, 130, 246, 0.1);
        padding: 1.5rem;
        border-radius: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #3b82f6;
    }
</style>
""", unsafe_allow_html=True)

# === API cấu hình
API_ENDPOINT = "http://127.0.0.1:5000/chat"
HEADERS = {"Content-Type": "application/json"}

# === Session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "student_profile" not in st.session_state:
    st.session_state.student_profile = {
        "name": "",
        "score": 0.0,
        "area": "Khu vực 1",
        "priority": "Không"
    }

# === Tabs chính
tab1, tab2, tab3, tab4 = st.tabs(["💭 Chat Tư vấn", "📈 Dự đoán Điểm chuẩn", "⚖️ So sánh Trường", "🎯 AI Đọc Học bạ"])

# ==================== TAB 1: CHAT TƯ VẤN ====================
with tab1:
    st.markdown("""
        <div class="header-container">
            <div class="header-title">
                <span style="font-size: 2.5rem;">💭</span>
                Chatbot AI RAG
            </div>
            <div class="header-subtitle">
                Trợ lý thông minh với khả năng tìm kiếm và trả lời chính xác
            </div>
        </div>
    """, unsafe_allow_html=True)

    def display_messages():
        for message in st.session_state.messages:
            role = message["role"]
            content = message["content"]
            timestamp = message.get("timestamp", datetime.now().strftime("%H:%M"))
            avatar_url = (
                "https://api.dicebear.com/7.x/bottts/svg?seed=assistant"
                if role == "assistant"
                else "https://api.dicebear.com/7.x/personas/svg?seed=user"
            )
            
            st.markdown(f"""
            <div class="chat-message {role}">
                <img class="avatar" src="{avatar_url}" />
                <div class="message-content">
                    <div>{content}</div>
                    <div class="message-timestamp">{timestamp}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    def send_message():
        user_input = st.session_state.get("user_input", "")
        if not user_input.strip():
            return
        
        timestamp = datetime.now().strftime("%H:%M")
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "timestamp": timestamp
        })
        
        with st.spinner("🤔 Đang xử lý..."):
            try:
                response = requests.post(API_ENDPOINT, json={
                    "message": user_input,
                    "thread_id": st.session_state.thread_id
                }, headers=HEADERS)
                
                if response.status_code == 200:
                    assistant_content = response.json()["content"]
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": assistant_content,
                        "timestamp": datetime.now().strftime("%H:%M")
                    })
                else:
                    st.error(f"❌ Lỗi: {response.status_code} - {response.text}")
            except Exception as e:
                st.error(f"⚠️ Lỗi kết nối: {e}")

    display_messages()

    # Voice recognition HTML component – mic tròn, tooltip phía trên, không khuất chữ
    voice_html = """
    <style>
    #voice-container {
        position: relative;
        width: 100%;
        height: 100%;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    #voice-btn {
        width: 40px;
        height: 40px;
        border-radius: 999px;
        border: none;
        cursor: pointer;
        font-size: 22px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        box-shadow: 0 2px 6px rgba(0,0,0,0.2);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    #voice-btn:hover {
        transform: translateY(-1px);
        box-shadow: 0 3px 8px rgba(0,0,0,0.25);
    }
    #voice-btn.recording {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    #voice-btn:disabled {
        opacity: 0.5;
        cursor: not-allowed;
    }
    #voice-status {
        position: absolute;
        bottom: 46px;          /* nổi phía trên nút */
        right: 0;
        padding: 4px 8px;
        border-radius: 6px;
        font-size: 11px;
        background: rgba(15, 23, 42, 0.95);
        color: #f9fafb;
        box-shadow: 0 2px 8px rgba(0,0,0,0.4);
        display: none;
        white-space: nowrap;
        z-index: 9999;
    }
    #voice-status::before {
        content: "";
        position: absolute;
        bottom: -6px;
        right: 10px;
        border-width: 6px 6px 0 6px;
        border-style: solid;
        border-color: rgba(15, 23, 42, 0.95) transparent transparent transparent;
    }
    </style>

    <div id="voice-container">
        <button id="voice-btn" title="Nhấn để nói">🎤</button>
        <div id="voice-status"></div>
    </div>

    <script>
    const btn = document.getElementById("voice-btn");
    const statusBox = document.getElementById("voice-status");
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
        btn.disabled = true;
        btn.title = "Trình duyệt không hỗ trợ (Hãy dùng Chrome hoặc Edge)";
    }

    let recog = null;
    let recording = false;

    function showStatus(text) {
        statusBox.textContent = text;
        statusBox.style.display = "block";
    }

    function hideStatus(delay = 2000) {
        setTimeout(() => {
            statusBox.style.display = "none";
        }, delay);
    }

    // Tìm ô nhập trong trang Streamlit bên ngoài iframe
    function findInputBox() {
        let inputs = parent.document.querySelectorAll("input[placeholder*='Nhập câu hỏi']");
        if (inputs.length > 0) return inputs[0];

        inputs = parent.document.querySelectorAll("input[aria-label='💬']");
        if (inputs.length > 0) return inputs[0];

        inputs = parent.document.querySelectorAll("input[type='text']");
        for (let input of inputs) {
            if (!input.closest('[data-testid="stSidebar"]') &&
                !input.closest('header') &&
                input.offsetParent !== null) {
                return input;
            }
        }

        inputs = parent.document.querySelectorAll("input[type='text']");
        for (let i = inputs.length - 1; i >= 0; i--) {
            if (inputs[i].offsetParent !== null) {
                return inputs[i];
            }
        }
        return null;
    }

    btn.addEventListener("click", () => {
        if (!SpeechRecognition) return;

        if (recording && recog) {
            recog.stop();
            return;
        }

        recog = new SpeechRecognition();
        recog.lang = "vi-VN";
        recog.continuous = false;

        recog.onstart = () => {
            recording = true;
            btn.classList.add("recording");
            btn.textContent = "🔴";
            showStatus("🎤 Đang nghe...");
        };

        recog.onresult = (event) => {
            const text = event.results[0][0].transcript;

            const input = findInputBox();
            if (!input) {
                showStatus("❌ Không tìm thấy ô nhập!");
                hideStatus();
                return;
            }

            const setter = Object.getOwnPropertyDescriptor(
                window.HTMLInputElement.prototype,
                "value"
            ).set;
            setter.call(input, text);

            input.dispatchEvent(new Event("input", { bubbles: true }));

            showStatus("✅ Đã nhập: " + text);
            hideStatus(3000);
        };

        recog.onerror = (event) => {
            recording = false;
            btn.classList.remove("recording");
            btn.textContent = "🎤";

            let msg = "❌ Lỗi: ";
            if (event.error === "no-speech") msg += "Không phát hiện giọng nói";
            else if (event.error === "not-allowed") msg += "Không có quyền mic";
            else msg += event.error;

            showStatus(msg);
            hideStatus(3000);
        };

        recog.onend = () => {
            recording = false;
            btn.classList.remove("recording");
            btn.textContent = "🎤";
        };

        recog.start();
    });
    </script>
    """

    # Form chat: input + nút gửi + nút mic cùng hàng
    with st.form(key="chat_form", clear_on_submit=True):
        col_input, col_send, col_mic = st.columns([10, 2, 1])
        with col_input:
            st.text_input(
                "💬",
                key="user_input",
                label_visibility="collapsed",
                placeholder="Nhập câu hỏi của bạn..."
            )
        with col_send:
            st.form_submit_button(
                "Gửi ✨",
                on_click=send_message,
                type="primary"
            )
        with col_mic:
            st.components.v1.html(voice_html, height=90)  # cao hơn chút để tooltip không bị cắt

# ==================== TAB 2: DỰ ĐOÁN ĐIỂM CHUẨN ====================
with tab2:
    if not PREDICTION_AVAILABLE:
        st.error("⚠️ Module dự đoán chưa được cài đặt. Vui lòng kiểm tra file admission_score_data.py và score_prediction.py")
    else:
        st.markdown("""
            <div class="header-container">
                <div class="header-title">
                    <span style="font-size: 2.5rem;">📈</span>
                    Dự đoán Điểm chuẩn 2026
                </div>
                <div class="header-subtitle">
                    Dữ liệu thực từ Bộ GD&ĐT | Dự đoán bằng Machine Learning
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Profile học sinh
        st.subheader("👤 Thông tin của bạn")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            student_name = st.text_input("Họ và tên", value=st.session_state.student_profile["name"], key="profile_name")
        with col2:
            base_score = st.number_input("Tổng điểm 3 môn", min_value=0.0, max_value=30.0, value=st.session_state.student_profile["score"], step=0.25, key="profile_score")
        with col3:
            area = st.selectbox("Khu vực", list(PRIORITY_AREA.keys()), index=list(PRIORITY_AREA.keys()).index(st.session_state.student_profile["area"]), key="profile_area")
        with col4:
            priority = st.selectbox("Đối tượng ưu tiên", list(PRIORITY_OBJECT.keys()), index=list(PRIORITY_OBJECT.keys()).index(st.session_state.student_profile["priority"]), key="profile_priority")
        
        # Lưu profile
        st.session_state.student_profile = {
            "name": student_name,
            "score": base_score,
            "area": area,
            "priority": priority
        }
        
        # Tính điểm xét tuyển
        admission_score = calculate_admission_score(base_score, area, priority)
        
        st.markdown(f"""
        <div class="metric-card">
            <h3>🎯 Điểm xét tuyển của bạn</h3>
            <h1 style="font-size: 3rem; margin: 0;">{admission_score:.2f}</h1>
            <p>Điểm gốc: {base_score} + Khu vực: +{PRIORITY_AREA[area]} + Đối tượng: +{PRIORITY_OBJECT[priority]}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Chọn trường
        st.subheader("🏫 Chọn trường để dự đoán")
        schools = get_all_schools()
        selected_school = st.selectbox("Chọn trường", schools, key="selected_school")
        
        # Hai nút: Dự đoán và Gợi ý
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            btn_predict = st.button("🔮 Dự đoán điểm chuẩn", type="primary", use_container_width=True)
        with col_btn2:
            btn_recommend = st.button("✨ Gợi ý tất cả trường phù hợp", type="secondary", use_container_width=True)
        
        if btn_predict:
            with st.spinner("Đang phân tích dữ liệu..."):
                predictor = get_predictor_for_school(selected_school)
                if predictor is None:
                    st.error("Không thể tải dữ liệu trường này")
                else:
                    # Dự đoán cho tất cả ngành
                    predictions_df = predictor.predict_all_majors(2026)
                    
                    st.subheader(f"📈 Dự đoán điểm chuẩn {selected_school} năm 2026")
                    
                    # Thêm cột xác suất trúng tuyển
                    predictions_df["Xác suất trúng tuyển"] = predictions_df["Điểm dự đoán 2026"].apply(
                        lambda x: get_admission_probability(admission_score, x)[0]
                    )
                    predictions_df["Trạng thái"] = predictions_df["Điểm dự đoán 2026"].apply(
                        lambda x: get_admission_probability(admission_score, x)[1]
                    )
                    
                    # Hiển thị bảng
                    st.dataframe(
                        predictions_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Trạng thái": st.column_config.TextColumn(""),
                            "Điểm dự đoán 2026": st.column_config.NumberColumn(
                                "Điểm dự đoán 2026",
                                format="%.1f"
                            )
                        }
                    )
                    
                    # Vẽ biểu đồ xu hướng nếu có plotly
                    if PLOTLY_AVAILABLE:
                        st.subheader("📊 Xu hướng điểm chuẩn qua các năm")
                        
                        df_history = get_school_dataframe(selected_school)
                        years = ["2020", "2021", "2022", "2023", "2024"]
                        
                        fig = go.Figure()
                        
                        for idx, row in df_history.iterrows():
                            major = row["Ngành"]
                            scores = [row[year] for year in years]
                            
                            # Thêm điểm dự đoán 2026
                            pred_score = predictions_df[predictions_df["Ngành"] == major]["Điểm dự đoán 2026"].values[0]
                            years_with_pred = years + ["2026"]
                            scores_with_pred = scores + [pred_score]
                            
                            fig.add_trace(go.Scatter(
                                x=years_with_pred,
                                y=scores_with_pred,
                                mode='lines+markers',
                                name=major,
                                line=dict(width=2),
                                marker=dict(size=8)
                            ))
                        
                        fig.update_layout(
                            title="Xu hướng điểm chuẩn các ngành",
                            xaxis_title="Năm",
                            yaxis_title="Điểm chuẩn",
                            hovermode='x unified',
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Gợi ý ngành phù hợp
                    st.subheader("💡 Gợi ý ngành học phù hợp")
                    
                    # Phân loại ngành theo mức độ phù hợp
                    all_majors = []
                    for idx, row in predictions_df.iterrows():
                        prob, icon = get_admission_probability(admission_score, row["Điểm dự đoán 2026"])
                        diff = admission_score - row["Điểm dự đoán 2026"]
                        
                        # Get last year column dynamically
                        last_year_col = [c for c in row.index if 'Chỉ tiêu' in c][-1] if any('Chỉ tiêu' in c for c in row.index) else None
                        chi_tieu = row[last_year_col] if last_year_col else 'N/A'
                        
                        all_majors.append({
                            'name': row['Ngành'],
                            'cutoff': row['Điểm dự đoán 2026'],
                            'diff': diff,
                            'prob': prob,
                            'icon': icon,
                            'chi_tieu': chi_tieu
                        })
                    
                    # Phân loại theo khoảng cách điểm
                    very_suitable = [m for m in all_majors if m['diff'] >= 2.0]  # Cao hơn 2+ điểm
                    suitable = [m for m in all_majors if 0.5 <= m['diff'] < 2.0]  # Cao hơn 0.5-2 điểm
                    challenging = [m for m in all_majors if 0 <= m['diff'] < 0.5]  # Cao hơn 0-0.5 điểm
                    reach = [m for m in all_majors if m['diff'] < 0]  # Thấp hơn điểm chuẩn
                    
                    # Thống kê tổng quan
                    total_suitable = len(very_suitable) + len(suitable) + len(challenging)
                    if total_suitable > 0:
                        st.success(f"✅ Bạn có khả năng trúng tuyển {total_suitable}/{len(predictions_df)} ngành")
                    else:
                        st.info(f"💪 Hãy cố gắng thêm! Hiện tại điểm của bạn chưa đạt ngưỡng dự đoán cho các ngành.")
                    
                    # Hiển thị từng nhóm với expander
                    if len(very_suitable) > 0:
                        with st.expander(f"✅ **Rất phù hợp** ({len(very_suitable)} ngành) - Khả năng trúng tuyển rất cao", expanded=True):
                            st.caption("Điểm của bạn cao hơn điểm dự đoán ≥ 2.0 điểm")
                            for m in sorted(very_suitable, key=lambda x: x['diff'], reverse=True):
                                st.markdown(f"""
                                <div class="prediction-card" style="border-left: 4px solid #28a745;">
                                    <h4>{m['icon']} {m['name']}</h4>
                                    <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                    <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #28a745; font-weight: bold;">(+{m['diff']:.1f} điểm)</span></p>
                                    <p><strong>Xác suất:</strong> {m['prob']}</p>
                                    <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    if len(suitable) > 0:
                        with st.expander(f"👍 **Phù hợp** ({len(suitable)} ngành) - Khả năng trúng tuyển tốt", expanded=True):
                            st.caption("Điểm của bạn cao hơn điểm dự đoán 0.5-2.0 điểm")
                            for m in sorted(suitable, key=lambda x: x['diff'], reverse=True):
                                st.markdown(f"""
                                <div class="prediction-card" style="border-left: 4px solid #17a2b8;">
                                    <h4>{m['icon']} {m['name']}</h4>
                                    <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                    <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #17a2b8; font-weight: bold;">(+{m['diff']:.1f} điểm)</span></p>
                                    <p><strong>Xác suất:</strong> {m['prob']}</p>
                                    <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    if len(challenging) > 0:
                        with st.expander(f"⚡ **Cạnh tranh** ({len(challenging)} ngành) - Cần chuẩn bị tốt", expanded=False):
                            st.caption("Điểm của bạn cao hơn điểm dự đoán 0-0.5 điểm - Khoảng cách nhỏ, cần thận trọng")
                            for m in sorted(challenging, key=lambda x: x['diff'], reverse=True):
                                st.markdown(f"""
                                <div class="prediction-card" style="border-left: 4px solid #ffc107;">
                                    <h4>{m['icon']} {m['name']}</h4>
                                    <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                    <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #ffc107; font-weight: bold;">(+{m['diff']:.1f} điểm)</span></p>
                                    <p><strong>Xác suất:</strong> {m['prob']}</p>
                                    <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    if len(reach) > 0:
                        with st.expander(f"🎯 **Thử thách** ({len(reach)} ngành) - Cần nỗ lực thêm", expanded=False):
                            st.caption("Điểm của bạn thấp hơn điểm dự đoán - Ngành khó nhưng không phải không thể")
                            for m in sorted(reach, key=lambda x: x['diff'], reverse=True):
                                st.markdown(f"""
                                <div class="prediction-card" style="border-left: 4px solid #dc3545;">
                                    <h4>{m['icon']} {m['name']}</h4>
                                    <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                    <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #dc3545; font-weight: bold;">({m['diff']:.1f} điểm)</span></p>
                                    <p><strong>Xác suất:</strong> {m['prob']}</p>
                                    <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                    <p style="color: #dc3545; font-style: italic;">💡 Cần cải thiện thêm {abs(m['diff']):.1f} điểm</p>
                                </div>
                                """, unsafe_allow_html=True)
        
        # Xử lý nút "Gợi ý ngành phù hợp tất cả trường"
        if btn_recommend:
            with st.spinner("Đang phân tích tất cả trường và gợi ý ngành phù hợp..."):
                st.markdown("---")
                st.subheader("💡 Gợi ý ngành học phù hợp tại tất cả các trường")
                
                # Lặp qua tất cả các trường
                all_schools = get_all_schools()
                total_suitable_all = 0
                total_majors_all = 0
                
                for school in all_schools:
                    predictor = get_predictor_for_school(school)
                    if predictor is None:
                        continue
                    
                    # Dự đoán cho tất cả ngành của trường này
                    predictions_df = predictor.predict_all_majors(2026)
                    
                    # Phân loại ngành theo mức độ phù hợp
                    all_majors = []
                    for idx, row in predictions_df.iterrows():
                        prob, icon = get_admission_probability(admission_score, row["Điểm dự đoán 2026"])
                        diff = admission_score - row["Điểm dự đoán 2026"]
                        
                        # Get last year column dynamically
                        last_year_col = [c for c in row.index if 'Chỉ tiêu' in c][-1] if any('Chỉ tiêu' in c for c in row.index) else None
                        chi_tieu = row[last_year_col] if last_year_col else 'N/A'
                        
                        all_majors.append({
                            'name': row['Ngành'],
                            'cutoff': row['Điểm dự đoán 2026'],
                            'diff': diff,
                            'prob': prob,
                            'icon': icon,
                            'chi_tieu': chi_tieu
                        })
                    
                    # Phân loại theo khoảng cách điểm
                    very_suitable = [m for m in all_majors if m['diff'] >= 2.0]  # Cao hơn 2+ điểm
                    suitable = [m for m in all_majors if 0.5 <= m['diff'] < 2.0]  # Cao hơn 0.5-2 điểm
                    challenging = [m for m in all_majors if 0 <= m['diff'] < 0.5]  # Cao hơn 0-0.5 điểm
                    reach = [m for m in all_majors if m['diff'] < 0]  # Thấp hơn điểm chuẩn
                    
                    # Thống kê cho trường này
                    total_suitable = len(very_suitable) + len(suitable) + len(challenging)
                    total_suitable_all += total_suitable
                    total_majors_all += len(predictions_df)
                    
                    # Chỉ hiển thị trường nếu có ngành phù hợp
                    if total_suitable > 0:
                        st.markdown(f"### 🏫 {school}")
                        st.success(f"✅ Bạn có khả năng trúng tuyển {total_suitable}/{len(predictions_df)} ngành")
                        
                        # Hiển thị từng nhóm với expander
                        if len(very_suitable) > 0:
                            with st.expander(f"✅ **Rất phù hợp** ({len(very_suitable)} ngành) - Khả năng trúng tuyển rất cao", expanded=True):
                                st.caption("Điểm của bạn cao hơn điểm dự đoán ≥ 2.0 điểm")
                                for m in sorted(very_suitable, key=lambda x: x['diff'], reverse=True):
                                    st.markdown(f"""
                                    <div class="prediction-card" style="border-left: 4px solid #28a745;">
                                        <h4>{m['icon']} {m['name']}</h4>
                                        <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                        <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #28a745; font-weight: bold;">(+{m['diff']:.1f} điểm)</span></p>
                                        <p><strong>Xác suất:</strong> {m['prob']}</p>
                                        <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        if len(suitable) > 0:
                            with st.expander(f"👍 **Phù hợp** ({len(suitable)} ngành) - Khả năng trúng tuyển tốt", expanded=True):
                                st.caption("Điểm của bạn cao hơn điểm dự đoán 0.5-2.0 điểm")
                                for m in sorted(suitable, key=lambda x: x['diff'], reverse=True):
                                    st.markdown(f"""
                                    <div class="prediction-card" style="border-left: 4px solid #17a2b8;">
                                        <h4>{m['icon']} {m['name']}</h4>
                                        <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                        <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #17a2b8; font-weight: bold;">(+{m['diff']:.1f} điểm)</span></p>
                                        <p><strong>Xác suất:</strong> {m['prob']}</p>
                                        <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        if len(challenging) > 0:
                            with st.expander(f"⚡ **Cạnh tranh** ({len(challenging)} ngành) - Cần chuẩn bị tốt", expanded=False):
                                st.caption("Điểm của bạn cao hơn điểm dự đoán 0-0.5 điểm - Khoảng cách nhỏ, cần thận trọng")
                                for m in sorted(challenging, key=lambda x: x['diff'], reverse=True):
                                    st.markdown(f"""
                                    <div class="prediction-card" style="border-left: 4px solid #ffc107;">
                                        <h4>{m['icon']} {m['name']}</h4>
                                        <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                        <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #ffc107; font-weight: bold;">(+{m['diff']:.1f} điểm)</span></p>
                                        <p><strong>Xác suất:</strong> {m['prob']}</p>
                                        <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        if len(reach) > 0:
                            with st.expander(f"🎯 **Thử thách** ({len(reach)} ngành) - Cần nỗ lực thêm", expanded=False):
                                st.caption("Điểm của bạn thấp hơn điểm dự đoán - Ngành khó nhưng không phải không thể")
                                for m in sorted(reach, key=lambda x: x['diff'], reverse=True):
                                    st.markdown(f"""
                                    <div class="prediction-card" style="border-left: 4px solid #dc3545;">
                                        <h4>{m['icon']} {m['name']}</h4>
                                        <p><strong>Điểm dự đoán 2026:</strong> {m['cutoff']:.1f}</p>
                                        <p><strong>Điểm của bạn:</strong> {admission_score:.1f} <span style="color: #dc3545; font-weight: bold;">({m['diff']:.1f} điểm)</span></p>
                                        <p><strong>Xác suất:</strong> {m['prob']}</p>
                                        <p><strong>Chỉ tiêu:</strong> {m['chi_tieu']}</p>
                                        <p style="color: #dc3545; font-style: italic;">💡 Cần cải thiện thêm {abs(m['diff']):.1f} điểm</p>
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        st.markdown("---")
                
                # Tổng kết
                if total_suitable_all > 0:
                    st.balloons()
                    st.success(f"🎉 **Tổng kết:** Bạn có khả năng trúng tuyển {total_suitable_all}/{total_majors_all} ngành tại {len(all_schools)} trường!")
                else:
                    st.info("💪 Hãy cố gắng thêm để đạt được điểm cao hơn!")

# ==================== TAB 3: SO SÁNH TRƯỜNG ====================
with tab3:
    if not PREDICTION_AVAILABLE:
        st.error("⚠️ Module dự đoán chưa được cài đặt.")
    else:
        st.markdown("""
            <div class="header-container">
                <div class="header-title">
                    <span style="font-size: 2.5rem;">⚖️</span>
                    So sánh Trường
                </div>
                <div class="header-subtitle">
                    So sánh điểm chuẩn giữa các trường trong khu vực
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        st.subheader("🔍 Chọn các trường để so sánh")
        schools = get_all_schools()
        selected_schools = st.multiselect("Chọn tối đa 3 trường", schools, max_selections=3, key="compare_schools")
        
        if len(selected_schools) >= 2 and st.button("⚡ So sánh ngay", type="primary", use_container_width=True):
            comparison_data = []
            
            for school in selected_schools:
                predictor = get_predictor_for_school(school)
                if predictor:
                    predictions = predictor.predict_all_majors(2025)
                    avg_score_2024 = get_school_dataframe(school)["2024"].mean()
                    avg_score_2025 = predictions["Điểm dự đoán 2025"].mean()
                    
                    comparison_data.append({
                        "Trường": school,
                        "Điểm TB 2024": f"{avg_score_2024:.2f}",
                        "Điểm TB dự đoán 2025": f"{avg_score_2025:.2f}",
                        "Số ngành": len(predictions)
                    })
            
            if comparison_data:
                st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)
                
                # Biểu đồ so sánh
                if PLOTLY_AVAILABLE and len(selected_schools) > 0:
                    fig = go.Figure()
                    
                    for school in selected_schools:
                        df = get_school_dataframe(school)
                        if df is not None:
                            years = ["2020", "2021", "2022", "2023", "2024"]
                            avg_scores = [df[year].mean() for year in years]
                            
                            fig.add_trace(go.Bar(
                                name=school,
                                x=years,
                                y=avg_scores,
                                text=[f"{score:.1f}" for score in avg_scores],
                                textposition='auto',
                            ))
                    
                    fig.update_layout(
                        title="So sánh điểm chuẩn trung bình qua các năm",
                        xaxis_title="Năm",
                        yaxis_title="Điểm chuẩn trung bình",
                        barmode='group',
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)

# ==================== SIDEBAR ====================
with st.sidebar:
    # Logo và tiêu đề
    st.markdown("""
        <div style="text-align: center; padding: 1rem 0; margin-bottom: 1.5rem;">
            <h2 style="margin: 0; color: #1e40af; font-weight: 700;">🎓 Tư vấn Tuyển sinh</h2>
            <p style="margin: 0.5rem 0 0 0; color: #64748b; font-size: 0.9rem;">Hệ thống AI thông minh</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Bảng điều khiển
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### 🎛️ Bảng điều khiển")
    
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("✨ Chat mới", use_container_width=True, type="primary"):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()
    with col_btn2:
        if st.button("💾 Lưu chat", use_container_width=True):
            if st.session_state.messages:
                chat_history = "\n\n".join(
                    [f"{msg['role'].upper()}: {msg['content']}" for msg in st.session_state.messages])
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                file_name = f"chat_history_{timestamp}.txt"
                st.download_button(
                    label="📥 Tải xuống",
                    data=chat_history,
                    file_name=file_name,
                    mime="text/plain",
                    use_container_width=True
                )
            else:
                st.toast("⚠️ Chưa có tin nhắn để lưu", icon="⚠️")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Thông tin học sinh
    if st.session_state.student_profile["name"]:
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown("### 👤 Hồ sơ của bạn")
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 1rem; border-radius: 0.5rem; color: white; margin-bottom: 1rem;">
            <div style="font-size: 1.1rem; font-weight: 600; margin-bottom: 0.5rem;">
                {st.session_state.student_profile['name']}
            </div>
            <div style="display: flex; justify-content: space-between; margin-top: 0.5rem;">
                <div>
                    <div style="font-size: 0.8rem; opacity: 0.9;">Điểm số</div>
                    <div style="font-size: 1.5rem; font-weight: 700;">{st.session_state.student_profile['score']}</div>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 0.8rem; opacity: 0.9;">{st.session_state.student_profile['area']}</div>
                    <div style="font-size: 0.9rem; font-weight: 600;">{st.session_state.student_profile['priority']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("---")
    
    # Thống kê hệ thống
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### 📊 Thống kê")
    
    col_stat1, col_stat2 = st.columns(2)
    with col_stat1:
        st.metric("💬 Tin nhắn", len(st.session_state.messages))
    with col_stat2:
        st.metric("🕒 Thời gian", datetime.now().strftime('%H:%M'))
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Thông tin phiên
    with st.expander("ℹ️ Thông tin hệ thống", expanded=False):
        st.caption(f"**ID phiên:** `{st.session_state.thread_id[:12]}...`")
        st.caption(f"**Powered by:** Gemini AI 2.5 Flash")
        st.caption(f"**Version:** 2.0.0")
        st.caption(f"**RAG:** ChromaDB + FAISS")
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; padding: 1rem; color: #64748b; font-size: 0.8rem;">
            <p style="margin: 0;">Made with ❤️ by AI Team</p>
            <p style="margin: 0.3rem 0 0 0;">© 2025 All rights reserved</p>
        </div>
    """, unsafe_allow_html=True)

# ==================== TAB 4: AI ĐỌC HỌC BẠ ====================
with tab4:
    st.markdown("""
        <div class="header-container">
            <div class="header-title">
                <span style="font-size: 2.5rem;">🎯</span>
                AI Đọc Học bạ & Tư vấn Ngành
            </div>
            <div class="header-subtitle">
                Upload ảnh học bạ → AI tự động đọc điểm → Tư vấn ngành phù hợp
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    try:
        from ocr_analyzer import extract_transcript_info, analyze_and_recommend_majors, calculate_best_combinations
        from PIL import Image
        
        st.subheader("📤 Upload ảnh học bạ của bạn")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            uploaded_file = st.file_uploader(
                "Chọn ảnh học bạ (JPG, PNG, JPEG)",
                type=["jpg", "jpeg", "png"],
                help="Hỗ trợ ảnh chụp hoặc scan học bạ THPT. AI sẽ tự động đọc điểm số."
            )
        
        with col2:
            st.info("""
            **💡 Lưu ý:**
            - Ảnh rõ nét, không bị mờ
            - Đủ ánh sáng
            - Có thể thấy điểm số các môn
            - Định dạng: JPG, PNG
            """)
        
        if uploaded_file is not None:
            # Hiển thị ảnh
            image = Image.open(uploaded_file)
            st.image(image, caption="Ảnh học bạ của bạn", use_container_width=True)
            
            # Button phân tích
            if st.button("🚀 Phân tích học bạ & Tư vấn ngành", type="primary", use_container_width=True):
                with st.spinner("🤖 AI đang đọc học bạ và phân tích..."):
                    # Bước 1: OCR - Trích xuất thông tin
                    st.info("📖 Bước 1/3: Đang đọc và trích xuất thông tin từ học bạ...")
                    transcript_data = extract_transcript_info(image)
                    
                    if "error" in transcript_data:
                        st.error(f"❌ {transcript_data['message']}")
                        st.error(f"Chi tiết lỗi: {transcript_data['error']}")
                    else:
                        # Hiển thị thông tin đã trích xuất
                        st.success("✅ Đọc học bạ thành công!")
                        
                        st.markdown("---")
                        st.subheader("📋 Thông tin đã trích xuất")
                        
                        # Thông tin cá nhân
                        student_info = transcript_data.get("student_info", {})
                        col_info1, col_info2, col_info3 = st.columns(3)
                        with col_info1:
                            st.metric("👤 Họ tên", student_info.get("name", "N/A"))
                        with col_info2:
                            st.metric("🏫 Trường", student_info.get("school", "N/A"))
                        with col_info3:
                            st.metric("📚 Lớp", student_info.get("class", "N/A"))
                        
                        # Điểm số các môn
                        st.markdown("#### 📊 Điểm số các môn học")
                        scores = transcript_data.get("scores", {})
                        
                        col_s1, col_s2, col_s3 = st.columns(3)
                        with col_s1:
                            st.metric("📐 Toán", f"{scores.get('toan', 0):.1f}")
                            st.metric("📖 Văn", f"{scores.get('van', 0):.1f}")
                            st.metric("🌍 Tiếng Anh", f"{scores.get('anh', 0):.1f}")
                        with col_s2:
                            st.metric("⚛️ Vật Lý", f"{scores.get('ly', 0):.1f}")
                            st.metric("🧪 Hóa Học", f"{scores.get('hoa', 0):.1f}")
                            st.metric("🧬 Sinh Học", f"{scores.get('sinh', 0):.1f}")
                        with col_s3:
                            st.metric("📜 Lịch Sử", f"{scores.get('su', 0):.1f}")
                            st.metric("🗺️ Địa Lý", f"{scores.get('dia', 0):.1f}")
                            st.metric("⚖️ GDCD", f"{scores.get('gdcd', 0):.1f}")
                        
                        # Tổ hợp môn phù hợp
                        st.markdown("---")
                        st.markdown("#### 🎯 Top tổ hợp môn phù hợp")
                        combinations = transcript_data.get("recommended_combinations", [])
                        
                        if combinations:
                            for i, combo in enumerate(combinations[:5], 1):
                                with st.expander(f"#{i} - {combo['code']}: {combo['name']} - **{combo['total_score']:.1f} điểm**", expanded=(i==1)):
                                    st.write(f"**Các môn:** {', '.join(combo['subjects'])}")
                                    st.write(f"**Tổng điểm:** {combo['total_score']:.1f}")
                                    
                                    # Progress bar
                                    progress = min(combo['total_score'] / 30.0, 1.0)
                                    st.progress(progress)
                        
                        # Bước 2: AI Phân tích và tư vấn
                        st.markdown("---")
                        st.info("🤖 Bước 2/3: AI đang phân tích hồ sơ và tư vấn ngành học...")
                        
                        # Gọi AI analyzer
                        recommendation_result = analyze_and_recommend_majors(transcript_data, {})
                        
                        if recommendation_result["success"]:
                            st.success("✅ Phân tích hoàn tất!")
                            
                            st.markdown("---")
                            st.subheader("💡 Tư vấn ngành học từ AI")
                            
                            st.markdown(recommendation_result["recommendation"])
                            
                            # Bước 3: So sánh với điểm chuẩn
                            if PREDICTION_AVAILABLE and combinations:
                                st.markdown("---")
                                st.info("📊 Bước 3/3: Đang so sánh với điểm chuẩn các trường...")
                                
                                best_combo = combinations[0]
                                total_score = best_combo['total_score']
                                
                                st.markdown(f"**Điểm tổ hợp cao nhất:** {best_combo['code']} - {total_score:.1f} điểm")
                                
                                # Giả sử không có khu vực và ưu tiên
                                admission_score = total_score
                                
                                st.markdown("#### 🎓 Khả năng trúng tuyển các trường")
                                
                                all_schools = get_all_schools()
                                
                                for school in all_schools[:3]:  # Top 3 trường đầu tiên
                                    predictor = get_predictor_for_school(school)
                                    if predictor:
                                        predictions_df = predictor.predict_all_majors(2026)
                                        
                                        # Đếm số ngành có thể đỗ
                                        suitable = len(predictions_df[predictions_df["Điểm dự đoán 2026"] <= admission_score])
                                        total = len(predictions_df)
                                        
                                        if suitable > 0:
                                            st.success(f"✅ **{school}**: {suitable}/{total} ngành phù hợp")
                                        else:
                                            st.warning(f"⚠️ **{school}**: Chưa đạt ngưỡng")
                                
                                st.balloons()
                                st.success("🎉 Hoàn thành! Chúc bạn may mắn với kỳ thi tuyển sinh!")
                        else:
                            st.error(f"❌ Không thể tạo tư vấn: {recommendation_result.get('error', 'Unknown error')}")
        
        else:
            # Hướng dẫn sử dụng
            st.markdown("---")
            st.markdown("### 📖 Hướng dẫn sử dụng")
            
            col_guide1, col_guide2, col_guide3 = st.columns(3)
            
            with col_guide1:
                st.markdown("""
                **1️⃣ Chuẩn bị ảnh**
                - Chụp hoặc scan học bạ
                - Đảm bảo ảnh rõ nét
                - Ánh sáng đủ sáng
                """)
            
            with col_guide2:
                st.markdown("""
                **2️⃣ Upload & Phân tích**
                - Click nút "Browse files"
                - Chọn ảnh học bạ
                - Nhấn "Phân tích học bạ"
                """)
            
            with col_guide3:
                st.markdown("""
                **3️⃣ Nhận tư vấn**
                - Xem điểm số trích xuất
                - Đọc tư vấn từ AI
                - So sánh điểm chuẩn
                """)
            
            st.info("💡 **Công nghệ:** Sử dụng Gemini Vision AI để đọc và phân tích học bạ tự động")
    
    except ImportError as e:
        st.error(f"⚠️ Module OCR chưa được cài đặt: {str(e)}")
        st.info("Để sử dụng tính năng này, cần cài đặt: `pip install Pillow`")
