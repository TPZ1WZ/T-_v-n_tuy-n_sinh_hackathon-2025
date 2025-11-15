"""
Dữ liệu điểm chuẩn lịch sử của các trường đại học
Nguồn: data_diem_chuan.csv (dữ liệu chính thức từ Bộ GD&ĐT)
"""

import pandas as pd
import os

# Đường dẫn đến file CSV dữ liệu thực
CSV_PATH = os.path.join(os.path.dirname(__file__), "data_diem_chuan.csv")

def load_real_data():
    """Load dữ liệu thực từ CSV"""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Không tìm thấy file {CSV_PATH}")
    
    df = pd.read_csv(CSV_PATH, encoding='utf-8')
    return df

def get_schools_from_csv():
    """Lấy danh sách các trường từ CSV"""
    df = load_real_data()
    return sorted(df['truong'].unique().tolist())

# Hệ số ưu tiên khu vực
PRIORITY_AREA = {
    "Khu vực 1": 0.0,
    "Khu vực 2": 0.25,
    "Khu vực 2-NT": 0.5,
    "Khu vực 3": 0.5
}

# Hệ số ưu tiên đối tượng
PRIORITY_OBJECT = {
    "Không": 0.0,
    "Đối tượng 01": 2.0,
    "Đối tượng 02": 1.5,
    "Đối tượng 03": 1.0,
    "Đối tượng 04": 1.0,
    "Đối tượng 05": 0.5,
    "Đối tượng 06": 0.5,
    "Đối tượng 07": 0.5
}

def get_school_dataframe(school_name, to_hop=None):
    """
    Trả về DataFrame điểm chuẩn của trường cụ thể theo tổ hợp
    
    Args:
        school_name: Tên trường
        to_hop: Tổ hợp môn (A00, A01, C00, D01...) - Nếu None sẽ lấy điểm cao nhất
    
    Returns:
        DataFrame với columns ['Ngành', '2020', '2021', '2022', '2023', '2024', '2025', 'Chỉ tiêu 2024', 'Chỉ tiêu 2025']
    """
    df = load_real_data()
    
    # Filter by school
    school_df = df[df['truong'] == school_name].copy()
    
    if school_df.empty:
        return None
    
    # Group by ngành và pivot để có format cần thiết
    result_data = []
    
    for nganh in school_df['nganh'].unique():
        nganh_df = school_df[school_df['nganh'] == nganh]
        
        # Nếu có nhiều tổ hợp, lấy tổ hợp có điểm cao nhất (phổ biến nhất)
        if to_hop:
            nganh_df = nganh_df[nganh_df['to_hop'] == to_hop]
        else:
            # Lấy tổ hợp phổ biến nhất (có nhiều năm nhất)
            to_hop_counts = nganh_df['to_hop'].value_counts()
            main_to_hop = to_hop_counts.index[0]
            nganh_df = nganh_df[nganh_df['to_hop'] == main_to_hop]
        
        if nganh_df.empty:
            continue
        
        # Tạo row cho ngành này
        row = {'Ngành': nganh}
        
        # Lấy điểm chuẩn theo năm
        for year in [2020, 2021, 2022, 2023, 2024, 2025]:
            year_data = nganh_df[nganh_df['nam'] == year]
            if not year_data.empty:
                row[str(year)] = year_data['diem_chuan'].values[0]
            else:
                row[str(year)] = None
        
        # Lấy chỉ tiêu
        chi_tieu_2024 = nganh_df[nganh_df['nam'] == 2024]['chi_tieu'].values
        chi_tieu_2025 = nganh_df[nganh_df['nam'] == 2025]['chi_tieu'].values
        
        row['Chỉ tiêu 2024'] = chi_tieu_2024[0] if len(chi_tieu_2024) > 0 else None
        row['Chỉ tiêu 2025'] = chi_tieu_2025[0] if len(chi_tieu_2025) > 0 else row['Chỉ tiêu 2024']
        
        result_data.append(row)
    
    if not result_data:
        return None
    
    result_df = pd.DataFrame(result_data)
    
    # Loại bỏ các năm có quá nhiều None
    year_cols = ['2020', '2021', '2022', '2023', '2024', '2025']
    for col in year_cols:
        if col in result_df.columns and result_df[col].isna().all():
            result_df = result_df.drop(columns=[col])
    
    return result_df

def get_all_schools():
    """Trả về danh sách tất cả các trường"""
    return get_schools_from_csv()

def calculate_admission_score(base_score, area="Khu vực 1", priority_obj="Không"):
    """Tính điểm xét tuyển sau khi cộng ưu tiên"""
    area_bonus = PRIORITY_AREA.get(area, 0.0)
    obj_bonus = PRIORITY_OBJECT.get(priority_obj, 0.0)
    return base_score + area_bonus + obj_bonus

def get_admission_probability(student_score, predicted_cutoff):
    """Tính xác suất trúng tuyển dựa trên điểm và điểm chuẩn dự đoán"""
    diff = student_score - predicted_cutoff
    
    if diff >= 2.0:
        return "Rất cao (>90%)", "🟢"
    elif diff >= 1.0:
        return "Cao (70-90%)", "🟢"
    elif diff >= 0.5:
        return "Trung bình (50-70%)", "🟡"
    elif diff >= 0.0:
        return "Thấp (30-50%)", "🟡"
    else:
        return "Rất thấp (<30%)", "🔴"
