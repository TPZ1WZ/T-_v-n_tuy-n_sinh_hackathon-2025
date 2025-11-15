"""
Module dự đoán điểm chuẩn sử dụng Machine Learning
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')

class AdmissionScorePredictor:
    def __init__(self, historical_data_df):
        """
        Khởi tạo predictor với dữ liệu lịch sử
        
        Args:
            historical_data_df: DataFrame với columns ['Ngành', '2020', '2021', '2022', '2023', '2024']
        """
        self.df = historical_data_df
        self.models = {}
        self.train_models()
    
    def train_models(self):
        """Train Linear Regression model cho từng ngành"""
        # Lấy danh sách năm có dữ liệu
        year_cols = [col for col in self.df.columns if col.isdigit()]
        years = sorted([int(y) for y in year_cols])
        
        if len(years) < 2:
            raise ValueError("Cần ít nhất 2 năm dữ liệu để train model")
        
        X = np.array(years).reshape(-1, 1)
        
        for idx, row in self.df.iterrows():
            major = row['Ngành']
            scores = []
            
            for year in years:
                val = row.get(str(year))
                if pd.notna(val):
                    scores.append(val)
                else:
                    # Nếu thiếu data năm nào thì bỏ qua ngành này
                    continue
            
            if len(scores) != len(years):
                print(f"⚠️ Ngành {major} thiếu dữ liệu một số năm, bỏ qua")
                continue
            
            y = np.array(scores)
            
            # Linear Regression
            model = LinearRegression()
            model.fit(X, y)
            
            self.models[major] = model
    
    def predict(self, major, year=2026):
        """
        Dự đoán điểm chuẩn cho ngành và năm cụ thể
        
        Args:
            major: Tên ngành học
            year: Năm dự đoán (mặc định 2026)
        
        Returns:
            predicted_score: Điểm chuẩn dự đoán
            confidence: Độ tin cậy (dựa trên R² score)
        """
        if major not in self.models:
            return None, None
        
        model = self.models[major]
        X_pred = np.array([[year]])
        predicted_score = model.predict(X_pred)[0]
        
        # Tính R² score để đánh giá độ tin cậy
        year_cols = [col for col in self.df.columns if col.isdigit()]
        years = sorted([int(y) for y in year_cols])
        X_train = np.array(years).reshape(-1, 1)
        
        row = self.df[self.df['Ngành'] == major].iloc[0]
        y_train = np.array([row[str(year)] for year in years if pd.notna(row.get(str(year)))])
        
        r2_score = model.score(X_train, y_train)
        
        # Làm tròn đến 0.5
        predicted_score = round(predicted_score * 2) / 2
        
        return predicted_score, r2_score
    
    def predict_all_majors(self, year=2026):
        """Dự đoán điểm chuẩn cho tất cả các ngành"""
        predictions = []
        
        # Lấy danh sách năm có dữ liệu
        year_cols = [col for col in self.df.columns if col.isdigit()]
        available_years = sorted([int(y) for y in year_cols])
        last_year = available_years[-1] if available_years else 2024
        
        for major in self.models.keys():
            score, confidence = self.predict(major, year)
            
            # Lấy thông tin chỉ tiêu nếu có
            row = self.df[self.df['Ngành'] == major].iloc[0]
            quota_last = row.get(f'Chỉ tiêu {last_year}', None)
            quota_next = row.get(f'Chỉ tiêu {last_year + 1}', quota_last)
            
            # Tính tốc độ tăng trưởng từ dữ liệu có sẵn
            scores_history = []
            for y in available_years:
                val = row.get(str(y))
                if pd.notna(val):
                    scores_history.append(val)
            
            avg_growth = np.mean(np.diff(scores_history)) if len(scores_history) > 1 else 0
            
            predictions.append({
                'Ngành': major,
                f'Điểm chuẩn {last_year}': row.get(str(last_year), None),
                f'Điểm dự đoán {year}': score,
                'Độ tin cậy': f"{confidence:.1%}",
                'Tốc độ tăng': f"+{avg_growth:.2f}/năm" if avg_growth >= 0 else f"{avg_growth:.2f}/năm",
                f'Chỉ tiêu {last_year}': quota_last,
                f'Chỉ tiêu {last_year + 1}': quota_next
            })
        
        return pd.DataFrame(predictions)
    
    def get_trend_analysis(self, major):
        """Phân tích xu hướng điểm chuẩn của ngành"""
        if major not in self.models:
            return None
        
        row = self.df[self.df['Ngành'] == major].iloc[0]
        years = [2020, 2021, 2022, 2023, 2024]
        scores = [row[str(year)] for year in years]
        
        # Tính các chỉ số
        total_change = scores[-1] - scores[0]
        avg_annual_growth = total_change / (len(years) - 1)
        max_score = max(scores)
        min_score = min(scores)
        volatility = np.std(scores)
        
        # Phân loại xu hướng
        if avg_annual_growth > 0.5:
            trend = "Tăng mạnh 📈"
        elif avg_annual_growth > 0.2:
            trend = "Tăng nhẹ 📊"
        elif avg_annual_growth > -0.2:
            trend = "Ổn định ➡️"
        else:
            trend = "Giảm 📉"
        
        return {
            'major': major,
            'trend': trend,
            'total_change': f"{total_change:+.1f}",
            'avg_annual_growth': f"{avg_annual_growth:+.2f}",
            'min_score': min_score,
            'max_score': max_score,
            'volatility': f"{volatility:.2f}",
            'years': years,
            'scores': scores
        }

def get_predictor_for_school(school_name):
    """
    Factory function để tạo predictor cho trường cụ thể
    
    Args:
        school_name: Tên trường
    
    Returns:
        AdmissionScorePredictor instance hoặc None
    """
    from admission_score_data import get_school_dataframe
    
    df = get_school_dataframe(school_name)
    if df is not None:
        return AdmissionScorePredictor(df)
    return None
