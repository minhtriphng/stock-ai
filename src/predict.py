from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

# Dùng cùng ngưỡng với src/xgboost_classifier.py
UP_THRESHOLD = 0.55
DOWN_THRESHOLD = 0.45
MODEL_DIR = Path(__file__).resolve().parent.parent / 'models'


def trading_signal(up_probability):
    if up_probability >= UP_THRESHOLD:
        return 'Gap Up (Mua)'
    if up_probability <= DOWN_THRESHOLD:
        return 'Gap Down (Bán)'
    return 'Đứng ngoài'


def calculate_open_price(close, up_probability, gap_size):
    # Hàm này chỉ nhận các phiên đã có tín hiệu Mua hoặc Bán.
    direction = np.where(up_probability >= UP_THRESHOLD, 1, -1)
    return close * (1 + direction * np.maximum(gap_size, 0.0))


def predict_next_session(features, close):
    # ==========================================
    # 1. ĐỌC HAI MODEL VÀ CHUẨN BỊ FEATURES CỦA MỘT PHIÊN
    # ==========================================
    classifier = xgb.XGBClassifier()
    classifier.load_model(MODEL_DIR / 'xgboost_model.json')

    # Lấy đúng thứ tự cột đã lưu khi train từng model.
    X = pd.DataFrame([features])
    X_classifier = X[classifier.get_booster().feature_names]

    # ==========================================
    # 2. DỰ ĐOÁN HƯỚNG VÀ BIÊN ĐỘ GAP PHIÊN TIẾP THEO
    # ==========================================
    up_probability = float(classifier.predict_proba(X_classifier)[0, 1])
    signal = trading_signal(up_probability)
    gap_size = None
    predicted_open = None
    if signal != 'Đứng ngoài':
        regressor = xgb.XGBRegressor()
        regressor.load_model(MODEL_DIR / 'xgboost_regressor.json')
        X_regressor = X[regressor.get_booster().feature_names]
        gap_size = max(0.0, float(regressor.predict(X_regressor)[0]))
        predicted_open = float(calculate_open_price(close, up_probability, gap_size))

    return {
        'up_probability': up_probability,
        'signal': signal,
        'gap_size': gap_size,
        'predicted_open': predicted_open
    }


# ==========================================
# 3. CHẠY THỬ VỚI FEATURES MẪU CỦA MỘT PHIÊN
# ==========================================
if __name__ == '__main__':
    features = {
        'Nikkei225': 0.0012,
        'Hangseng': -0.0004,
        'DAX': 0.0183,
        'Nasdaq_Futures': -0.0012,
        'VIN': -0.0492,
        'FPT': -0.0241,
        'VNM': 0.0057,
        'ASML': 0.0472,
        'TAIWAN': -0.0023,
        'QQQ': 0.0273,
        'VIX': 0.0046,
        'News_Count': 2,
        'Daily_Mean_Sentiment': 0.15
    }

    close = 202.67
    result = predict_next_session(features, close)
    print("=== DỰ ĐOÁN GAP PHIÊN TIẾP THEO ===")
    print(f"Xác suất Gap Up : {result['up_probability']:.2%}")
    print(f"Tín hiệu        : {result['signal']}")
    print(f"Close hôm nay   : {close:.2f} USD/cổ phiếu")
    if result['predicted_open'] is not None:
        print(f"Biên độ gap     : {result['gap_size']:.2%} so với giá đóng cửa phiên hiện tại")
        print(f"Open dự đoán    : {result['predicted_open']:.2f} USD/cổ phiếu")
    else:
        print("Bỏ qua dự đoán biên độ và giá mở cửa phiên tiếp theo.")
