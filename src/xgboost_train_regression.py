from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


DATA_PATH = Path("data/new_merged.csv")
MODEL_PATH = Path("models/xgboost_gap_regressor.json")
TARGET = "Target_Open"  # abs((Open(T+1) - Close(T)) / Close(T)), ví dụ 0.01 = 1%
FEATURES = [
    "Nikkei225", "Hangseng", "DAX", "Nasdaq_Futures", "VIN", "FPT", "VNM",
    "ASML", "TAIWAN", "QQQ", "VIX", "News_Count", "Daily_Mean_Sentiment",
]


def train():
    print(f"Đang đọc dữ liệu huấn luyện từ {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    missing = [name for name in [*FEATURES, TARGET] if name not in df]
    if missing:
        raise ValueError(f"Thiếu cột trong {DATA_PATH}: {', '.join(missing)}")

    if "Date" in df:
        df["Date"] = pd.to_datetime(df["Date"], errors="raise")
        if df["Date"].isna().any() or df["Date"].duplicated().any():
            raise ValueError("Cần đúng một ngày hợp lệ cho mỗi phiên.")
        df = df.sort_values("Date", kind="stable")
    else:
        print("Không có cột Date. Giả định CSV đã xếp từ phiên cũ đến phiên mới.")

    # Căn giá thực tế theo phiên trước khi bỏ các hàng thiếu nhãn.
    # Có thể lưu Open_T1 = Open.shift(-1) ngay lúc tạo Target_Open, trước khi merge.
    if "Open_T1" in df:
        df["Open_T1"] = pd.to_numeric(df["Open_T1"], errors="raise")
    elif "Open" in df:
        df["Open_T1"] = pd.to_numeric(df["Open"], errors="raise").shift(-1)
    else:
        df["Open_T1"] = np.nan
        print("CSV cần cột Open hoặc Open_T1 của GOOGL để hiển thị giá mở cửa thực tế.")
    if "Close" not in df:
        df["Close"] = np.nan
        print("CSV cần cột Close của GOOGL (USD/cổ phiếu) để quy đổi gap sang USD.")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise")
    if (df[TARGET] < 0).any():
        raise ValueError("Target_Open được định nghĩa bằng abs() nên phải không âm.")
    # Một số file còn giữ phiên cuối khi chưa có giá mở cửa kế tiếp.
    df = df.dropna(subset=[TARGET])
    X = df[FEATURES].apply(pd.to_numeric, errors="raise")
    y = df[TARGET]
    train_end = int(len(df) * 0.70)
    val_end = train_end + int(len(df) * 0.15)
    if val_end <= train_end or len(df) - val_end < 2:
        raise ValueError("Cần đủ dữ liệu cho tập validation và ít nhất hai phiên test.")

    X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
    y_train, y_val, y_test = y.iloc[:train_end], y.iloc[train_end:val_end], y.iloc[val_end:]
    print(f"Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")

    print(f"Đang huấn luyện XGBoost với {len(FEATURES)} feature và nhãn {TARGET}.")
    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=50,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
    )
    # fit học các cây từ tập train và in RMSE trên tập validation mỗi 10 vòng.
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=10)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"Đã huấn luyện và lưu mô hình tại {MODEL_PATH}")

    # Dùng mô hình vừa huấn luyện để đánh giá trên các phiên test.
    pred = model.predict(X_test)

    print("\nChỉ số hồi quy trên toàn bộ tập test")
    print(f"R²   = {r2_score(y_test, pred):.4f}")
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    print(f"RMSE = {rmse:.6f} ({100 * rmse:.4f} điểm phần trăm)")
    print(f"MAE  = {mae:.6f} ({100 * mae:.4f} điểm phần trăm)")

    # Đối chiếu 20 phiên test đầu tiên bằng % và USD/cổ phiếu.
    test = df.iloc[val_end:]
    preview = test.head(20)
    actual = y_test.iloc[:len(preview)]
    predicted = pd.Series(pred[:len(preview)], index=preview.index)
    close = pd.to_numeric(preview["Close"], errors="raise")
    close = close.where(np.isfinite(close) & (close > 0))
    actual_usd = close * actual
    predicted_usd = close * predicted
    scenario_gap = predicted_usd.where(predicted >= 0)
    # Nếu CSV đã lọc bớt ngày sau khi tạo nhãn, dòng kế tiếp có thể sai phiên.
    observed_open = preview["Open_T1"]
    agrees_with_target = np.isclose((observed_open - close).abs(), actual_usd, atol=0.01, rtol=1e-6)
    if (observed_open.notna() & close.notna() & ~agrees_with_target).any():
        print("Một số giá mở cửa lệch với nhãn quá 0,01 USD. Bảng để trống giá mở "
              "của các phiên đó. Hãy giữ cột Open_T1 từ lúc tạo nhãn trước khi ghép dữ liệu.")
    observed_open = observed_open.where(agrees_with_target | close.isna())

    comparison = pd.DataFrame({
        "Gap thực tế (%)": 100 * actual,
        "Gap dự đoán (%)": 100 * predicted,
        "Sai số (điểm %)": 100 * (predicted - actual),
        "Đóng T ($)": close,
        "Mở T+1 thực tế ($)": observed_open,
        "Gap thực tế ($)": actual_usd,
        "Gap dự đoán ($)": predicted_usd,
        "Sai số gap ($)": predicted_usd - actual_usd,
        "Mở nếu tăng ($)": close + scenario_gap,
        "Mở nếu giảm ($)": close - scenario_gap,
    })
    if "Date" in preview:
        comparison.insert(0, "Ngày T", preview["Date"].dt.strftime("%Y-%m-%d"))
    else:
        comparison.insert(0, "Dòng dữ liệu (từ 1)", preview.index + 1)

    print(f"\n{len(preview)} phiên đầu tiên của tập test. Sai số gap = dự đoán − thực tế.")
    print("Gap là độ lớn. Hai cột cuối là giá mở cửa T+1 theo từng hướng (USD/cổ phiếu).")
    if (predicted < 0).any():
        print("Dự báo gap âm vẫn được tính vào sai số. Hai ô giá theo hướng của phiên đó để trống.")
    print(comparison.to_string(index=False, na_rep="—", float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    train()
