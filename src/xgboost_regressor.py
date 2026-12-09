import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from predict import calculate_open_price, trading_signal

# Seed cố định
np.random.seed(42)

# ==========================================
# 1. ĐỌC FEATURES VÀ NHÃN BIÊN ĐỘ GAP
# ==========================================
print("1. Đang tải dữ liệu từ file new_merged.csv...")
df_xgb = pd.read_csv('data/new_merged.csv', parse_dates=['Date'])
df_xgb = df_xgb.sort_values('Date').reset_index(drop=True)

# src/features.py đã tính Target_Open trước khi xuất dữ liệu:
# ((df['Open'].shift(-1) - df['Close']) / df['Close']).abs()
df_xgb = df_xgb.dropna(subset=['Target_Open'])
xgb_features = [
    'Nikkei225', 'Hangseng', 'DAX', 'Nasdaq_Futures', 'VIN', 'FPT', 'VNM',
    'ASML', 'TAIWAN', 'QQQ', 'VIX', 'News_Count', 'Daily_Mean_Sentiment'
]
X = df_xgb[xgb_features]
y = df_xgb['Target_Open']
close = df_xgb['Close']
y_class = df_xgb['Target_Class']

# Khôi phục Open thực tế từ hai nhãn do features.py tạo trước khi cắt dòng cuối.
# Hướng thực tế chỉ dùng để tạo giá đối chiếu và làm nhãn train classifier.
actual_direction = np.where(y_class == 1, 1, -1)
actual_open = close * (1 + actual_direction * y)
print(f"Tổng số phiên có nhãn: {len(df_xgb)}")

# ==========================================
# 2. GIỮ RIÊNG 15% CUỐI CHO TEST, CHIA TRAIN / VAL THEO EXPANDING WINDOW
# ==========================================
N_SPLITS = 5
GAP_SESSIONS = 25

test_start = int(len(df_xgb) * 0.85)
train_val_end = test_start - GAP_SESSIONS

X_train_val = X.iloc[:train_val_end]
y_train_val = y.iloc[:train_val_end]
X_test = X.iloc[test_start:]

tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP_SESSIONS)
print(f"Tập Test: {len(X_test)} phiên | Đệm trước Test: {GAP_SESSIONS} phiên")

# ==========================================
# 3. KHỞI TẠO MODEL VÀ TÍNH CÁC CHỈ SỐ
# ==========================================
def create_model():
    return xgb.XGBRegressor(
        objective='reg:squarederror',
        eval_metric='rmse',
        n_estimators=50,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )


def train_fold_classifier(X_train, y_class_train):
    # Dùng cùng cấu hình với xgboost_classifier.py, chỉ học trên Train của fold.
    ratio = sum(y_class_train == 0) / sum(y_class_train == 1)
    classifier = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        scale_pos_weight=ratio,
        n_estimators=50,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42
    )
    classifier.fit(X_train, y_class_train, verbose=False)
    return classifier


def print_price_metrics(actual_price, predicted_price):
    mae = mean_absolute_error(actual_price, predicted_price)
    rmse = np.sqrt(mean_squared_error(actual_price, predicted_price))
    mape = mean_absolute_percentage_error(actual_price, predicted_price) * 100

    print(f"MAE  : {mae:.4f} USD/cổ phiếu")
    print(f"RMSE : {rmse:.4f} USD/cổ phiếu")
    print(f"MAPE : {mape:.4f}%")
    if len(actual_price) >= 2:
        r2 = r2_score(actual_price, predicted_price)
        print(f"R2   : {r2:.6f} (không có đơn vị)")
    else:
        print("R2   : cần ít nhất 2 phiên")


def evaluate_open_price(classifier, regressor, X_eval, close_eval, actual_open_eval):
    up_probability = pd.Series(classifier.predict_proba(X_eval)[:, 1], index=X_eval.index, dtype=float)
    signals = up_probability.map(trading_signal)
    traded = signals != 'Đứng ngoài'
    results = pd.DataFrame(index=X_eval.index)
    results['P(Up) %'] = up_probability * 100
    results['Tín hiệu'] = signals
    results['Close T'] = close_eval
    results['Gap dự đoán %'] = np.nan
    results['Open dự đoán T+1'] = np.nan
    results['Open thực tế T+1'] = actual_open_eval

    print(f"Có tín hiệu: {traded.sum()}/{len(traded)} phiên | Đứng ngoài: {(~traded).sum()} phiên")
    if not traded.any():
        return results

    gap_size = np.maximum(regressor.predict(X_eval.loc[traded]), 0.0)
    predicted_open = calculate_open_price(close_eval[traded], up_probability[traded], gap_size)
    results.loc[traded, 'Gap dự đoán %'] = gap_size * 100
    results.loc[traded, 'Open dự đoán T+1'] = predicted_open
    print("Classifier + Regressor:")
    print_price_metrics(actual_open_eval[traded], predicted_open)
    print("Baseline (Open dự đoán = Close hôm nay):")
    print_price_metrics(actual_open_eval[traded], close_eval[traded])
    return results


# ==========================================
# 4. HUẤN LUYỆN VÀ ĐÁNH GIÁ TRÊN TỪNG FOLD
# ==========================================
for fold, (train_index, val_index) in enumerate(tscv.split(X_train_val), start=1):
    X_train = X_train_val.iloc[train_index]
    y_train = y_train_val.iloc[train_index]
    X_val = X_train_val.iloc[val_index]
    y_val = y_train_val.iloc[val_index]

    model = create_model()
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    classifier = train_fold_classifier(X_train, y_class.iloc[train_index])
    print(f"\nFold {fold}: Train={len(X_train)} | Đệm={GAP_SESSIONS} | Val={len(X_val)}")
    evaluate_open_price(classifier, model, X_val, close.iloc[val_index], actual_open.iloc[val_index])

# ==========================================
# 5. HUẤN LUYỆN MODEL CUỐI, LƯU MODEL VÀ ĐÁNH GIÁ TEST
# ==========================================
model = create_model()
model.fit(X_train_val, y_train_val, verbose=False)
model.save_model("models/xgboost_regressor.json")
print("\n-> Đã xuất: models/xgboost_regressor.json")

classifier = xgb.XGBClassifier()
classifier.load_model("models/xgboost_model.json")
print("\n=== ĐÁNH GIÁ GIÁ MỞ CỬA PHIÊN TIẾP THEO TRÊN TẬP TEST ===")
test_results = evaluate_open_price(classifier, model, X_test, close.iloc[test_start:], actual_open.iloc[test_start:])
test_results.insert(0, 'Ngày T', df_xgb.loc[X_test.index, 'Date'].dt.strftime('%Y-%m-%d'))
print("\n=== 20 PHIÊN CUỐI TẬP TEST (GIÁ: USD/CỔ PHIẾU) ===")
print(test_results.tail(20).to_string(index=False, na_rep='—', float_format='{:.2f}'.format))
