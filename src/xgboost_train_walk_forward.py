import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
# Seed cố định
np.random.seed(42)

# ==========================================
# 1. ĐỌC DỮ LIỆU FEATURES DÀNH RIÊNG CHO XGBOOST
# ==========================================
print("1. Đang tải dữ liệu từ file features_xgb.csv...")
df_xgb = pd.read_csv('data/new_merged.csv')
# xgb_features = [
#     'Nikkei225',
#     'DAX',
#     'Nasdaq_Futures',
#     'Hangseng', 'TAIEX', 'KOSPI', 'KOSDAQ', 'Es_Fututres'
# ]
xgb_features = [
    'Nikkei225', 'Hangseng', 'DAX', 'Nasdaq_Futures', 'VIN', 'FPT', 'VNM', 'ASML', 'TAIWAN', 'QQQ', 'VIX', 'News_Count', 'Daily_Mean_Sentiment']

X = df_xgb[xgb_features]
y = df_xgb['Target_Class']

print(f"Tổng số mẫu dữ liệu: {len(df_xgb)}")
print(f"Số lượng Features sử dụng ({len(xgb_features)}): {xgb_features}")

# ==========================================
# 2. CHIA TẬP TRAIN / VAL / TEST THEO WALK-FORWARD VALIDATION
#    4 FOLD - KHÔNG GAP - LIÊN TIẾP
# ==========================================
n = len(df_xgb)

# --- CẤU HÌNH WALK-FORWARD: 4 FOLD, KHÔNG GAP ---
N_FOLDS    = 4
TRAIN_SIZE = int(n * 0.40)   # 40% train
VAL_SIZE   = int(n * 0.10)   # 10% val
TEST_SIZE  = int(n * 0.10)   # 10% test
GAP1_SIZE  = 0               # KHÔNG bỏ đoạn giữa train và val
GAP2_SIZE  = 0               # KHÔNG bỏ đoạn giữa val và test
STEP_SIZE  = TEST_SIZE       # trượt đúng bằng độ dài test

FOLD_SIZE = TRAIN_SIZE + GAP1_SIZE + VAL_SIZE + GAP2_SIZE + TEST_SIZE

folds = []
start = 0
while len(folds) < N_FOLDS and start + FOLD_SIZE <= n:
    train_start = start
    train_end   = train_start + TRAIN_SIZE
    gap1_end    = train_end + GAP1_SIZE
    val_end     = gap1_end + VAL_SIZE
    gap2_end    = val_end + GAP2_SIZE
    test_end    = gap2_end + TEST_SIZE
    folds.append((train_start, train_end, gap1_end, val_end, gap2_end, test_end))
    start += STEP_SIZE

print(f"\nSố fold Walk-Forward: {len(folds)}")
print(f"Cấu hình: Train={TRAIN_SIZE} | Val={VAL_SIZE} | Test={TEST_SIZE} | Gap=0 | Step={STEP_SIZE}")

# ==========================================
# 5. THIẾT LẬP NGƯỠNG TIN CẬY (TÙY CHỈNH TẠI ĐÂY)
# ==========================================
UP_THRESHOLD = 0.55
DOWN_THRESHOLD = 0.45

# ==========================================
# 3 & 6 & 7. HUẤN LUYỆN + ĐÁNH GIÁ TỪNG FOLD
# ==========================================
all_y_test = []
all_y_probs = []

for fold_idx, (ts, te, g1e, ve, g2e, tse) in enumerate(folds, start=1):
    print("\n" + "#" * 65)
    print(f"########## FOLD {fold_idx}/{len(folds)} ##########")
    print(f"Train [{ts}:{te}] | Val [{g1e}:{ve}] | Test [{g2e}:{tse}]")
    print("#" * 65)

    X_train, y_train = X.iloc[ts:te], y.iloc[ts:te]
    X_val,   y_val   = X.iloc[g1e:ve], y.iloc[g1e:ve]
    X_test,  y_test  = X.iloc[g2e:tse], y.iloc[g2e:tse]

    ratio = sum(y_train == 0) / sum(y_train == 1) if sum(y_train == 1) > 0 else 1.0

    model = xgb.XGBClassifier(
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

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    if fold_idx == len(folds):
        model.save_model("models/xgboost_model.json")
        print("-> Đã xuất: xgboost_model.json (fold cuối)")

    # ---- LẤY XÁC SUẤT VÀ ÁP DỤNG BỘ LỌC NGƯỠNG ----
    y_probs = model.predict_proba(X_test)[:, 1]

    y_pred_action = np.full(len(y_probs), -1)
    y_pred_action[y_probs >= UP_THRESHOLD] = 1
    y_pred_action[y_probs <= DOWN_THRESHOLD] = 0

    # ---- ĐÁNH GIÁ CHỈ SỐ BỘ LỌC TẦNG 1 ----
    traded_mask = (y_pred_action != -1)

    total_sessions = len(y_test)
    traded_sessions = np.sum(traded_mask)
    skipped_sessions = total_sessions - traded_sessions

    print("\n" + "=" * 65)
    print(f"=== BÁO CÁO MÔ HÌNH XGBOOST CLASSIFIER (NGƯỠNG TIN CẬY) - FOLD {fold_idx} ===")
    print("=" * 65)
    print(f"Ngưỡng kích hoạt MUA (Up)   : >= {UP_THRESHOLD*100:.1f}%")
    print(f"Ngưỡng kích hoạt BÁN (Down) : <= {DOWN_THRESHOLD*100:.1f}%")
    print("-" * 65)
    print(f"Tổng số ngày tập Test        : {total_sessions} phiên")
    print(f"Số ngày KÍCH HOẠT VÀO LỆNH   : {traded_sessions} phiên ({traded_sessions/total_sessions*100:.1f}%)")
    print(f"Số ngày ĐỨNG NGOÀI (Lọc nhiễu): {skipped_sessions} phiên ({skipped_sessions/total_sessions*100:.1f}%)")

    y_test_traded = y_test[traded_mask]
    y_pred_traded = y_pred_action[traded_mask]

    if traded_sessions > 0:
        print("\n" + "-" * 65)
        print("=== CLASSIFICATION REPORT (CÁC LỆNH ĐƯỢC CHẤP NHẬN VÀO) ===")
        print(classification_report(y_test_traded, y_pred_traded, target_names=['Gap Down (Bán)', 'Gap Up (Mua)']))

        cm = confusion_matrix(y_test_traded, y_pred_traded)
        print("-" * 65)
        print("=== CONFUSION MATRIX (MA TRẬN NHẦM LẪN) ===")
        print(f"Đoán Down Đúng (True Down) : {cm[0, 0]} phiên")
        print(f"Đoán Down Sai  (False Down): {cm[0, 1]} phiên (Thực tế là Up)")
        print(f"Đoán Up Sai    (False Up)  : {cm[1, 0]} phiên (Thực tế là Down)")
        print(f"Đoán Up Đúng   (True Up)   : {cm[1, 1]} phiên")
    else:
        print("\n[CẢNH BÁO] Không có phiên nào vượt qua ngưỡng tin cậy!")

    if len(np.unique(y_test)) > 1:
        auc = roc_auc_score(y_test, y_probs)
        print(f"\nROC-AUC Score (Toàn bộ tập Test): {auc:.4f}")
    else:
        print("\n[ROC-AUC] Không tính được (tập Test chỉ có 1 lớp).")
    print("=" * 65)

    all_y_test.extend(y_test.tolist())
    all_y_probs.extend(y_probs.tolist())

# ==========================================
# 7b. ĐÁNH GIÁ TỔNG THỂ GỘP TẤT CẢ CÁC FOLD (BONUS)
# ==========================================
y_test_all = np.array(all_y_test)
y_probs_all = np.array(all_y_probs)

y_pred_all = np.full(len(y_probs_all), -1)
y_pred_all[y_probs_all >= UP_THRESHOLD] = 1
y_pred_all[y_probs_all <= DOWN_THRESHOLD] = 0

traded_mask_all = (y_pred_all != -1)
total_all = len(y_test_all)
traded_all = np.sum(traded_mask_all)
skipped_all = total_all - traded_all

print("\n" + "*" * 65)
print("=== TỔNG THỂ GỘP TẤT CẢ CÁC FOLD (WALK-FORWARD) ===")
print("*" * 65)
print(f"Tổng số ngày tập Test        : {total_all} phiên")
print(f"Số ngày KÍCH HOẠT VÀO LỆNH   : {traded_all} phiên ({traded_all/total_all*100:.1f}%)")
print(f"Số ngày ĐỨNG NGOÀI (Lọc nhiễu): {skipped_all} phiên ({skipped_all/total_all*100:.1f}%)")

if traded_all > 0:
    print("\n" + "-" * 65)
    print("=== CLASSIFICATION REPORT (GỘP TẤT CẢ FOLD) ===")
    print(classification_report(y_test_all[traded_mask_all], y_pred_all[traded_mask_all],
                                target_names=['Gap Down (Bán)', 'Gap Up (Mua)']))

    cm = confusion_matrix(y_test_all[traded_mask_all], y_pred_all[traded_mask_all])
    print("-" * 65)
    print("=== CONFUSION MATRIX (GỘP TẤT CẢ FOLD) ===")
    print(f"Đoán Down Đúng (True Down) : {cm[0, 0]} phiên")
    print(f"Đoán Down Sai  (False Down): {cm[0, 1]} phiên (Thực tế là Up)")
    print(f"Đoán Up Sai    (False Up)  : {cm[1, 0]} phiên (Thực tế là Down)")
    print(f"Đoán Up Đúng   (True Up)   : {cm[1, 1]} phiên")

if len(np.unique(y_test_all)) > 1:
    auc_all = roc_auc_score(y_test_all, y_probs_all)
    print(f"\nROC-AUC Score (Gộp tất cả fold): {auc_all:.4f}")
print("*" * 65)