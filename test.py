import yfinance as yf
import pandas as pd

df = yf.download("VNM.VN", start='2012-02-01', multi_level_index=False)

# Tính (Open T+1 - Close T) / Close T
ret = (df['Open'].shift(-1) - df['Close']) / df['Close']

# Loại bỏ NaN ở phiên cuối (không có Open T+1)
ret = ret.dropna()

# Tổng số phiên tải về
total = len(df)

# Số phiên có giá trị (Open T+1 - Close T)/Close T
valid = ret.notna().sum()
valid_nonzero = (ret != 0).sum()
valid_positive = (ret > 0).sum()
valid_negative = (ret < 0).sum()

print(f"Tổng số phiên tải về: {total}")
print(f"Số phiên có (Open T+1 - Close T)/Close T (khác NaN): {valid} ({valid/total*100:.2f}%)")
print(f"  - Số phiên có gap > 0 (tăng): {valid_positive} ({valid_positive/total*100:.2f}%)")
print(f"  - Số phiên có gap < 0 (giảm): {valid_negative} ({valid_negative/total*100:.2f}%)")
print(f"  - Số phiên có gap = 0: {valid_nonzero - valid_positive - valid_negative if False else (ret == 0).sum()}")
print(f"Số phiên bị NaN (không có Open T+1): {total - valid} ({(total-valid)/total*100:.2f}%)")