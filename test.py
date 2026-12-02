import yfinance as yf

# Tải toàn bộ lịch sử có thể (dùng start rất sớm, ví dụ 1990)
df = yf.download("VNM.VN", start='1990-01-01', multi_level_index=False)

print("Tổng số dòng:", len(df))
print("\nNgày đầu tiên có dữ liệu:", df.index.min())
print("Ngày cuối cùng có dữ liệu:", df.index.max())
print("\n20 dòng cuối:")
print(df.tail(20))