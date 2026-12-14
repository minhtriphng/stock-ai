import pandas as pd
googl = pd.read_csv('data/features_GOOGL.csv', index_col='Date', parse_dates=True)
vnm   = pd.read_csv('data/features_VNM.csv',   index_col='Date', parse_dates=True)

# Đảm bảo cả 2 index đều là UTC
googl.index = pd.to_datetime(googl.index, utc=True)
vnm.index   = pd.to_datetime(vnm.index,   utc=True)

# Gộp: VNM đứng trước trong concat → khi cùng ngày, stable sort giữ VNM trước
combined = pd.concat([vnm, googl]).sort_index(kind='stable')

print(combined.head(10))
combined.to_csv('data/features.csv')
print("-> Đã lưu thành công file 'features.csv'!")