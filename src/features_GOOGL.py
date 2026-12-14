import xgboost as xgb
import pandas as pd
import numpy as np
import yfinance as yf

df = yf.download('GOOGL', start='2012-04-02', multi_level_index=False)


print(df.head())
# Tải dữ liệu
nasdaq_futures_raw = yf.download("NQ=F", start='2012-04-02', multi_level_index=False) #Nasdaq_Futures
nikkei225_raw = yf.download("^N225", start='2012-04-02', multi_level_index=False)#Nikkei225
hangseng_raw = yf.download("^HSI", start='2012-04-02', multi_level_index=False)#Hangseng
dax_raw = yf.download("^GDAXI", start='2012-04-02', multi_level_index=False)#DAX
fpt_raw = yf.download("FPT.VN", start='2012-04-02', multi_level_index=False)#FPT
vf_raw = yf.download("VIC.VN", start='2012-04-02', multi_level_index=False)#VIN
vnm_raw = yf.download("VNM.VN", start='2012-04-02', multi_level_index=False)#VNM
asml_raw = yf.download("ASML.AS", start='2012-04-02', multi_level_index=False)#ASML
qqq_raw = yf.download("QQQ", start='2012-04-02', multi_level_index=False)#QQQ
taiwan_raw = yf.download("2330.TW", start='2012-04-02', multi_level_index=False)#
vix_raw = yf.download("^VIX", start='2012-04-02', multi_level_index=False)#VIX

# Lấy Close và Open của từng thị trường, đổi tên cột để tránh trùng
nasdaq_futures = nasdaq_futures_raw[['Open', 'Close']].rename(columns={
    'Open': 'NF_Open',
    'Close': 'NF_Close'
})
nikkei = nikkei225_raw[['Open', 'Close']].rename(columns={
    'Open': 'N225_Open',
    'Close': 'N225_Close'
})
hangseng = hangseng_raw[['Open', 'Close']].rename(columns={
    'Open': 'HS_Open',
    'Close': 'HS_Close'
})
dax = dax_raw[['Open', 'Close']].rename(columns={
    'Open': 'DAX_Open',
    'Close': 'DAX_Close'
})
fpt = fpt_raw[['Open', 'Close']].rename(columns={
    'Open': 'FPT_Open',
    'Close': 'FPT_Close'
})
vingroup = vf_raw[['Open', 'Close']].rename(columns={
    'Open': 'VG_Open',
    'Close': 'VG_Close'
})
vinamilk = vnm_raw[['Open', 'Close']].rename(columns={
    'Open': 'VNM_Open',
    'Close': 'VNM_Close'
})
asml = asml_raw[['Open', 'Close']].rename(columns={
    'Open': 'ASML_Open',
    'Close': 'ASML_Close'
})
qqq = qqq_raw[['Open', 'Close']].rename(columns={
    'Open': 'QQQ_Open',
    'Close': 'QQQ_Close'
})
taiwan = taiwan_raw[['Open', 'Close']].rename(columns={
    'Open': 'TAIWAN_Open',
    'Close': 'TAIWAN_Close'
})
vix = vix_raw[['Open', 'Close']].rename(columns={
    'Open': 'VIX_Open',
    'Close': 'VIX_Close'
})



# Mapping
df = df.join(nasdaq_futures, how='left')
df = df.join(nikkei, how='left')
df = df.join(hangseng, how='left')
df = df.join(dax, how='left')
df = df.join(fpt, how='left')
df = df.join(vingroup, how='left')
df = df.join(vinamilk, how='left')
df = df.join(asml, how='left')
df = df.join(qqq, how='left')
df = df.join(taiwan, how='left')
df = df.join(vix, how='left')

# Fill dữ liệu
cols_ffill = ['NF_Open', 'NF_Close', 'N225_Open', 'N225_Close', 'HS_Open', 'HS_Close', 'DAX_Open', 'DAX_Close', 
'FPT_Open', 'FPT_Close', 'VG_Open', 'VG_Close', 'VNM_Open', 'VNM_Close', 'ASML_Open', 'ASML_Close', 'QQQ_Open', 
'QQQ_Close', 'TAIWAN_Open', 'TAIWAN_Close', 'VIX_Open', 'VIX_Close' ]
df[cols_ffill] = df[cols_ffill].ffill()

# Tạo features
df["Nikkei225"]  = (df['N225_Close'].shift(-1) - df['N225_Open'].shift(-1)) / df['N225_Open'].shift(-1)
df["Hangseng"]  = (df['HS_Close'].shift(-1) - df['HS_Open'].shift(-1)) / df['HS_Open'].shift(-1)
df["VIN"]  = (df['VG_Close'].shift(-1) - df['VG_Open'].shift(-1)) / df['VG_Open'].shift(-1)
df["FPT"]  = (df['FPT_Close'].shift(-1) - df['FPT_Open'].shift(-1)) / df['FPT_Open'].shift(-1)
df["VNM"]  = (df['VNM_Close'].shift(-1) - df['VNM_Open'].shift(-1)) / df['VNM_Open'].shift(-1)
df["TAIWAN"]  = (df['TAIWAN_Close'].shift(-1) - df['TAIWAN_Open'].shift(-1)) / df['TAIWAN_Open'].shift(-1)


df["DAX"]  = (df['DAX_Open'].shift(-1) - df['DAX_Close']) / df['DAX_Close']
df['Nasdaq_Futures'] = (df['NF_Open'].shift(-1) - df['NF_Close']) / df['NF_Close']


df["ASML"]  = (df['ASML_Open'].shift(-1) - df['ASML_Close']) / df['ASML_Close']


df["QQQ"]  = (df['QQQ_Close'] - df['QQQ_Open']) / df['QQQ_Open']
df["VIX"]  = (df['VIX_Close'] - df['VIX_Open']) / df['VIX_Open']

# ==========================================
# Tạo target
# ==========================================
# Target: Mức giá Open phiên tiếp theo (Open_{T+1})
df['Target_Class'] = ((df['Open'].shift(-1) - df['Close']) > 0).astype(int)
# # df['Target_Open_Return'] = (df['Open'].shift(-1) - df['Close']) / df['Close']
# df['Target_Open'] = ((df['Open'].shift(-1) - df['Close']) / df['Close']).abs()

# print(f"Tổng số dòng dữ liệu trước khi xóa: {len(df)}")
# df = df.iloc[20:-1]
df['Ticket'] = 'GOOGL'
df['Is_GOOGL'] = 1
cols_to_keep = ['Open', 'Close', 'High', 'Low', 'Volume', 'Target_Class', 'Ticket', 'Is_GOOGL', 'Nikkei225', 'Hangseng', 'DAX', 'Nasdaq_Futures', 'VIN', 'VNM', 'FPT', 'ASML', 'TAIWAN', 'QQQ', 'VIX']
df = df[cols_to_keep]

print(f"Tổng số dòng dữ liệu hoàn chỉnh dùng chung: {len(df)}")
df.to_csv('data/features_GOOGL.csv')
print("-> Đã lưu thành công file 'features_GOOGL.csv'!")