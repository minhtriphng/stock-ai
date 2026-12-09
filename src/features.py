import xgboost as xgb
import pandas as pd
import numpy as np
import yfinance as yf

df = yf.download('GOOGL', start='2012-01-01', multi_level_index=False)


print(df.head())
# Tải dữ liệu
nasdaq_futures_raw = yf.download("NQ=F", start='2012-01-01', multi_level_index=False) #Nasdaq_Futures
nikkei225_raw = yf.download("^N225", start='2012-01-01', multi_level_index=False)#Nikkei225
hangseng_raw = yf.download("^HSI", start='2012-01-01', multi_level_index=False)#Hangseng
dax_raw = yf.download("^GDAXI", start='2012-01-01', multi_level_index=False)#DAX
fpt_raw = yf.download("FPT.VN", start='2012-01-01', multi_level_index=False)#FPT
vf_raw = yf.download("VIC.VN", start='2012-01-01', multi_level_index=False)#VIN
vnm_raw = yf.download("VNM.VN", start='2012-01-01', multi_level_index=False)#VNM
asml_raw = yf.download("ASML.AS", start='2012-01-01', multi_level_index=False)#ASML
qqq_raw = yf.download("QQQ", start='2012-01-01', multi_level_index=False)#QQQ
taiwan_raw = yf.download("2330.TW", start='2012-01-01', multi_level_index=False)#
vix_raw = yf.download("^VIX", start='2012-01-01', multi_level_index=False)#VIX
#sửa
# Tạo features
nikkei225_raw["Nikkei225"]  = (nikkei225_raw['Close'].shift(-1) - nikkei225_raw['Open'].shift(-1)) / nikkei225_raw['Open'].shift(-1)
hangseng_raw["Hangseng"]  = (hangseng_raw['Close'].shift(-1) - hangseng_raw['Open'].shift(-1)) / hangseng_raw['Open'].shift(-1)
vf_raw["VIN"]  = (vf_raw['Close'].shift(-1) - vf_raw['Open'].shift(-1)) / vf_raw['Open'].shift(-1)
fpt_raw["FPT"]  = (fpt_raw['Close'].shift(-1) - fpt_raw['Open'].shift(-1)) / fpt_raw['Open'].shift(-1)
vnm_raw["VNM"]  = (vnm_raw['Close'].shift(-1) - vnm_raw['Open'].shift(-1)) / vnm_raw['Open'].shift(-1)
taiwan_raw["TAIWAN"]  = (taiwan_raw['Close'].shift(-1) - taiwan_raw['Open'].shift(-1)) / taiwan_raw['Open'].shift(-1)


dax_raw["DAX"]  = (dax_raw['Open'].shift(-1) - dax_raw['Close']) / dax_raw['Close']
nasdaq_futures_raw['Nasdaq_Futures'] = (nasdaq_futures_raw['Open'].shift(-1) - nasdaq_futures_raw['Close']) / nasdaq_futures_raw['Close']


asml_raw["ASML"]  = (asml_raw['Open'].shift(-1) - asml_raw['Close']) / asml_raw['Close']


qqq_raw["QQQ"]  = (qqq_raw['Close'] - qqq_raw['Open']) / qqq_raw['Open']
vix_raw["VIX"]  = (vix_raw['Close'] - vix_raw['Open']) / vix_raw['Open']

#Mapping
df = df.join(nikkei225_raw[['Nikkei225']], how='left')
df = df.join(hangseng_raw[['Hangseng']], how='left')
df = df.join(dax_raw[['DAX']], how='left')
df = df.join(nasdaq_futures_raw[['Nasdaq_Futures']], how='left')

df = df.join(vf_raw[['VIN']], how='left')
df = df.join(fpt_raw[['FPT']], how='left')
df = df.join(vnm_raw[['VNM']], how='left')

df = df.join(asml_raw[['ASML']], how='left')
df = df.join(qqq_raw[['QQQ']], how='left')
df = df.join(taiwan_raw[['TAIWAN']], how='left')

df = df.join(vix_raw[['VIX']], how='left')


#Fill dữ liệu
cols_ffill = ['Nikkei225', 'Hangseng', 'DAX', 'Nasdaq_Futures', 'VIN', 'VNM', 'FPT', 'ASML', 'TAIWAN', 'QQQ', 'VIX']
df[cols_ffill] = df[cols_ffill].ffill()


# ==========================================
# Tạo target
# ==========================================
# Target: Mức giá Open phiên tiếp theo (Open_{T+1})
df['Target_Class'] = ((df['Open'].shift(-1) - df['Close']) > 0).astype(int)
# df['Target_Open_Return'] = (df['Open'].shift(-1) - df['Close']) / df['Close']
df['Target_Open'] = ((df['Open'].shift(-1) - df['Close']) / df['Close']).abs()

print(f"Tổng số dòng dữ liệu trước khi xóa: {len(df)}")
df = df.iloc[20:-1]

print(f"Tổng số dòng dữ liệu hoàn chỉnh dùng chung: {len(df)}")
df.to_csv('data/new.csv')
print("-> Đã lưu thành công file 'new.csv'!")