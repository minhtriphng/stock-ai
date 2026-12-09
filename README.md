# Lưu thư viện để sau này clone dự án

Lưu thư viện: pip freeze > requirements.txt

# Các bước chạy

## Bước 1: Cài python phù hợp phiên bản (nâng cấp)

sudo apt update
sudo apt install software-properties-common
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.12 python3.12-venv

## Bước 2: Tạo môi trường ảo

python3.12 -m venv .venv
python -m venv .venv(window)
source .venv/bin/activate
.\.venv\Scripts\Activate.ps1(window)

## Bước 3: Cài thư viện

pip install -r requirements.txt

## Bước 3.1: Chạy tạo features để lấy dữ liệu mới nhất

python src/features.py

## Bước 3.2: Chạy train model với dữ liệu mới tạo

python src/xgboost_train.py

## Bước 4: Chạy local

uvicorn main:app --host 0.0.0.0 --port 8000 --reload

## Dự báo giá mở cửa GOOGL bằng hai model

Từ thư mục dự án, chạy lần lượt:

```bash
python src/features.py
python gop_file.py
python src/xgboost_train.py
python src/xgboost_regression_train.py
```

Script cuối train model hồi quy trên dữ liệu đã ghép sentiment và đọc classifier
từ `models/xgboost_model.json`. Gap kết hợp bằng trung bình của gap hồi quy và
`0.015 * (2 * probability_up - 1)`. Script in các chỉ số và giá mở cửa dự đoán
của 20 phiên cuối tập test, rồi lưu phần hồi quy vào `models/xgboost_regression.json`.


