# 🌱 PROJECT: PHÂN LOẠI SỨC KHỎE CÂY TRỒNG

## 1. Giới thiệu Dự án
Dự án xây dựng mô hình Học sâu (Deep Learning) để phân loại tình trạng sức khỏe của cây trồng thành 2 lớp: **'Khỏe mạnh'** và **'Không khỏe mạnh'**.

Mô hình tốt nhất được sử dụng là **ResNet50** (Transfer Learning) với độ chính xác **93.66%**.

---

## 2. Cấu trúc Project
Dự án được tổ chức khoa học với các thành phần chính:

| File/Thư mục | Chức năng | Yêu cầu |
| :--- | :--- | :--- |
| **`report.pdf`** | Báo cáo chi tiết của dự án (Yêu cầu 4) | Bắt buộc |
| **`requirements.txt`** | Danh sách thư viện cần thiết | Bắt buộc |
| **`ResnetModel_PlantHealthy (1).pth`** | Weights của mô hình ResNet50 | Bắt buộc |
| **`src/`** | Mã nguồn đã tái cấu trúc (Gồm `preprocessing.py`, `model_training.py`, `app.py`) | Bắt buộc |
| **`data/`** | Thư mục chứa dữ liệu hoặc link tải | Bắt buộc |

---

## 3. Hướng dẫn Cài đặt và Chạy

### 3.1. Cài đặt Môi trường
Chạy lệnh sau trong Terminal:
```bash
pip install -r requirements.txt