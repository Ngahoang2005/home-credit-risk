# Phân tích lỗi của `lgbm_5_card`

Chạy trên Kaggle ngày 24/12/2026 bằng `src/error_analysis.py` (commit 1046c75), notebook `home-credit-error-analysis`:
version 1 là phần 1 đến 5, version 2 và 3 là phần 6. Số chép từ log. Mọi điểm đều là điểm ngoài fold.

## 1. Học quá khớp

| Mô hình | AUC train | AUC valid | Số cây |
|---|---|---|---|
| Đủ bảng | 0.8638 | 0.7882 | 719 |
| Bảng chính | 0.8228 | 0.7590 | 607 |
| Đủ bảng, nửa data, seed 52 | 0.8829 | 0.7832 | 503 |

Cùng seed 52, đủ data đạt 0.7885, nửa data 0.7832.

## 2. Nhóm khách khó xếp hạng nhất

AUC tính riêng trong từng nhóm. AUC gộp mọi fold của cả tập là 0.7899. Một khách có thể nằm trong nhiều nhóm.

| Nhóm | Số khách | Tỉ lệ vỡ nợ | AUC | Sai số chuẩn |
|---|---|---|---|---|
| Trên 60 tuổi | 35.286 | 4.9% | 0.747 | 0.007 |
| Người nghỉ hưu | 55.362 | 5.4% | 0.760 | 0.005 |
| Dưới 30 tuổi | 45.186 | 11.4% | 0.764 | 0.004 |
| 20% khoản vay lớn nhất | 58.912 | 6.1% | 0.764 | 0.005 |
| Đi làm dưới 1 năm | 27.982 | 11.0% | 0.766 | 0.005 |
| Trên 60 lần trả trong lịch sử | 58.272 | 7.2% | 0.768 | 0.004 |
| Không có lịch sử trả góp | 15.868 | 6.0% | 0.814 | 0.009 |

## 3. Điểm số

Xác suất dự đoán khớp thực tế: nhóm 10% điểm cao nhất dự đoán 30.4%, thực tế 30.6%.

| Từ chối nhóm điểm cao nhất | Bắt được khách vỡ nợ | Tỉ lệ vỡ nợ trong nhóm đó |
|---|---|---|
| 10% | 37.9% | 30.6% |
| 20% | 57.2% | 23.1% |
| 30% | 70.2% | 18.9% |
| 50% | 85.8% | 13.8% |

3.534 trên 24.825 khách vỡ nợ nằm ở nửa điểm thấp. Trên 25 cột quan trọng nhất, thứ hạng trung bình của họ
lệch khách tốt cùng nửa điểm thấp không quá 0.052 (thang 0 đến 1).

## 4. Tập test khác tập train

Mô hình phân biệt đơn train và đơn test đạt AUC 0.890 (bảng chính) và 0.969 (đủ bảng).

- Vay quay vòng: 9.5% ở train, 0.9% ở test.
- Cột từ `bureau_balance` bị trống: 70% ở train, 13% ở test.

| Mô hình | AUC valid gộp | Valid, cho đơn giống test nặng hơn | Test private |
|---|---|---|---|
| Đủ bảng | 0.7899 | 0.7913 đến 0.7932 | 0.7850 |
| Bảng chính | 0.7602 | 0.7539 đến 0.7565 | 0.7473 |
| Logistic | 0.7486 | 0.7360 đến 0.7415 | 0.7367 |

Hai đầu của khoảng ứng với hai cách tính trọng số (theo bảng chính, theo đủ bảng). Sai số chuẩn của AUC private
khoảng 0.005, tính với giả định tỉ lệ vỡ nợ ở test cũng khoảng 8%.

## 5. PAID_RATIO

| | |
|---|---|
| Kỳ trông như trả thiếu, tính theo lần trả | 4.97% |
| Kỳ trả thiếu thật, tính theo kỳ | 0.04% |
| Báo nhầm trong các kỳ trông như trả thiếu | 99.6% |
| Khách có ít nhất một kỳ bị báo nhầm | 42.6% |

## 6. Thêm feature, 5 fold x 3 seed, so với 0.78824

| Thêm nhóm | AUC | Tăng | Số lần tăng trên 15 |
|---|---|---|---|
| Tỉ lệ từ bảng chính và gộp EXT_SOURCE | 0.79106 | +0.0028 | 15 |
| Trả góp tính theo kỳ, và số ngày trễ có trọng số | 0.78922 | +0.0010 | 15 |
| Trả góp theo thời gian | 0.78914 | +0.0009 | 13 |
| Cả ba | 0.79211 | +0.0039 | 15 |

Nhóm thứ hai được thêm vào bên cạnh cột cũ và có cả cột mới, nên +0.0010 không phải riêng phần sửa `PAID_RATIO`.
