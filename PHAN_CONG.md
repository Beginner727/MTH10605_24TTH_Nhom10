# Phân công và lịch sử làm việc — Nhóm 10 (24TTH)

**Học phần:** MTH10605 — Python cho Khoa học Dữ liệu  
**Đề tài:** Phân tích biến động nồng độ PM2.5 và mối liên hệ với tốc độ gió tại Hà Nội giai đoạn 2020–2024.

## 1. Phân công theo thành viên

| Thành viên | MSSV | Tài khoản GitHub | Phụ trách |
|---|---|---|---|
| SV1 — Trần Tấn Đạt | 24110141 | dathcmus24-rgb | Thu thập, khảo sát, nạp, làm sạch và hợp nhất dữ liệu; kiểm thử dữ liệu, từ điển dữ liệu |
| SV2 — Nguyễn Duy Khánh | 24110183 | Beginner727 | Phân tích thống kê chính PM2.5 và gió, đối chiếu khí tượng, độ nhạy, biểu đồ và kiểm thử |
| SV3 — Nguyễn Quốc Đạt | 24110137 | qdat3108 | Phân tích mở rộng theo ngưỡng WHO, đợt ô nhiễm, xếp hạng tháng; mô phỏng Random Forest; tích hợp chạy và kiểm thử |

### SV1 — Dữ liệu đầu vào và tiền xử lý

- Xây dựng lớp cơ sở, ngoại lệ, đọc cấu hình, nạp JSON OpenAQ và CSV WAQI; kiểm tra dữ liệu đầu vào và tải dữ liệu.
- Làm sạch, chuẩn hóa đơn vị/tên biến, khử trùng, ghép theo ngày UTC; tạo bảng giờ và bảng ngày.
- Khảo sát dữ liệu bằng notebook, xây dựng từ điển dữ liệu, tạo dữ liệu mẫu và ca kiểm thử.
- Sản phẩm: `src/pm25/lop_co_so.py`, `cau_hinh.py`, `nap.py`, `lam_sach.py`; `notebooks/1.0-khao-sat-ban-dau.ipynb`; `tai_lieu/tu_dien_du_lieu.md`; `tests/test_nap.py`, `tests/test_lam_sach.py`.
- Mốc đối chiếu: [819251c](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/819251c), [368d7cf](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/368d7cf), [cb9c1c8](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/cb9c1c8), [92a97b9](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/92a97b9), [27447e1](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/27447e1), [7917c65](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/7917c65).

### SV2 — Phân tích thống kê và trực quan hóa

- Khởi tạo cấu trúc dự án; xây dựng tiêu chí ngày/tháng hợp lệ, phân nhóm gió theo phân vị trong từng tháng–năm, tính hiệu trung vị PM2.5; tổng hợp đáp án câu hỏi nghiên cứu.
- So sánh khí tượng, chọn tháng có chênh lệch lớn theo Q75 của trị tuyệt đối hiệu; kiểm tra độ nhạy với 4 kịch bản.
- Vẽ 6 biểu đồ phân tích chính (01–06) sau tinh gọn; viết kiểm thử phân nhóm, ca biên, kết quả và biểu đồ; tối ưu tái sử dụng thống kê.
- Sản phẩm: `src/pm25/phan_tich.py`, `bieu_do.py`; `tests/test_phan_tich.py`, `tests/test_bieu_do.py`; bảng 01–05 và hình 01–06 trong `ket_qua/`.
- Mốc đối chiếu: [e0c01e1](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/e0c01e1), [a617c63](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/a617c63), [605adc0](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/605adc0), [309e51e](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/309e51e), [0190dd1](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/0190dd1), [c9dc64a](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/c9dc64a), [e4f39d1](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/e4f39d1), [11130aa](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/11130aa), [37c9687](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/37c9687) (đồng bộ thứ tự hình sức khỏe).

### SV3 — Phân tích mở rộng và học máy

- Phân tích tỷ lệ vượt 5 ngưỡng tham chiếu WHO theo năm và nhóm gió; nhận diện đợt vượt liên tiếp, xếp hạng tháng lịch; trực quan hóa và kiểm thử.
- Mô phỏng PM2.5 cùng ngày bằng Random Forest từ 5 biến khí tượng. Xây dựng KB0–KB5, Pearson trên tập huấn luyện, kiểm chứng chéo theo thời gian, đánh giá độc lập năm 2024 bằng RMSE/MAPE; lưu phần dư.
- Tích hợp nhánh mô phỏng vào dòng lệnh, cấu hình, thư viện, notebook và README; bổ sung kiểm thử ML (lọc ngày, chia tập, chống rò rỉ, chỉ số, kịch bản, đầu ra).
- Sản phẩm: `src/pm25/phan_tich_suc_khoe.py`, `bieu_do_suc_khoe.py`, `mo_phong_RF.py`; `tests/test_suc_khoe.py`, `tests/test_mo_phong_RF.py`; `notebooks/2.0-mo-phong-pm25.ipynb`; bảng 06–11, hình 07–10, 4 CSV tại `ket_qua/doi_chieu_mo_phong/`. Tích hợp `chay.py`, `cau_hinh.yaml`, `requirements.txt`, `README.md`.
- Mốc đối chiếu: [50a1140](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/50a1140), [8ee6e22](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/8ee6e22), [32a49db](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/32a49db), [494f443](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/494f443), [32a618a](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/32a618a), [2f8032e](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/2f8032e), [89e5575](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/89e5575), [d239d10](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/d239d10), [6349ae2](https://github.com/Beginner727/MTH10605_24TTH_Nhom10/commit/6349ae2).

## 2. Lịch sử làm việc

| Thời gian (12/2026) | Công việc | Phụ trách |
|---|---|---|
| 05–09/12 | Khởi tạo; xây dựng nạp, làm sạch, ghép và dữ liệu mẫu; phân nhóm gió, tính chênh lệch | SV1, SV2 |
| 07–11/12 | Khí tượng, độ nhạy, trực quan hóa và kiểm thử phân tích; hoàn thiện tải dữ liệu | SV1, SV2 |
| 11–14/12 | Phân tích sức khỏe, xác định đợt và xếp hạng tháng; tích hợp chạy và kiểm thử | SV3, phối hợp SV2 |
| 15–17/12 | Hoàn thiện notebook khảo sát/từ điển; tinh gọn 6 hình thống kê chính, đồng bộ thứ tự hình 07–10 | SV1, SV2 |
| 20/12 | Thêm mô phỏng Random Forest, notebook, kiểm thử, cấu hình và dòng lệnh | SV3 |

## 3. Sản phẩm và trách nhiệm chung

- Thống nhất câu hỏi nghiên cứu, chuẩn dữ liệu và điều kiện phân tích; đối chiếu đầu ra thực tế, hoàn thiện báo cáo, slide và chuẩn bị bảo vệ.
- Phân công trình bày: SV1 trang 1–4 (dữ liệu/tiền xử lý); SV2 trang 5–12 (thiết kế, phương pháp và phân tích chính); SV3 trang 13–20 (WHO, đợt vượt, mùa vụ, ML, tổng hợp/giới hạn).
- Các thành viên cùng rà soát số liệu trên báo cáo/slide, `ket_qua/tom_tat.json` và 4 bảng mô phỏng. Không đưa dữ liệu mẫu vào kết quả nghiên cứu.
