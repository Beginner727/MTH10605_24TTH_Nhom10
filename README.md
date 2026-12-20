# Phân tích biến động nồng độ PM2.5 và mối liên hệ với tốc độ gió tại Hà Nội giai đoạn 2020–2024

**Nhóm 10 · Lớp 24TTH · MTH10605 — Python cho Khoa học Dữ liệu**

## Cau hoi phan tich

Trong giai đoạn 2020–2024 tại Hà Nội, khi so sánh các ngày gió yếu và gió mạnh trong cùng tháng–năm theo số liệu WAQI, trung vị nồng độ PM2.5 trung bình ngày tại trạm OpenAQ 7441 chênh lệch bao nhiêu µg/m³ giữa hai nhóm? Những tháng có chênh lệch PM2.5 lớn thường đi kèm với khác biệt như thế nào về nhiệt độ, độ ẩm và áp suất khí quyển giữa hai nhóm ngày này?

Phần mở rộng tập trung phân tích tỷ lệ ngày có nồng độ PM2.5 vượt ngưỡng tham chiếu của WHO, so sánh tỷ lệ này giữa hai nhóm gió yếu và gió mạnh, xác định tần suất và thời gian kéo dài của các đợt ô nhiễm, đồng thời tìm ra những tháng có mức độ ô nhiễm cao. Từ đó, nhóm liên hệ kết quả phân tích với các nghiên cứu khoa học về ảnh hưởng của bụi mịn PM2.5 đến sức khỏe con người. Ngoài ra, nhánh mở rộng mô phỏng thử nghiệm dùng mô hình Random Forest để đánh giá mức độ giải thích nồng độ PM2.5 trung bình ngày từ năm biến khí tượng và nhận diện giới hạn của dữ liệu khí tượng bề mặt.

## Nguon du lieu

| Nguồn | Phạm vi và dữ liệu sử dụng | Nguồn gốc và điều kiện sử dụng |
|---|---|---|
| OpenAQ / AirNow | 5 JSON, trạm 7441, cảm biến 21632. Có 39.906 bản ghi PM2.5 theo giờ trước làm sạch, đơn vị µg/m³. | Dữ liệu trạm được ghi nhận là US Public Domain trong từ điển dữ liệu của nhóm. [Trạm OpenAQ 7441](https://explore.openaq.org/locations/7441) |
| World Air Quality Index Project (WAQI) | 5 CSV năm 2020–2024. Lọc Việt Nam và Hà Nội, lấy thống kê khí tượng ngày, gồm tốc độ gió, nhiệt độ, độ ẩm, áp suất và điểm sương. | Dùng cho mục đích học thuật, ghi nguồn WAQI. [Bộ dữ liệu và điều khoản sử dụng](https://aqicn.org/data-platform/covid19/) |

Sau làm sạch, bảng ghép giờ có **35.513 dòng và 14 cột**. Bảng dùng cho phân tích có **1.827 ngày UTC và 8 cột**. Các cột chính gồm `ngay`, `so_gio_hop_le`, `pm25_trung_binh` và `wind_speed`. Xem [từ điển dữ liệu](tai_lieu/tu_dien_du_lieu.md) để tra đơn vị, kiểu và miền giá trị.

## Cach chay

Mở Terminal PowerShell tại thư mục gốc của dự án, nơi chứa
`chay.py` và `cau_hinh.yaml`.

### 1. Tạo môi trường ảo

```powershell
python -m venv .venv
```

### 2. Cài đặt thư viện

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Chuẩn bị dữ liệu

Dự án sử dụng 5 tệp JSON OpenAQ và 5 tệp CSV WAQI
trong giai đoạn 2020–2024.

Tải dữ liệu tự động bằng lệnh:

```powershell
.\.venv\Scripts\python.exe chay.py --tai-du-lieu
```

Chương trình tải dữ liệu từ các liên kết trong `cau_hinh.yaml`
và kiểm tra kích thước, mã SHA-256 của từng tệp.

Nếu đã có đủ 10 tệp dữ liệu gốc đúng quy định, đặt chúng
vào thư mục `data/raw/` và bỏ qua bước tải.

### 4. Chạy toàn bộ chương trình

```powershell
.\.venv\Scripts\python.exe chay.py --giai-doan tat-ca --cau-hinh cau_hinh.yaml
```

Chương trình lần lượt thực hiện nạp dữ liệu, làm sạch,
hợp nhất, phân tích, vẽ biểu đồ, mô phỏng nồng độ PM2.5
bằng Random Forest và tổng hợp kết quả.

### 5. Chạy riêng từng giai đoạn

```powershell
.\.venv\Scripts\python.exe chay.py --giai-doan nap
.\.venv\Scripts\python.exe chay.py --giai-doan lam-sach
.\.venv\Scripts\python.exe chay.py --giai-doan phan-tich
.\.venv\Scripts\python.exe chay.py --giai-doan bieu-do
.\.venv\Scripts\python.exe chay.py --mo-phong-RF --cau-hinh cau_hinh.yaml

```


### 6. Chạy kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### 7. Kết quả đầu ra

| Đường dẫn | Nội dung |
|---|---|
| `data/interim/` | Dữ liệu trung gian |
| `data/processed/` | Dữ liệu đã làm sạch và hợp nhất |
| `ket_qua/bang/` | 11 bảng kết quả CSV |
| `ket_qua/hinh/` | 10 biểu đồ PNG |
| `ket_qua/tom_tat.json` | Tổng hợp kết quả chính |
| `ket_qua/nhat_ky.log` | Nhật ký thực hiện chương trình |

### 8. Mô phỏng nồng độ PM2.5 từ năm biến khí tượng

Mỗi biến khí tượng giải thích được bao nhiêu biến động nồng độ PM2.5 cùng ngày tại trạm 7441? Quy trình lọc các ngày UTC có tối thiểu `phan_tich.so_gio_hop_le_toi_thieu` (18) giờ PM2.5 hợp lệ và đủ năm biến khí tượng (`1.448` ngày giai đoạn 2020–2024), huấn luyện trên **2020–2023** (`1.148` ngày) và kiểm định độc lập trên `phan_tich.nam_kiem_dinh` (**2024**, `300` ngày).

Mốc cơ sở `KB0` luôn trả về trung bình PM2.5 của tập huấn luyện. Năm kịch bản `KB1–KB5` sử dụng `Pipeline` (`ColumnTransformer` + `RandomForestRegressor` với `200` cây, `min_samples_leaf=5`, `random_state=42` đọc từ `phan_tich.random_forest` trong `cau_hinh.yaml`), thêm tuần tự từng biến theo thứ tự giảm dần của `|r|` Pearson tính trên tập huấn luyện. Kiểm chứng chéo `TimeSeriesSplit(4)` chạy **trên tập huấn luyện 2020–2023 (`1.148` ngày)**, tính lại tương quan Pearson trong từng lượt và chọn kịch bản có `RMSE` trung bình thấp nhất (`KB5`) trước khi đánh giá độc lập trên năm `2024` bằng hai chỉ số `RMSE` (µg/m³) và `MAPE` (%).

Mở [notebook mô phỏng](notebooks/2.0-mo-phong-pm25.ipynb), chọn kernel Python của `.venv` và bấm **Run All** khi đã có `data/processed/ngay.csv`, hoặc chạy:

```powershell
.\.venv\Scripts\python.exe chay.py --mo-phong-RF --cau-hinh cau_hinh.yaml
```

Bốn bảng đầu ra nằm trong `ket_qua/doi_chieu_mo_phong/`:

| Tệp | Nội dung |
|---|---|
| `tuong_quan_pearson.csv` | Hệ số tương quan Pearson giữa năm biến khí tượng và PM2.5 trên tập huấn luyện 2020–2023 (5 dòng). |
| `so_sanh_mo_phong.csv` | Bảng `RMSE` và `MAPE` (%) cho mốc cơ sở `KB0` và năm kịch bản `KB1–KB5` ở cả huấn luyện và kiểm định (6 dòng). |
| `kiem_chung_chuoi_thoi_gian.csv` | `RMSE` và `MAPE` (%) trung bình qua 4 lượt `TimeSeriesSplit` trên tập huấn luyện 2020–2023 (6 dòng). |
| `mo_phong_theo_ngay.csv` | Nồng độ PM2.5 thực đo, dự báo `KB0–KB5` và phần dư của kịch bản được chọn cho 300 ngày kiểm định năm 2024. |

## Cau truc thu muc

| Đường dẫn | Nội dung |
|---|---|
| `chay.py`, `cau_hinh.yaml`, `requirements.txt` | Điểm vào dòng lệnh, cấu hình và các phiên bản thư viện. |
| `data/raw/`, `data/interim/`, `data/processed/` | Tệp gốc, bảng trung gian và hai bảng đã ghép theo giờ/ngày. Các thư mục dữ liệu được tạo khi chạy. |
| `src/pm25/` | Mã nạp, làm sạch, ghép, phân tích và vẽ biểu đồ. Phân tích sức khỏe nằm trong `phan_tich_suc_khoe.py` và `bieu_do_suc_khoe.py`. Mô phỏng bằng Random Forest nằm trong `mo_phong_RF.py`. |
| `notebooks/1.0-khao-sat-ban-dau.ipynb`, `notebooks/2.0-mo-phong-pm25.ipynb` | Khảo sát dữ liệu đầu vào và mô phỏng nồng độ PM2.5 bằng Random Forest từ năm biến khí tượng (`KB0–KB5`). |
| `tests/`, `tests/du_lieu_mau/` | Kiểm thử tự động và tệp mẫu để kiểm tra bằng đáp số biết trước. |
| `ket_qua/bang/`, `ket_qua/hinh/`, `ket_qua/doi_chieu_mo_phong/` | Bảng CSV phân tích (11 bảng), biểu đồ PNG (12 hình) và 4 bảng CSV mô phỏng Random Forest. Kết quả định lượng chính ở `ket_qua/tom_tat.json`, nhật ký dòng lệnh ở `ket_qua/nhat_ky.log`. |
| `tai_lieu/`, `PHAN_CONG.md` | Từ điển dữ liệu, vị trí báo cáo, slide và bảng phân công. |

## Danh sach lop

| Tên lớp | Tệp trong `src/pm25/` | Trách nhiệm |
|---|---|---|
| `CauHinh` | `cau_hinh.py` | Đọc YAML và cung cấp cấu hình cho các bước xử lý. |
| `NguonDuLieu` | `lop_co_so.py` | Lớp trừu tượng quy định giao diện đọc nguồn dữ liệu. |
| `NapOpenAQ` | `nap.py` | Kế thừa `NguonDuLieu`, đọc JSON và làm phẳng các bản ghi PM2.5. |
| `NapWAQI` | `nap.py` | Kế thừa `NguonDuLieu`, đọc CSV theo khối và lọc địa điểm. |
| `BoLamSach` | `lam_sach.py` | Chuẩn hóa và lọc dữ liệu theo quy tắc của từng nguồn. |
| `BoHopNhatDuLieu` | `lam_sach.py` | Ghép hai nguồn theo ngày UTC và ghi các bảng giờ, ngày. |
| `PhanTich` | `phan_tich.py` | Phân nhóm gió, tính chênh lệch PM2.5 và đối chiếu khí tượng giữa hai nhóm. |
| `BieuDo` | `bieu_do.py` | Vẽ tám biểu đồ cho phân tích chính và kiểm tra độ nhạy. |
| `PhanTichSucKhoe` | `phan_tich_suc_khoe.py` | Nhận một đối tượng `PhanTich` qua hàm khởi tạo và dùng dữ liệu ngày để tổng hợp mức vượt ngưỡng. |
| `LoiPM25Error` và các lớp con `LoiCauHinhError`, `LoiNapDuLieuError`, `ThieuCotError`, `DuLieuRongError`, `CotToanThieuError` | `lop_co_so.py` | Biểu diễn các lỗi cấu hình, nạp dữ liệu, thiếu cột hoặc thiếu quan trắc để tính toán. |

## Quyet dinh lam sach du lieu

| Khuyết tật gặp phải | Cách xử lý | Lý do |
|---|---|---|
| PM2.5 thiếu giá trị (`4.079` dòng), mang cờ lỗi (`314` dòng `kieu_sai`) hoặc nhiều cách viết đơn vị | Lọc quan trắc thiếu/lỗi theo cấu hình và thống nhất ký hiệu `µg/m³`. | Giữ các phép đo hợp lệ và so sánh được khi tính trung bình ngày (OpenAQ `39.906 → 35.513` dòng). |
| WAQI có bản ghi trùng (`1.314` dòng) và nhiều cách viết tên chỉ tiêu (`79` nhãn `Specie` chuẩn hóa) | Lọc `VN/Hanoi`, khử trùng, chuẩn hóa tên chỉ tiêu và đưa năm biến khí tượng về cột theo ngày. | Ghép đúng địa điểm và đúng biến (WAQI `22.262 → 20.948` dòng; tổng hai nguồn `62.168 → 56.461` dòng sạch). |
| OpenAQ đo theo giờ, WAQI thống kê theo ngày | Xác định ngày UTC, đếm giờ PM2.5 hợp lệ và tính trung bình các giờ trong ngày. | Mỗi ngày đóng góp một quan sát khi so sánh các nhóm gió. |
| Có ngày thiếu quan trắc (`246` ngày lệch khóa trong `data/interim/khoa_khong_khop.csv`) | Giữ lịch liên tục `1.827` ngày. Phân tích vượt ngưỡng dùng ngày có PM2.5 và ít nhất 18 giờ hợp lệ. Ngày thiếu làm ngắt đợt. | Bảo toàn mẫu số và độ dài đợt quan sát được. |
| Có ngày đủ PM2.5 nhưng thiếu gió | Dùng ngày đó cho thống kê PM2.5 toàn kỳ; chỉ xếp nhóm gió khi có tốc độ gió. | Mỗi phép tính sử dụng đúng các biến đầu vào cần thiết. |

## Ket qua chinh

Kết quả dưới đây được tính từ bảng ngày 2020–2024. Trong từng tháng–năm, nhóm gió yếu gồm các ngày có tốc độ gió ở mức phân vị 25% trở xuống, nhóm gió mạnh ở mức phân vị 75% trở lên. Tháng cần ít nhất 15 ngày hợp lệ, hai ngưỡng gió phân biệt và ít nhất 4 ngày ở mỗi nhóm.

- **PM2.5 và gió.** Có **1.449 ngày** đủ PM2.5 và gió, **52/60 tháng** đủ điều kiện so sánh và **8 tháng** bị loại. Lấy trung vị PM2.5 của nhóm gió yếu trừ trung vị của nhóm gió mạnh trong từng tháng, rồi lấy trung vị của 52 chênh lệch, thu được **+14,70625 µg/m³**.
- **Khí tượng ở các tháng chênh lệch lớn.** Có **13 tháng** với độ lớn chênh lệch PM2.5 từ phân vị 75% trở lên. Trung vị của chênh lệch khí tượng giữa hai nhóm (gió yếu trừ gió mạnh) là **0 °C** về nhiệt độ, **+2 điểm phần trăm** về độ ẩm và **−1,5 hPa** về áp suất.
- **Vượt ngưỡng.** Có **1.431/1.468 ngày** đủ quan trắc PM2.5 vượt 15 µg/m³, tương ứng **97,48%**. Ở ngưỡng này, trung bình theo 52 tháng so sánh được, tỷ lệ vượt của nhóm gió yếu cao hơn nhóm gió mạnh **3,95 điểm phần trăm**.
- **Đợt và tháng đáng chú ý.** Có **107 đợt** vượt ngưỡng ít nhất hai ngày liên tiếp; đợt dài nhất có **122 ngày**. Tháng 12 có **114/114 ngày hợp lệ** vượt ngưỡng và trung vị PM2.5 **64,48 µg/m³**, đứng đầu khi xếp theo tỷ lệ vượt rồi đến trung vị PM2.5.
- **Mô phỏng Random Forest (phần mở rộng).** `KB5` được chọn qua kiểm chứng chéo 4 lượt trên tập huấn luyện 2020–2023 (`RMSE CV = 18,166 µg/m³`). Trên 300 ngày kiểm định năm 2024, `KB5` đạt `RMSE = 16,294 µg/m³` và `MAPE = 25,620%` (giảm `22,2%` RMSE so với mốc cơ sở `KB0`: `20,939 µg/m³`). Sai số tập trung ở nhóm 89 ngày nồng độ cao `>= 50 µg/m³` (`RMSE = 25,81 µg/m³`, phần dư TB `-16,33 µg/m³`) so với nhóm 211 ngày `< 50 µg/m³` (`RMSE = 9,82 µg/m³`). Xem chi tiết tại `ket_qua/doi_chieu_mo_phong/` và [notebook mô phỏng](notebooks/2.0-mo-phong-pm25.ipynb).

Tra đáp số chính ở `tom_tat.json`. Sáu bảng của phần mở rộng là `06_ty_le_vuot_nguong_WHO`, `07_vuot_nguong_nhom_gio_thang`, `08_vuot_nguong_nhom_gio`, `09_dot_o_nhiem`, `10_dot_o_nhiem_theo_nam` và `11_xep_hang_thang`. Bốn hình tương ứng là `09_ty_le_vuot_nguong_WHO.png`, `10_vuot_nguong_nhom_gio.png`, `11_do_dai_dot_o_nhiem.png` và `12_trung_vi_pm25_theo_thang.png`.

## Moi truong

Đã kiểm tra các hàm phân tích, biểu đồ và mô phỏng trên **Windows 11, Python 3.13.7**. Dự án dùng pandas và NumPy để xử lý dữ liệu, Matplotlib để vẽ, PyYAML để đọc cấu hình, gdown để tải dữ liệu, scikit-learn cho phần mô phỏng Random Forest và pytest để kiểm thử. Các phiên bản thư viện của nhóm nằm trong `requirements.txt`.
