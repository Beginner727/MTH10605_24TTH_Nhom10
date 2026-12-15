# Từ điển dữ liệu — Dự án Phân tích PM2.5 và Tốc độ gió tại Hà Nội (2020–2024)

## 1. Bảng OpenAQ sau làm phẳng và làm sạch (`data/interim/openaq_gio_sach.csv`)
Nguồn gốc: REST API OpenAQ v3, trạm `7441` (*US Diplomatic Post: Hanoi*, cảm biến `21632`), giấy phép `US Public Domain`.Dữ liệu còn được phân phối qua Google Drive kèm SHA-256. Tổng số dòng thô: `39.906`; sau làm sạch: `35.513`.

| Tên cột | Kiểu dữ liệu | Đơn vị | Miền giá trị thực tế | Ý nghĩa |
| :--- | :--- | :--- | :--- | :--- |
| `thoi_gian_utc` | `string` (ISO-8601) | UTC | `2020-01-01T00:00:00Z` – `2024-12-31T23:00:00Z` | Mốc bắt đầu khung giờ quan trắc theo chuẩn UTC (khóa duy nhất). |
| `thoi_gian_dia_phuong` | `string` (ISO-8601) | UTC+07:00 | `2020-01-01T07:00:00+07:00` – `2025-01-01T06:00:00+07:00` | Mốc giờ địa phương tại Hà Nội. |
| `pm25` | `float64` | `µg/m³` | `0.00` – `333.00` | Nồng độ khối lượng bụi mịn PM2.5 trung bình giờ hợp lệ. |
| `tham_so` | `string` | Không thứ nguyên | `"pm25"` | Tên chỉ tiêu quan trắc chuẩn của OpenAQ. |
| `don_vi` | `string` | Không thứ nguyên | `"µg/m³"` | Đơn vị đo nồng độ sau chuẩn hóa. |
| `co_loi` | `bool` | Cờ logic | `False` (trong bảng sạch) | Cờ cảnh báo chất lượng phép đo (`flagInfo.hasFlags` từ OpenAQ). |
| `sensor_id` | `int64` | Định danh | `21632` | Mã định danh cảm biến PM2.5 tại trạm. |
| `location_id` | `int64` | Định danh | `7441` | Mã định danh địa điểm trạm quan trắc trên OpenAQ. |

## 2. Bảng WAQI sau làm sạch (`data/interim/waqi_ngay_sach.csv`)
Nguồn gốc: Bộ dữ liệu WAQI COVID-19 Air Quality (`Country = VN`, `City = Hanoi`). Tổng số dòng thô tại Hà Nội: `22.262`; sau chuẩn hóa danh mục và khử trùng: `20.948`.

| Tên cột | Kiểu dữ liệu | Đơn vị | Miền giá trị thực tế | Ý nghĩa |
| :--- | :--- | :--- | :--- | :--- |
| `Date` | `string` (`YYYY-MM-DD`) | Ngày UTC | `2019-12-30` – `2025-01-05` | Ngày tổng hợp quan trắc (khóa ghép cùng `Country`, `City`, `Specie`). |
| `Country` | `string` | Mã ISO-2 | `"VN"` | Mã quốc gia theo chuẩn ISO 3166-1 alpha-2. |
| `City` | `string` | Không thứ nguyên | `"Hanoi"` | Tên thành phố quan trắc. |
| `Specie` | `string` | Không thứ nguyên | `"wind-speed"`, `"temperature"`, `"humidity"`, `"pressure"`, `"dew"`, ... | Tên biến khí tượng hoặc chất ô nhiễm đã chuẩn hóa dấu gạch nối. |
| `count` | `float64` | Số mẫu | `2.00` – `72.00` | Tổng số phép đo thành phần dùng để tổng hợp trong ngày. |
| `min` | `float64` | Theo `Specie` | Phụ thuộc từng biến | Giá trị nhỏ nhất ghi nhận trong ngày. |
| `max` | `float64` | Theo `Specie` | Phụ thuộc từng biến | Giá trị lớn nhất ghi nhận trong ngày. |
| `median` | `float64` | Theo `Specie` | Phụ thuộc từng biến | Giá trị trung vị trong ngày (dùng làm giá trị đại diện ngày cho khí tượng). |
| `variance` | `float64` | Bình phương đơn vị `Specie` | `>= 0.00` | Phương sai các phép đo trong ngày (nhân hệ số theo quy ước WAQI). |

> **Lưu ý về sự khác biệt đơn vị PM2.5 giữa hai nguồn**: Biến `Specie == "pm25"` có sẵn trong WAQI (`11.00` – `242.00`) là **chỉ số US AQI quy đổi**, không phải nồng độ khối lượng `µg/m³`. Vì vậy dự án chỉ trích xuất 5 biến khí tượng từ WAQI và lấy nồng độ PM2.5 thực tế theo giờ (`µg/m³`) từ OpenAQ.

## 3. Bảng ngày UTC bàn giao cho Phân tích và Dự báo (`data/processed/ngay.csv`)
Số dòng: 1.827 dòng (đủ 100% chuỗi ngày lịch liên tục từ 2020-01-01 đến 2024-12-31, giữ nguyên NaN ở ngày khuyết để đo độ phủ mẫu và bảo toàn tính liên tục khi xác định các đợt vượt ngưỡng WHO).

| Tên cột | Kiểu dữ liệu | Đơn vị | Miền giá trị thực tế (`2020–2024`) | Ý nghĩa |
| :--- | :--- | :--- | :--- | :--- |
| `ngay` | `string` (`YYYY-MM-DD`) | Ngày UTC | `2020-01-01` – `2024-12-31` | Khóa ngày lịch duy nhất (`1.827` ngày). |
| `pm25_trung_binh` | `float64` | `µg/m³` | `1.00` – `202.33` (`NaN` ở `226` ngày mất tín hiệu cả ngày) | Trung bình cộng các giờ PM2.5 hợp lệ trong ngày UTC. |
| `so_gio_hop_le` | `int64` | Giờ/ngày | `0` – `24` (`1.468` ngày đạt `>= 18` giờ; `1.449` ngày đạt `>= 18` giờ và có gió) | Số khung giờ PM2.5 hợp lệ trong ngày UTC. |
| `dew` | `float64` | `°C` | `-3.00` – `28.50` (`NaN` ở `21` ngày) | Nhiệt độ điểm sương trung vị ngày tại Hà Nội. |
| `humidity` | `float64` | `%` | `29.00` – `100.00` (`NaN` ở `20` ngày) | Độ ẩm tương đối trung vị ngày tại Hà Nội. |
| `pressure` | `float64` | `hPa` | `993.50` – `1031.00` (`NaN` ở `20` ngày) | Áp suất khí quyển trung vị ngày tại Hà Nội. |
| `temperature` | `float64` | `°C` | `9.00` – `36.50` (`NaN` ở `20` ngày) | Nhiệt độ không khí trung vị ngày tại Hà Nội. |
| `wind_speed` | `float64` | `m/s` | `0.70` – `9.70` (`NaN` ở `20` ngày) | Tốc độ gió trung vị ngày tại Hà Nội. |

## 4. Bảng hợp nhất theo giờ (`data/processed/gio_hop_nhat.csv`) & Bảng khóa không khớp (`data/interim/khoa_khong_khop.csv`)
- **`data/processed/gio_hop_nhat.csv`** (`35.513` dòng, `14` cột): Ghép từng bản ghi giờ hợp lệ của OpenAQ với khóa `ngay` và 5 biến khí tượng ngày tương ứng từ WAQI (`dew`, `humidity`, `pressure`, `temperature`, `wind_speed`).
- **`data/interim/khoa_khong_khop.csv`** (`246` dòng, `5` cột): Đối soát các ngày lệch khóa giữa hai nguồn trong giai đoạn `2020–2024`, gồm các cột `ngay`, `so_gio_hop_le`, `pm25_trung_binh`, `wind_speed` và `loai_lech` (`"co_pm25_thieu_gio"` hoặc `"co_gio_thieu_pm25"`).
