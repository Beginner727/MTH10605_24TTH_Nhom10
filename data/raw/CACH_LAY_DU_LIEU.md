# Cách lấy dữ liệu thô

[Thư mục Data_Python trên Google Drive](https://drive.google.com/drive/folders/1iA2pz3Y80qbgAjzRh0qonrFAXW0STk0w)

Bộ gồm 5 JSON OpenAQ và 5 CSV WAQI. Tổng dung lượng 638.444.710 byte.

## Cách 1:
Tải trực tiếp từ Google Drive vào `data/raw/`.

## Cách 2:
Từ thư mục gốc dự án, cài phụ thuộc trong `requirements.txt` rồi chạy:

```powershell
.\.venv\Scripts\python.exe chay.py --tai-du-lieu
```

Lệnh tải tệp thiếu hoặc sai vào `data/raw/`. Chỉ chạy khảo sát hoặc làm sạch sau khi xác minh đủ 10/10 tệp.

| Tệp | Kích thước (byte) | SHA-256 | Link |
|---|---:|---|---|
| `openaq_7441_2020.json` | 6374530 | `f2c5d0de478f23744ef0efa25935346dd6cfa8ecce18e29a7a93d5d96957977b` | [Google Drive](https://drive.google.com/file/d/10rly0as61L-BNpWYYGTApSbQ1INGESTF/view) |
| `openaq_7441_2021.json` | 6173751 | `367945c01eefbf459dde713c293fe837c7dc14d0b386868d9958cfc61b861c1a` | [Google Drive](https://drive.google.com/file/d/1owodyiCC7ahVnEqL1fiMvtNahGwmiUA5/view) |
| `openaq_7441_2022.json` | 6564944 | `597905a41752c5ba3b85cf879adec6fd646a93f413b76abb127ebf126576063c` | [Google Drive](https://drive.google.com/file/d/15rnr-ZEmFmeau614bWKfBsoRFWoeO1b1/view) |
| `openaq_7441_2023.json` | 5157656 | `ab30e19565fafa2046479dbc1b6d387857a31b0c42de718413a4a57cd366cce2` | [Google Drive](https://drive.google.com/file/d/1xZVjJExTv53nQWjlnudc9tZsi74thsaa/view) |
| `openaq_7441_2024.json` | 6774736 | `677ccc24c328401bc417d7112d58e7c958c50ffb07c7bb84372c6c5cc8f41383` | [Google Drive](https://drive.google.com/file/d/12s8EM47ACW6wfpRK67dPGTl-ZUhitJP1/view) |
| `waqi-covid19-airqualitydata-2020.csv` | 125817056 | `3720ba6e1a0abf0b8ead779e1c7b5f59b129f6c4c0ab708c1c7b5b56a09b6151` | [Google Drive](https://drive.google.com/file/d/1i8n61tpFEc7Lx8maZf-vTpRbF4UPZ7sS/view) |
| `waqi-covid19-airqualitydata-2021.csv` | 124204606 | `8ece807d04432ac354876d59eacffd0337d98d111a386230f912627921dd02ea` | [Google Drive](https://drive.google.com/file/d/1EQ97xTUXzWoZbMzxabjn8Ytu_eYWXvCc/view) |
| `waqi-covid19-airqualitydata-2022.csv` | 122555417 | `f5ef454c5d035e83228c66c1ec144c88c795d65fc278b9a6aad4307b4602cc1f` | [Google Drive](https://drive.google.com/file/d/1W1amq2W_aTuqcLSH-8Jf5TWIW7UgXcLn/view) |
| `waqi-covid19-airqualitydata-2023.csv` | 120451163 | `d05b1cdb4ecaa8e3bc415b74c0b6ee2d6bbef7879c8e51046738242b00b08665` | [Google Drive](https://drive.google.com/file/d/1ntXjgbf6UEY11k-7EhCpet3sXkUgzG71/view) |
| `waqi-covid19-airqualitydata-2024.csv` | 114370851 | `7e0ab80532bc24486748d09c3073e56fb4c97675dcb492b17c6ce4f03cba41c1` | [Google Drive](https://drive.google.com/file/d/1ja-YyhFYJh3qPeV7H9eyHoeljr9_lFjq/view) |

