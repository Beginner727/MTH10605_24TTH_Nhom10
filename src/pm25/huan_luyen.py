"""Huấn luyện và đánh giá các mô hình dự báo PM2.5."""

from pathlib import Path

import numpy as np
import pandas as pd

from .mo_hinh import Modele, cau_hinh_chinh, chia_ky, config, cua_so, doc_du_lieu


def huan_luyen(ten="RF", che_do="khi_tuong", dung_pca=False, ky="validation"):
    """Huấn luyện một mô hình và đo sai số cho từng ngày dự báo."""

    # 1. Đọc cấu hình và bảng ngày
    goc = Path(__file__).resolve().parents[2]
    cfg = cau_hinh_chinh(goc / "cau_hinh.yaml")
    c = config(cfg)

    tep_ngay = goc / cfg["duong_dan"]["tep_ngay_sach"]
    nguong_gio = cfg["phan_tich"]["so_gio_hop_le_toi_thieu"]
    b = doc_du_lieu(tep_ngay, nguong_gio)

    # 2. Tạo cửa sổ dữ liệu đầu vào
    x, ok, _ = cua_so(b, che_do, c["window"])

    # 3. Chọn thời điểm kết thúc huấn luyện
    if ky == "validation":
        cuoi_train = c["train_end"]       # Học đến hết 2022
    elif ky == "test":
        cuoi_train = c["validation"][1]  # Học lại đến hết 2023
    else:
        raise ValueError("Kỳ đánh giá phải là validation hoặc test.")

    # 4. Chọn các mẫu huấn luyện và các mẫu để đánh giá
    train, y = chia_ky(b, ok, c["train_start"], cuoi_train)

    dau_ky, cuoi_ky = c[ky]
    danh_gia, _ = chia_ky(b, ok, dau_ky, cuoi_ky)

    if not train.any() or not danh_gia.any():
        raise ValueError("Không đủ mẫu huấn luyện hoặc đánh giá.")

    # 5. Huấn luyện, sau đó dự báo trên tập đánh giá
    mo_hinh = Modele(ten, dung_pca, c)
    mo_hinh.fit(x[train], y[train])

    thuc_do = y[danh_gia]
    du_bao = mo_hinh.predict(x[danh_gia])

    # 6. Đối chiếu với số đo thật cho từng ngày t+1, t+2, t+3
    ket_qua = []
    for i in range(3):
        sai_so = du_bao[:, i] - thuc_do[:, i]

        ket_qua.append({
            "ky": ky,
            "mo_hinh": ten,
            "che_do": che_do,
            "pca": dung_pca,
            "so_ngay_du_bao_truoc": i + 1,
            "so_mau": len(sai_so),
            "MAE": np.abs(sai_so).mean(),
            "RMSE": np.sqrt((sai_so ** 2).mean()),
        })

    return pd.DataFrame(ket_qua)
