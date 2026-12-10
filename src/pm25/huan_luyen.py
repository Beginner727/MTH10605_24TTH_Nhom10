"""Huấn luyện dự báo ba ngày, xuất kết quả đánh giá và lưu mô hình cho web."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .mo_hinh import Modele, cau_hinh_chinh, chia_ky, config, cua_so, doc_du_lieu

GOC = Path(__file__).resolve().parents[2]
TEN_MO_HINH = ("GB", "RF", "MLP", "CNN")
CHE_DO = ("khi_tuong", "co_pm")


def doc_dau_vao():
    """Lấy bảng ngày, tham số dự báo và đường dẫn xuất kết quả."""
    cfg = cau_hinh_chinh(GOC / "cau_hinh.yaml")
    duong_dan = cfg["duong_dan"]
    b = doc_du_lieu(GOC / duong_dan["tep_ngay_sach"],
                    cfg["phan_tich"]["so_gio_hop_le_toi_thieu"])
    return b, config(cfg), duong_dan


def danh_gia(b, c, ten, che_do, dung_pca, ky, thu_muc):
    """Học trên quá khứ và đối chiếu ba dự báo với ba ngày thực đo."""
    if che_do not in CHE_DO or ky not in ("validation", "test"):
        raise ValueError("Kiểm tra lại chế độ đầu vào và kỳ đánh giá.")
    x, ok, _ = cua_so(b, che_do, c["window"])
    cuoi_train = c["train_end"] if ky == "validation" else c["validation"][1]
    train, y = chia_ky(b, ok, c["train_start"], cuoi_train)
    mau, _ = chia_ky(b, ok, *c[ky])
    if not train.any() or not mau.any():
        raise ValueError("Không đủ mẫu huấn luyện hoặc đánh giá.")

    model = Modele(ten, dung_pca, c)
    model.fit(x[train], y[train])
    pred = model.predict(x[mau])
    ngay_phat = b.index[mau]
    ty_le = np.nan
    if dung_pca:
        ty_le = model.pre.named_steps["pca"].explained_variance_ratio_.sum()

    diem = []
    chi_tiet = []
    for i in range(3):
        h = i + 1
        thuc = y[mau, i]
        loi = pred[:, i] - thuc
        diem.append({
            "ky": ky, "mo_hinh": ten, "che_do": che_do, "pca": dung_pca,
            "so_ngay_du_bao_truoc": h, "so_mau": len(loi),
            "MAE": np.abs(loi).mean(), "RMSE": np.sqrt((loi ** 2).mean()),
            "so_chieu_truoc": model.d0, "so_chieu_sau": model.d1,
            "phuong_sai_giu_lai": ty_le,
        })
        chi_tiet.append(pd.DataFrame({
            "ngay_phat": ngay_phat, "ngay_dich": ngay_phat + pd.Timedelta(days=h),
            "so_ngay_du_bao_truoc": h, "thuc_do": thuc, "du_bao": pred[:, i],
        }))

    thu_muc.mkdir(parents=True, exist_ok=True)
    nhan = "co_pca" if dung_pca else "khong_pca"
    ten_tep = f"{ky}_{che_do}_{ten}_{nhan}.csv"
    bang = pd.DataFrame(diem)
    du_bao = pd.concat(chi_tiet).sort_values(["ngay_phat", "ngay_dich"])
    du_bao.to_csv(thu_muc / f"du_bao_{ten_tep}", index=False, encoding="utf-8-sig")
    bang.to_csv(thu_muc / f"sai_so_{ten_tep}", index=False, encoding="utf-8-sig")
    return bang


def huan_luyen(ten="RF", che_do="khi_tuong", dung_pca=False, ky="validation"):
    """Chạy một cấu hình; trả bảng sai số và xuất hai CSV."""
    b, c, path = doc_dau_vao()
    return danh_gia(b, c, ten, che_do, dung_pca, ky, GOC / path["thu_muc_bang"])


def huan_luyen_tat_ca():
    """So sánh theo validation, đánh giá test rồi học lại mô hình khí tượng cho web."""
    b, c, path = doc_dau_vao()
    thu_muc = GOC / path["thu_muc_bang"]
    cac_bang = []
    for ky in ("validation", "test"):
        for che_do in CHE_DO:
            for ten in TEN_MO_HINH:
                for pca in (False, True):
                    bang = danh_gia(b, c, ten, che_do, pca, ky, thu_muc)
                    cac_bang.append(bang)
        if ky == "validation":
            valid = pd.concat(cac_bang)
            # Web nhận CSV khí tượng. Chọn theo MAE trung bình của cả ba ngày đích.
            ung_vien = valid.loc[valid["che_do"] == "khi_tuong"]
            ten_web, pca_web = ung_vien.groupby(["mo_hinh", "pca"])["MAE"].mean().idxmin()

    tong = pd.concat(cac_bang, ignore_index=True)
    tong.to_csv(thu_muc / "sai_so_tong_hop.csv", index=False, encoding="utf-8-sig")
    x, ok, features = cua_so(b, "khi_tuong", c["window"])
    cuoi = c["test"][1]
    train, y = chia_ky(b, ok, c["train_start"], cuoi)
    model = Modele(ten_web, bool(pca_web), c).fit(x[train], y[train])
    goi = dict(model=model, name=ten_web, pca=bool(pca_web), mode="khi_tuong",
               window=c["window"], train_end=cuoi, features=features, seed=c["seed"])
    dich = GOC / path["thu_muc_ket_qua"] / "mo_hinh"
    dich.mkdir(parents=True, exist_ok=True)
    joblib.dump(goi, dich / "demo.joblib", compress=3)
    return tong
