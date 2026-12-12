"""Vẽ hai hình dự báo từ các CSV do huan_luyen.py xuất."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .mo_hinh import cau_hinh_chinh

GOC = Path(__file__).resolve().parents[2]


def ve_du_bao_thuc_do(tep_csv, tep_hinh, so_ngay=1):
    """Đối chiếu dự báo với thực đo trên cùng ngày đích."""
    b = pd.read_csv(tep_csv, parse_dates=["ngay_dich"])
    b = b.loc[b.so_ngay_du_bao_truoc == so_ngay]
    if b.empty:
        raise ValueError("Thiếu dữ liệu cho chân trời đã chọn.")
    b = b.set_index("ngay_dich").sort_index().asfreq("D")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(b.index, b.thuc_do, label="Thực đo", color="#303030")
    ax.plot(b.index, b.du_bao, label="Dự báo", color="#127b85")
    ax.set(xlabel="Ngày đích", ylabel="PM2.5 (µg/m³)",
           title=f"PM2.5 tại Hà Nội · dự báo trước {so_ngay} ngày")
    ax.legend()
    fig.tight_layout()
    fig.savefig(tep_hinh, dpi=180)
    plt.close(fig)


def ve_so_sanh_pca(bang, tep_hinh, ten, che_do, ky):
    """So sánh MAE của cùng mô hình ở ba chân trời khi bật và tắt PCA."""
    b = bang.loc[(bang.mo_hinh == ten) & (bang.che_do == che_do) & (bang.ky == ky)]
    diem = b.pivot(index="so_ngay_du_bao_truoc", columns="pca", values="MAE")
    diem = diem.reindex(index=[1, 2, 3], columns=[False, True])
    if diem.isna().any().any():
        raise ValueError("Cần kết quả của cả hai cấu hình PCA ở đủ ba chân trời.")
    diem.columns = ["Không PCA", "Có PCA"]
    ax = diem.plot.bar(rot=0, color=["#236878", "#cf773f"])
    ax.set(xlabel="Số ngày dự báo trước", ylabel="MAE (µg/m³)",
           title=f"{ten} · {che_do} · {ky}")
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(tep_hinh, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mo-hinh", choices=["RF", "GB", "MLP", "CNN"], default="RF")
    parser.add_argument("--che-do", choices=["khi_tuong", "co_pm"], default="khi_tuong")
    parser.add_argument("--ky", choices=["validation", "test"], default="test")
    parser.add_argument("--ngay", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--pca", action="store_true")
    a = parser.parse_args()
    cfg = cau_hinh_chinh()["duong_dan"]
    bang = GOC / cfg["thu_muc_bang"]
    hinh = GOC / cfg["thu_muc_hinh"]
    hinh.mkdir(parents=True, exist_ok=True)
    nhan = f"{a.ky}_{a.che_do}_{a.mo_hinh}"
    pca = "co_pca" if a.pca else "khong_pca"
    ve_du_bao_thuc_do(bang / f"du_bao_{nhan}_{pca}.csv",
                      hinh / f"thuc_do_{nhan}_{pca}_{a.ngay}.png", a.ngay)
    ve_so_sanh_pca(pd.read_csv(bang / "sai_so_tong_hop.csv"),
                   hinh / f"pca_{nhan}.png", a.mo_hinh, a.che_do, a.ky)
    print(hinh)


if __name__ == "__main__":
    main()
