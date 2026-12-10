"""Nhập ngày cần dự báo và in nồng độ PM2.5 cho ngày đó."""
from pathlib import Path
from .lam_sach import BoLamSach

import joblib
import pandas as pd

from .mo_hinh import DATE, MET, cau_hinh_chinh, du_doan, lich


def main():
    goc = Path(__file__).resolve().parents[2]
    cfg = cau_hinh_chinh()
    duong_dan = cfg["duong_dan"]

    # Nạp mô hình đã huấn luyện
    tep_mo_hinh = goc / duong_dan["thu_muc_ket_qua"] / "mo_hinh" / "demo.joblib"
    goi_mo_hinh = joblib.load(tep_mo_hinh)

    # Đọc khí tượng lịch sử để có đủ cửa sổ khi dự báo đầu năm
    cot = [DATE, *MET]
    tep_lich_su = goc / duong_dan["tep_ngay_sach"]
    lich_su = lich(pd.read_csv(tep_lich_su, usecols=cot))
    tep_waqi = input(
      "Đường dẫn CSV WAQI để bổ sung lịch sử (Enter để bỏ qua): "
    ).strip().strip('"')

    if tep_waqi:
      khi_tuong_moi = doc_khi_tuong_waqi(tep_waqi, cfg)

      # Giữ lịch sử cũ, chỉ nối thêm những ngày sau ngày cuối đã có
      ngay_cuoi = lich_su.index.max()
      phan_moi = khi_tuong_moi.loc[khi_tuong_moi.index > ngay_cuoi]
      lich_su = pd.concat([lich_su, phan_moi]).sort_index().asfreq("D")

    print(f"Lịch sử khí tượng hiện có đến: {lich_su.index.max():%d/%m/%Y}")

    ngay_can_du_bao = pd.Timestamp(
        input("Bạn muốn dự báo PM2.5 cho ngày nào (YYYY-MM-DD)? ").strip()
    )

    ngay_cuoi_lich_su = lich_su.index.max()
    ngay_phat = min(ngay_can_du_bao - pd.Timedelta(days=1), ngay_cuoi_lich_su)
    so_ngay = (ngay_can_du_bao - ngay_phat).days

    if not 1 <= so_ngay <= 3:
        print(f"Dữ liệu hiện có đến {ngay_cuoi_lich_su:%d/%m/%Y}. "
              "Mô hình chỉ dự báo trước tối đa 3 ngày.")
        return

    ket_qua = du_doan(goi_mo_hinh, lich_su, ngay_phat)
    dong = ket_qua[so_ngay - 1]

    print(f"Ngày phát dự báo: {ngay_phat:%d/%m/%Y}")
    print(f"PM2.5 dự báo ngày {dong['ngay_dich']}: {dong['pm25']:.2f} µg/m³")

def doc_khi_tuong_waqi(tep_csv, cfg):
    """Đọc CSV WAQI gốc và lấy bốn biến khí tượng theo ngày của Hà Nội."""
    cac_bang = []

    for khoi in pd.read_csv(tep_csv, comment="#", dtype=str, chunksize=200_000):
        dung_nuoc = khoi["Country"] == cfg["waqi"]["quoc_gia"]
        dung_thanh_pho = khoi["City"] == cfg["waqi"]["thanh_pho"]
        ha_noi = khoi.loc[dung_nuoc & dung_thanh_pho]

        if not ha_noi.empty:
            cac_bang.append(ha_noi)

    if not cac_bang:
        raise ValueError("Không tìm thấy dữ liệu Hà Nội trong CSV.")

    du_lieu = pd.concat(cac_bang, ignore_index=True)
    sach = BoLamSach().thuc_hien(du_lieu)

    # Chuyển mỗi chỉ tiêu khí tượng thành một cột
    bang = sach.pivot(index="Date", columns="Specie", values="median")
    bang = bang.rename(columns={"wind-speed": "wind_speed"})

    thieu = [cot for cot in MET if cot not in bang.columns]
    if thieu:
        raise ValueError(f"CSV thiếu các biến khí tượng: {thieu}")

    bang = bang[MET].rename_axis(DATE).reset_index()
    return lich(bang)
if __name__ == "__main__":
    main()
