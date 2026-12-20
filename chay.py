"""Diem vao dong lenh cua du an PM2.5."""

import argparse
import logging
import sys
import json
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pm25.bieu_do import BieuDo
from pm25.bieu_do_suc_khoe import ve_bieu_do
from pm25.phan_tich import PhanTich
from pm25.phan_tich_suc_khoe import PhanTichSucKhoe

from pm25.cau_hinh import CauHinh  # noqa: E402
from pm25.lam_sach import BoHopNhatDuLieu, BoLamSach  # noqa: E402
from pm25.lop_co_so import LoiNapDuLieuError, LoiPM25Error  # noqa: E402
from pm25.nap import (  # noqa: E402
    TRANG_THAI_DAT,
    NapOpenAQ,
    NapWAQI,
    kiem_tra_du_lieu_tho,
    tai_du_lieu_tu_drive,
)


def _chay_tai_du_lieu(cfg: CauHinh) -> None:
    """Tai bo du lieu va in trang thai cua tung tep."""
    ket_qua = tai_du_lieu_tu_drive(cfg)
    for tep, trang_thai in ket_qua.items():
        print(f"{tep.name}: {trang_thai}")
        logging.info("%s: %s", tep.name, trang_thai)
    so_dat = list(ket_qua.values()).count(TRANG_THAI_DAT)
    print(f"{so_dat}/{len(ket_qua)} tep dat.")
    if so_dat != len(ket_qua):
        raise LoiNapDuLieuError("Chay lai tai-du-lieu de tai bo sung cac tep tren.")


def _chay_nap(cfg: CauHinh) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Xac minh va doc dung cac tep cuc bo trong danh sach chuan."""
    ket_qua = kiem_tra_du_lieu_tho(cfg)
    loi_tep = [
        f"{tep.name} ({trang_thai})"
        for tep, trang_thai in ket_qua.items()
        if trang_thai != TRANG_THAI_DAT
    ]
    if loi_tep:
        raise LoiNapDuLieuError(
            "Tep chua dat: " + ", ".join(loi_tep) + ". Chay lai tai-du-lieu."
        )

    tep_openaq = sorted(tep for tep in ket_qua if tep.suffix == ".json")
    tep_waqi = sorted(tep for tep in ket_qua if tep.suffix == ".csv")
    if not tep_openaq or not tep_waqi:
        raise LoiNapDuLieuError("Can ca tep JSON OpenAQ va tep CSV WAQI.")
    oaq_tho = pd.concat([NapOpenAQ(tep).doc() for tep in tep_openaq], ignore_index=True)
    waqi_tho = pd.concat(
        [NapWAQI(tep, cau_hinh=cfg).doc() for tep in tep_waqi], ignore_index=True
    )
    logging.info("Nap OpenAQ: %d dong; WAQI: %d dong.", len(oaq_tho), len(waqi_tho))
    return oaq_tho, waqi_tho


def _chay_lam_sach(cfg: CauHinh, oaq_tho, waqi_tho) -> dict:
    """Nap hai nguon cuc bo, lam sach, hop nhat va ghi cac bang."""
    bo_lam_sach = BoLamSach(cfg)
    oaq_sach = bo_lam_sach.thuc_hien(oaq_tho)
    waqi_sach = bo_lam_sach.thuc_hien(waqi_tho)

    logging.info("OpenAQ: %d dong tho, %d dong sach.", len(oaq_tho), len(oaq_sach))
    logging.info("WAQI: %d dong tho, %d dong sach.", len(waqi_tho), len(waqi_sach))
    cac_tep = BoHopNhatDuLieu(cfg).luu_ket_qua(oaq_sach, waqi_sach)
    for tep in cac_tep.values():
        logging.info("Da ghi %s", tep)
        
    dem_oaq = bo_lam_sach.thong_ke(oaq_tho, oaq_sach)
    dem_waqi = bo_lam_sach.thong_ke(waqi_tho, waqi_sach)
    tong = {}
    for ten in dem_oaq:
        tong[ten] = int(dem_oaq[ten] + dem_waqi[ten])
        
    return {
        "so_dong_tho": len(oaq_tho) + len(waqi_tho),
        "so_dong_sach": len(oaq_sach) + len(waqi_sach),
        "thong_ke_lam_sach": tong,
    }

def _phan_tich(ngay, cfg):
    """Phan tich du lieu va luu vao CSV va ve bieu do"""
    pt = PhanTich(ngay, cfg)
    nhom = pt.phan_nhom_ngay()
    bang = {
        "thang_pm25": pt.bang_thang(),
        "nhom_ngay": nhom,
        "khi_tuong_nhom": pt.khi_tuong_nhom(),
        "thang_chenh_lech_lon": pt.thang_chenh_lech_lon(),
        "do_nhay": pt.do_nhay(),
    }
    bang.update(PhanTichSucKhoe(pt).tong_hop(nhom))
    return pt, bang

def _luu_bang(bang, thu_muc):
    """Luu ket qua phan tich vao ket_qua/bang/"""
    folder = Path(thu_muc)
    folder.mkdir(parents=True, exist_ok=True)
    tep_bang = []
    ten_bang = {
        "nguong": "ty_le_vuot_nguong_WHO",
        "gio_thang": "vuot_nguong_nhom_gio_thang",
        "gio_tong_hop": "vuot_nguong_nhom_gio",
        "dot": "dot_o_nhiem",
        "dot_nam": "dot_o_nhiem_theo_nam",
    }
    for stt, (ten, df) in enumerate(bang.items(), start=1):
        ten_file = ten_bang.get(ten, ten)
        tep = folder / f"{stt:02d}_{ten_file}.csv"
        df.to_csv(tep, index=False, encoding="utf-8-sig")
        tep_bang.append(tep.as_posix())
    return tep_bang

def _ket_qua_chinh(pt, bang, moc):
    """Tong hop ket qua va luu vao tom_tat.json"""
    ket_qua = pt.tra_loi()
    thang_lon = bang["thang_chenh_lech_lon"]
    ket_qua["so_thang_chenh_lech_lon"] = int(thang_lon["thang"].nunique())
    for bien, nhom in thang_lon.groupby("bien"):
        delta = nhom["chenh_lech_yeu_tru_manh"].median()
        if pd.notna(delta):
            ket_qua[f"chenh_{bien}"] = float(delta)

    tong = bang["nguong"].set_index(["ky", "nguong"]).loc[("toan_ky", moc)]
    gio = bang["gio_tong_hop"].set_index("nguong").loc[moc]
    dot = bang["dot"]
    thang = bang["xep_hang_thang"].iloc[0]
    
    ket_qua.update({
        "nguong_pm25": moc,
        "so_ngay_du_pm25": int(tong["hop_le"]),
        "so_ngay_vuot": int(tong["so_ngay_vuot"]),
        "ty_le_vuot_pct": float(tong["ty_le_pct"]),
        "tb_chenh_diem_pct": float(gio["tb_chenh_diem_pct"]),
        "so_dot": len(dot),
        "dot_dai_nhat_ngay": int(dot["so_ngay"].max()) if len(dot) else 0,
        "thang_dung_dau": int(thang["thang"]),
        "so_ngay_hop_le_thang_dau": int(thang["hop_le"]),
        "so_ngay_vuot_thang_dau": int(thang["so_ngay_vuot"]),
        "trung_vi_pm_thang_dau": float(thang["trung_vi_pm"]),
    })
    return ket_qua


def _chay(cfg, buoc):
    bat_dau = time.monotonic()
    dd = cfg["duong_dan"]
    if buoc in ("nap", "lam-sach", "tat-ca"):
        oaq, waqi = _chay_nap(cfg)
        if buoc in ("nap", "tat-ca"):
            print("[xong] nap")
        if buoc == "nap":
            return
        thong_ke = _chay_lam_sach(cfg, oaq, waqi)
        print("[xong] lam-sach")
        if buoc == "lam-sach":
            return

    ngay = pd.read_csv(dd["tep_ngay_sach"])
    pt, bang = _phan_tich(ngay, cfg)
    if buoc in ("phan-tich", "tat-ca"):
        tep_bang = _luu_bang(bang, dd["thu_muc_bang"])
        logging.info("Da ghi %d bang vao %s", len(tep_bang), dd["thu_muc_bang"])
        print("[xong] phan-tich")
        if buoc == "phan-tich":
            return

    hinh = BieuDo(ngay, cfg).ve_tat_ca(dd["thu_muc_hinh"])
    hinh.extend(ve_bieu_do(bang, cfg))
    logging.info("Da ghi %d hinh vao %s", len(hinh), dd["thu_muc_hinh"])
    print("[xong] bieu-do")
    if buoc == "tat-ca":
        rf = _chay_mo_phong_rf(cfg)
        ket_qua = _ket_qua_chinh(pt, bang, cfg["suc_khoe"]["nguong_chinh"])
        ket_qua.update(_tom_tat_rf(rf))
        mac_dinh = Path(dd["thu_muc_ket_qua"]) / "doi_chieu_mo_phong"
        thu_muc_rf = Path(dd.get("thu_muc_mo_phong_rf", mac_dinh))
        for ten in (
            "tuong_quan_pearson.csv", "so_sanh_mo_phong.csv",
            "kiem_chung_chuoi_thoi_gian.csv", "mo_phong_theo_ngay.csv",
        ):
            tep_bang.append((thu_muc_rf / ten).as_posix())
        print("[xong] mo-phong-RF")
        du_an = cfg["du_an"]
        bao_cao = {
            "nhom": du_an["nhom"], "thanh_vien": du_an["thanh_vien"],
            "cau_hoi": du_an["cau_hoi"], "nguon_du_lieu": du_an["nguon_du_lieu"],
            **thong_ke,
            "ket_qua": ket_qua,
            "hinh": [tep.as_posix() for tep in hinh], "bang": tep_bang,
            "seed": cfg.seed, "phien_ban_python": 	sys.version.split()[0],
            "thoi_gian_chay_giay": round(time.monotonic() - bat_dau, 3),
        }
        tep = Path(dd["tom_tat"])
        tep.parent.mkdir(parents=True, exist_ok=True)
        tep.write_text(json.dumps(bao_cao, ensure_ascii=False, allow_nan=False,
                                  indent=2), encoding="utf-8")
        print("[xong] tat-ca")
        
def _tom_tat_rf(rf: dict) -> dict[str, str | int | float]:
    """Lay chi so cua kich ban da chon bang kiem chung cheo tren tap huan luyen."""
    chon = rf["kich_ban_chon"]
    cv = rf["bang_cv"].set_index("kich_ban")
    bang = rf["bang_ket_qua"].set_index("kich_ban")
    moc = float(bang.at["KB0", "rmse_kd"])
    rmse = float(bang.at[chon, "rmse_kd"])
    tom_tat = {
        "kich_ban_rf": str(chon),
        "nam_kiem_dinh": int(rf["nam_kiem_dinh"]),
        "so_ngay_huan_luyen": int(rf["so_ngay_hl"]),
        "so_ngay_kiem_dinh": int(rf["so_ngay_kd"]),
        "rmse_cv": round(float(cv.at[chon, "rmse_cv"]), 3),
        "rmse_kb0": round(moc, 3),
        "rmse_kiem_dinh": round(rmse, 3),
        "mape_kiem_dinh": round(float(bang.at[chon, "mape_kd"]), 3),
    }
    # Khong the tinh ty le giam neu sai so cua moc co so bang 0.
    if moc > 0:
        tom_tat["muc_giam_rmse_pct"] = round(100 * (moc - rmse) / moc, 1)
    return tom_tat


def _chay_mo_phong_rf(cfg: CauHinh) -> dict:
    """Chay mo phong Random Forest KB0-KB5 va luu ket qua."""
    try:
        from pm25.mo_phong_RF import chay_mo_phong_RF
    except ModuleNotFoundError as loi:
        if loi.name not in {"sklearn", "joblib"}:
            raise
        raise LoiPM25Error(
            "Thieu thu vien mo phong. Cai thu vien trong requirements.txt."
        ) from loi

    ket_qua = chay_mo_phong_RF(cfg)

    logging.info(
        "Mo phong RF: %d ngay huan luyen, %d ngay kiem dinh.",
        ket_qua["so_ngay_hl"],
        ket_qua["so_ngay_kd"]
    )
    return ket_qua
    
def main() -> int:
    """Doc tham so va chay giai doan da duoc tich hop.

    Tra ve:
        Ma thoat 0 khi thanh cong, 1 khi xu ly that bai.
    """
    parser = argparse.ArgumentParser(description="Chu trinh phan tich PM2.5.")
    chon = parser.add_mutually_exclusive_group(required=True)

    chon.add_argument(
        "--giai-doan",
        choices=("nap", "lam-sach", "phan-tich", "bieu-do", "tat-ca"),
    )

    chon.add_argument("--tai-du-lieu", action="store_true")
    chon.add_argument(
        "--mo-phong-RF",
        action="store_true",
        help="Mo phong nong do PM2.5 theo cac kich ban KB0-KB5 tu bang ngay.",
    )
    parser.add_argument("--cau-hinh", default="cau_hinh.yaml")
    args = parser.parse_args()
    if args.tai_du_lieu:
        args.giai_doan = "tai-du-lieu"
    elif args.mo_phong_RF:
        args.giai_doan = "mo-phong-RF"
    cac_giai_doan = {
        "tai-du-lieu": _chay_tai_du_lieu,
        "mo-phong-RF": _chay_mo_phong_rf,
        "nap": _chay_nap,
        "lam-sach": _chay_lam_sach,
    }
    for buoc in ("lam-sach", "phan-tich", "bieu-do", "tat-ca"):
        cac_giai_doan[buoc] = _chay
        
    if args.giai_doan not in cac_giai_doan:
        parser.error(f"Giai doan '{args.giai_doan}' chua duoc tich hop.")

    da_mo_nhat_ky = False
    try:
        cfg = CauHinh.tu_tep(args.cau_hinh)
        nhat_ky = Path(cfg["duong_dan"]["nhat_ky"])
        nhat_ky.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=nhat_ky,
            encoding="utf-8",
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
        )
        da_mo_nhat_ky = True
        if cac_giai_doan[args.giai_doan] is _chay:
            _chay(cfg, args.giai_doan)
            return 0
        cac_giai_doan[args.giai_doan](cfg)
    except (LoiPM25Error, OSError, KeyError, TypeError, ValueError) as loi:
        if da_mo_nhat_ky:
            logging.error("That bai: %s", loi)
        print(f"That bai: {loi}", file=sys.stderr)
        return 1

    print(f"[xong] {args.giai_doan}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
