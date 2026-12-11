"""Diem vao dong lenh cua du an PM2.5."""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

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


def _chay_lam_sach(cfg: CauHinh) -> None:
    """Nap hai nguon cuc bo, lam sach, hop nhat va ghi cac bang."""
    oaq_tho, waqi_tho = _chay_nap(cfg)
    bo_lam_sach = BoLamSach(cfg)
    oaq_sach = bo_lam_sach.thuc_hien(oaq_tho)
    waqi_sach = bo_lam_sach.thuc_hien(waqi_tho)

    logging.info("OpenAQ: %d dong tho, %d dong sach.", len(oaq_tho), len(oaq_sach))
    logging.info("WAQI: %d dong tho, %d dong sach.", len(waqi_tho), len(waqi_sach))
    cac_tep = BoHopNhatDuLieu(cfg).luu_ket_qua(oaq_sach, waqi_sach)
    for tep in cac_tep.values():
        logging.info("Da ghi %s", tep)


def main() -> int:
    """Doc tham so va chay giai doan da duoc tich hop.

    Tra ve:
        Ma thoat 0 khi thanh cong, 1 khi xu ly that bai.
    """
    parser = argparse.ArgumentParser(description="Chu trinh phan tich PM2.5.")
    parser.add_argument(
        "--giai-doan",
        required=True,
        choices=("tai-du-lieu", "nap", "lam-sach", "phan-tich", "bieu-do", "tat-ca"),
    )
    parser.add_argument("--cau-hinh", default="cau_hinh.yaml")
    args = parser.parse_args()
    cac_giai_doan = {
        "tai-du-lieu": _chay_tai_du_lieu,
        "nap": _chay_nap,
        "lam-sach": _chay_lam_sach,
    }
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
