"""Diem vao dong lenh cua du an PM2.5."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pm25.cau_hinh import CauHinh  # noqa: E402
from pm25.lam_sach import BoHopNhatDuLieu, BoLamSach  # noqa: E402
from pm25.lop_co_so import LoiPM25Error  # noqa: E402
from pm25.nap import NapOpenAQ, NapWAQI  # noqa: E402


def _chay_lam_sach(cfg: CauHinh) -> None:
    """Nap hai nguon cuc bo, lam sach, hop nhat va ghi cac bang."""
    thu_muc_raw = cfg["duong_dan"]["thu_muc_raw"]
    oaq_tho = NapOpenAQ(thu_muc_raw, cau_hinh=cfg).doc()
    waqi_tho = NapWAQI(thu_muc_raw, cau_hinh=cfg).doc()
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
        choices=("nap", "lam-sach", "phan-tich", "bieu-do", "tat-ca"),
    )
    parser.add_argument("--cau-hinh", default="cau_hinh.yaml")
    args = parser.parse_args()
    if args.giai_doan != "lam-sach":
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
        _chay_lam_sach(cfg)
    except (LoiPM25Error, OSError, KeyError, TypeError, ValueError) as loi:
        if da_mo_nhat_ky:
            logging.error("That bai: %s", loi)
        print(f"That bai: {loi}", file=sys.stderr)
        return 1

    print("[xong] lam-sach")
    return 0


if __name__ == "__main__":
    sys.exit(main())
