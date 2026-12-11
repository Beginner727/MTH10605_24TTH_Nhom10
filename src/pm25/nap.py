"""Chuan bi bo du lieu tu Drive va doc OpenAQ (JSON), WAQI (CSV) cuc bo."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import CauHinh
from .lop_co_so import (
    LoiCauHinhError,
    LoiNapDuLieuError,
    NguonDuLieu,
    ThieuCotError,
)

TRANG_THAI_DAT = "Dat"


def _danh_sach_tep(cau_hinh: CauHinh) -> dict[Path, dict[str, Any]]:
    """Doc danh sach tep chuan truoc khi kiem tra hoac ghi tep."""
    thu_muc_raw = Path(cau_hinh["duong_dan"]["thu_muc_raw"])
    danh_sach = cau_hinh["tai_du_lieu"]
    if not isinstance(danh_sach, list) or not danh_sach:
        raise LoiCauHinhError("Muc 'tai_du_lieu' phai la danh sach tep khong rong.")

    ket_qua = {}
    for muc in danh_sach:
        if not isinstance(muc, dict):
            raise LoiCauHinhError("Moi muc 'tai_du_lieu' phai mo ta mot tep.")
        ten = muc.get("ten")
        if (
            not isinstance(ten, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+\.(json|csv)", ten)
        ):
            raise LoiCauHinhError(f"Ten tep JSON/CSV khong hop le: {ten!r}.")
        tep = thu_muc_raw / ten
        if tep in ket_qua:
            raise LoiCauHinhError(f"Trung ten tep trong danh sach: '{ten}'.")
        link = muc.get("link")
        if not isinstance(link, str) or not re.fullmatch(
            r"https://drive\.google\.com/file/d/[A-Za-z0-9_-]+/view", link
        ):
            raise LoiCauHinhError(f"Link Drive khong hop le cho '{ten}'.")
        kich_thuoc = muc.get("kich_thuoc_byte")
        if type(kich_thuoc) is not int or kich_thuoc <= 0:
            raise LoiCauHinhError(f"Kich thuoc byte khong hop le cho '{ten}'.")
        sha256 = muc.get("sha256")
        if not isinstance(sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", sha256):
            raise LoiCauHinhError(f"SHA-256 khong hop le cho '{ten}'.")
        ket_qua[tep] = muc
    return ket_qua


def _trang_thai_tep(tep: Path, muc: dict[str, Any]) -> str:
    """Kiem tra kich thuoc, sau do doc tung khoi de doi chieu SHA-256."""
    try:
        if tep.is_symlink() or (tep.exists() and not tep.is_file()):
            return "Khong phai tep thong thuong"
        if not tep.exists():
            return "Thieu"
        kich_thuoc = tep.stat().st_size
        if kich_thuoc != muc["kich_thuoc_byte"]:
            return f"Sai kich thuoc ({kich_thuoc} byte)"
        bam = hashlib.sha256()
        with tep.open("rb") as f:
            for khoi in iter(lambda: f.read(1024 * 1024), b""):
                bam.update(khoi)
        if bam.hexdigest() != muc["sha256"].lower():
            return "Sai SHA-256"
    except OSError as loi:
        return f"Loi doc tep: {loi}"
    return TRANG_THAI_DAT


def kiem_tra_du_lieu_tho(cau_hinh: CauHinh) -> dict[Path, str]:
    """Tra trang thai tung tep trong danh sach chuan. Chi doc data/raw."""
    return {
        tep: _trang_thai_tep(tep, muc)
        for tep, muc in _danh_sach_tep(cau_hinh).items()
    }


def tai_du_lieu_tu_drive(cau_hinh: CauHinh) -> dict[Path, str]:
    """Tai tep thieu hoac sai truc tiep vao data/raw va xac minh sau khi tai."""
    from gdown import DownloadError, download
    from requests import RequestException

    danh_sach = _danh_sach_tep(cau_hinh)
    ket_qua = {}
    for tep, muc in danh_sach.items():
        trang_thai = _trang_thai_tep(tep, muc)
        if trang_thai == "Thieu" or trang_thai.startswith("Sai "):
            try:
                tep.parent.mkdir(parents=True, exist_ok=True)
                # Truyen tep dang mo de gdown ghi thang vao ten chinh thuc.
                with tep.open("wb") as dich:
                    download(
                        url=muc["link"], output=dich, quiet=True,
                        use_cookies=False, timeout=(15, 90),
                    )
            except (DownloadError, RequestException, OSError) as loi:
                trang_thai = f"Tai that bai: {loi}"
            else:
                trang_thai = _trang_thai_tep(tep, muc)
        ket_qua[tep] = trang_thai
    return ket_qua


def _tim_tep(duong_dan: Path, mau_ten: str, dinh_dang: str) -> list[Path]:
    """Tim tep dau vao, uu tien ten tep theo quy uoc cua nguon."""
    if duong_dan.is_file():
        return [duong_dan]
    if not duong_dan.is_dir():
        raise LoiNapDuLieuError(f"Khong tim thay duong dan: '{duong_dan}'.")

    ds_tep = sorted(duong_dan.glob(mau_ten))
    if not ds_tep:
        ds_tep = sorted(duong_dan.glob(dinh_dang))
    if not ds_tep:
        raise LoiNapDuLieuError(f"Khong co tep '{dinh_dang}' trong '{duong_dan}'.")
    return ds_tep


class NapOpenAQ(NguonDuLieu):
    """Nap du lieu PM2.5 theo gio tu tep JSON OpenAQ."""

    def __init__(
        self,
        duong_dan: str | Path,
        cau_hinh: CauHinh | None = None,
    ) -> None:
        """Khoi tao bo doc OpenAQ cuc bo.

        Tham so:
            duong_dan: duong dan tep JSON hoac thu muc chua cac tep JSON.
            cau_hinh: tham so tuy chon de tuong thich voi loi goi cu.

        Tra ve:
            None.

        Ngoai le:
            LoiNapDuLieuError: khi duong_dan rong.
        """
        super().__init__(duong_dan)

    @staticmethod
    def _lam_phang_ban_ghi(
        muc: dict[str, Any],
        location_mac_dinh: int | None = None,
    ) -> dict[str, Any]:
        """Chuyen mot phan tu JSON long cap cua OpenAQ sang mot dong bang phang."""
        ky_do = muc.get("period") or {}
        moc_tu = ky_do.get("datetimeFrom") or muc.get("datetime") or {}
        tham_so = muc.get("parameter") or {}
        co = muc.get("flagInfo") or {}
        return {
            "thoi_gian_utc": moc_tu.get("utc"),
            "thoi_gian_dia_phuong": moc_tu.get("local"),
            "pm25": muc.get("value"),
            "tham_so": tham_so.get("name"),
            "don_vi": tham_so.get("units"),
            "co_loi": bool(co.get("hasFlags", False)),
            "sensor_id": muc.get("_sensor_id") or muc.get("sensorsId"),
            "location_id": muc.get("_location_id")
            or muc.get("locationsId")
            or location_mac_dinh,
        }

    def doc(self) -> pd.DataFrame:
        """Doc du lieu tu tep JSON hoac thu muc chua cac tep JSON OpenAQ.

        Tham so:
            Khong co.

        Tra ve:
            Bang DataFrame chua cac ban ghi PM2.5 theo gio.

        Ngoai le:
            LoiNapDuLieuError: khi khong tim thay tep hoac JSON khong hop le.
        """
        ds_tep = _tim_tep(self.duong_dan, "openaq_*.json", "*.json")
        dong_phang: list[dict[str, Any]] = []
        for tep in ds_tep:
            try:
                with tep.open(encoding="utf-8") as f:
                    noi_dung = json.load(f)
            except (OSError, ValueError) as loi:
                raise LoiNapDuLieuError(f"Khong doc duoc tep JSON '{tep}': {loi}.") from loi

            loc_id = None
            if isinstance(noi_dung, dict):
                ds_ket_qua = noi_dung.get("results")
                meta = noi_dung.get("meta_tram")
                if isinstance(meta, dict):
                    loc_id = meta.get("location_id")
            else:
                ds_ket_qua = noi_dung

            if not isinstance(ds_ket_qua, list):
                raise LoiNapDuLieuError(f"Tep JSON '{tep}' phai chua danh sach ban ghi.")
            for so_dong, ban_ghi in enumerate(ds_ket_qua, start=1):
                if not isinstance(ban_ghi, dict):
                    raise LoiNapDuLieuError(
                        f"Ban ghi {so_dong} trong '{tep}' phai la doi tuong JSON."
                    )
                try:
                    dong = self._lam_phang_ban_ghi(ban_ghi, loc_id)
                except AttributeError as loi:
                    raise LoiNapDuLieuError(
                        f"Ban ghi {so_dong} trong '{tep}' sai cau truc OpenAQ."
                    ) from loi
                dong_phang.append(dong)

        cot_chuan = [
            "thoi_gian_utc",
            "thoi_gian_dia_phuong",
            "pm25",
            "tham_so",
            "don_vi",
            "co_loi",
            "sensor_id",
            "location_id",
        ]
        return pd.DataFrame(dong_phang, columns=cot_chuan)


class NapWAQI(NguonDuLieu):
    """Nap du lieu khi tuong theo ngay tu tep CSV cua WAQI."""

    COT_BAT_BUOC = {
        "Date",
        "Country",
        "City",
        "Specie",
        "count",
        "min",
        "max",
        "median",
        "variance",
    }

    def __init__(
        self,
        duong_dan: str | Path,
        cau_hinh: CauHinh | None = None,
    ) -> None:
        """Khoi tao bo nap WAQI kem cau hinh loc thanh pho neu co.

        Tham so:
            duong_dan: duong dan tep CSV hoac thu muc chua cac tep CSV WAQI.
            cau_hinh: doi tuong CauHinh (tuy chon).

        Tra ve:
            None.

        Ngoai le:
            LoiNapDuLieuError: khi duong_dan rong.
        """
        super().__init__(duong_dan)
        self._cau_hinh = cau_hinh

    def doc(self) -> pd.DataFrame:
        """Doc tep CSV WAQI (bo qua dong chu thich '#') va loc theo cau hinh.

        Tham so:
            Khong co.

        Tra ve:
            Bang DataFrame chua cac dong quan trac cua WAQI.

        Ngoai le:
            LoiNapDuLieuError: khi khong tim thay tep hoac loi dinh dang CSV.
            ThieuCotError: khi tep CSV thieu cot bat buoc.
        """
        ds_tep = _tim_tep(self.duong_dan, "waqi-*.csv", "*.csv")

        thanh_pho = None
        quoc_gia = None
        kich_thuoc_khoi = 200_000
        if self._cau_hinh is not None:
            cfg = self._cau_hinh["waqi"]
            thanh_pho = cfg.get("thanh_pho")
            quoc_gia = cfg.get("quoc_gia")
            kich_thuoc_khoi = int(cfg.get("kich_thuoc_khoi", 200_000))

        cac_manh: list[pd.DataFrame] = []
        for tep in ds_tep:
            try:
                bo_doc = pd.read_csv(
                    tep, comment="#", chunksize=kich_thuoc_khoi, low_memory=False
                )
                for khoi in bo_doc:
                    thieu = self.COT_BAT_BUOC - set(khoi.columns)
                    if thieu:
                        raise ThieuCotError(
                            f"Tep '{tep}' thieu cot bat buoc: {sorted(thieu)}."
                        )
                    if quoc_gia and thanh_pho:
                        khoi = khoi[
                            (khoi["Country"] == quoc_gia)
                            & (khoi["City"] == thanh_pho)
                        ]
                    cac_manh.append(khoi)
            except (OSError, ValueError) as loi:
                raise LoiNapDuLieuError(
                    f"Loi khi doc tep CSV '{tep}': {loi}"
                ) from loi

        if not cac_manh:
            return pd.DataFrame(columns=sorted(self.COT_BAT_BUOC))
        return pd.concat(cac_manh, ignore_index=True)


def nap_du_lieu(duong_dan: str | Path) -> pd.DataFrame:
    """Ham cong khai nap du lieu tu duong dan tep (.json, .csv) hoac thu muc.

    Tham so:
        duong_dan: duong dan toi tep hoac thu muc du lieu can doc.

    Tra ve:
        Bang DataFrame tuong ung voi nguon du lieu.

    Ngoai le:
        LoiNapDuLieuError: khi duong dan khong ton tai hoac khong ho tro.
        ThieuCotError: khi bang CSV thieu cot bat buoc.
    """
    p = Path(duong_dan)
    if not p.exists():
        raise LoiNapDuLieuError(f"Duong dan khong ton tai: '{p}'.")

    duoi = p.suffix.lower()
    if duoi == ".json":
        return NapOpenAQ(p).doc()
    if duoi == ".csv":
        return NapWAQI(p).doc()
    if p.is_dir():
        co_csv = any(p.glob("*.csv"))
        co_json = any(p.glob("*.json"))
        if co_csv and not co_json:
            return NapWAQI(p).doc()
        return NapOpenAQ(p).doc()

    raise LoiNapDuLieuError(f"Khong ho tro dinh dang tep: '{p.suffix}'.")
