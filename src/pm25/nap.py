"""Cac lop nap du lieu tu OpenAQ (REST API + JSON) va WAQI (CSV)."""

import json
import logging
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import requests

from .cau_hinh import CauHinh
from .lop_co_so import (
    LoiCauHinhError,
    LoiGoiApiError,
    LoiNapDuLieuError,
    NguonDuLieu,
    ThieuCotError,
)

nhat_ky = logging.getLogger(__name__)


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
    """Nap du lieu PM2.5 theo gio tu bo dem JSON hoac REST API OpenAQ v3."""

    def __init__(
        self,
        duong_dan: str | Path,
        cau_hinh: CauHinh | None = None,
    ) -> None:
        """Khoi tao bo nap OpenAQ kem doi tuong CauHinh (quan he chua).

        Tham so:
            duong_dan: duong dan tep JSON hoac thu muc chua cac tep JSON.
            cau_hinh: doi tuong CauHinh cung cap tham so API.

        Tra ve:
            None.

        Ngoai le:
            LoiNapDuLieuError: khi duong_dan rong.
        """
        super().__init__(duong_dan)
        self._cau_hinh = cau_hinh

    @staticmethod
    def _goi_get_json(
        url: str,
        headers: dict[str, str],
        tham_so: dict[str, Any],
        timeout: int,
        so_lan_thu: int,
    ) -> list[dict[str, Any]]:
        """Tai mot trang OpenAQ va tra ve danh sach ban ghi."""
        loi_cuoi = "khong co phan hoi"
        for lan in range(so_lan_thu):
            try:
                phan_hoi = requests.get(url, headers=headers, params=tham_so, timeout=timeout)
            except requests.RequestException as loi:
                loi_cuoi = str(loi)
            else:
                ma = phan_hoi.status_code
                if ma == 200:
                    try:
                        du_lieu = phan_hoi.json()
                    except ValueError as loi:
                        raise LoiGoiApiError(f"Phan hoi tu '{url}' khong phai JSON.") from loi
                    if not isinstance(du_lieu, dict) or not isinstance(du_lieu.get("results"), list):
                        raise LoiGoiApiError(f"Phan hoi tu '{url}' thieu danh sach results.")
                    return du_lieu["results"]

                loi_cuoi = f"HTTP {ma}"
                if ma not in (408, 429) and ma < 500:
                    break

            if lan + 1 < so_lan_thu:
                time.sleep(2)

        raise LoiGoiApiError(f"Khong tai duoc '{url}': {loi_cuoi}.")

    def tai_ve_bo_dem(self, tai_lai: bool = False) -> list[Path]:
        """Tai du lieu OpenAQ theo nam, moi nam luu vao mot tep JSON.

        Tham so:
            tai_lai: neu True thi tai ca nhung nam da co tep.

        Tra ve:
            Danh sach duong dan tep bo dem theo thu tu nam trong cau hinh.

        Ngoai le:
            LoiCauHinhError: khi thieu tham so hoac tham so khong hop le.
            LoiGoiApiError: khi thieu API key, loi API hoac khong ghi duoc tep.
        """
        if self._cau_hinh is None:
            raise LoiGoiApiError("Can cung cap CauHinh khi tai du lieu tu API.")
        cfg = self._cau_hinh["openaq"]

        try:
            cac_nam = [int(nam) for nam in cfg["cac_nam"]]
            mau_tep = cfg["mau_tep_dem"]
            ds_tep = [Path(mau_tep.format(nam=nam)) for nam in cac_nam]
        except (KeyError, TypeError, ValueError) as loi:
            raise LoiCauHinhError(f"Cau hinh nam hoac ten tep OpenAQ khong hop le: {loi}.") from loi

        if not tai_lai and all(tep.is_file() for tep in ds_tep):
            return ds_tep

        ten_bien_key = cfg.get("bien_moi_truong_key")
        if not ten_bien_key:
            raise LoiCauHinhError("Thieu ten bien moi truong chua API key.")
        api_key = os.getenv(ten_bien_key, "").strip()
        if not api_key:
            raise LoiGoiApiError(f"Chua dat bien moi truong '{ten_bien_key}'.")

        try:
            location_id = int(cfg["location_id"])
            sensor_id = int(cfg["sensor_id"])
            limit = int(cfg["limit"])
            timeout = int(cfg["timeout_giay"])
            so_lan_thu = int(cfg["so_lan_thu_lai"])
            nghi_giay = float(cfg["nghi_giua_trang_giay"])
            url_goc = cfg["url_goc"].rstrip("/")
        except (KeyError, TypeError, ValueError) as loi:
            raise LoiCauHinhError(f"Cau hinh tai OpenAQ khong hop le: {loi}.") from loi

        if min(limit, timeout, so_lan_thu) < 1 or nghi_giay < 0:
            raise LoiCauHinhError("Kiem tra limit, timeout, so lan thu va thoi gian nghi OpenAQ.")

        headers = {"X-API-Key": api_key}
        url = f"{url_goc}/sensors/{sensor_id}/measurements"
        for nam, tep in zip(cac_nam, ds_tep):
            if tep.is_file() and not tai_lai:
                continue

            bat_dau = f"{nam}-01-01T00:00:00Z"
            ket_thuc = f"{nam + 1}-01-01T00:00:00Z"
            tham_so = {
                "datetime_from": bat_dau,
                "datetime_to": ket_thuc,
                "limit": limit,
                "page": 1,
            }
            ban_ghi_nam = []
            while True:
                trang = self._goi_get_json(url, headers, tham_so, timeout, so_lan_thu)
                for ban_ghi in trang:
                    if not isinstance(ban_ghi, dict):
                        raise LoiGoiApiError(f"Trang {tham_so['page']} co ban ghi sai cau truc.")
                    ban_ghi["_sensor_id"] = sensor_id
                    ban_ghi["_location_id"] = location_id
                ban_ghi_nam.extend(trang)

                if len(trang) < limit:
                    break
                tham_so["page"] += 1
                time.sleep(nghi_giay)

            du_lieu = {
                "meta_tram": {
                    "location_id": location_id,
                    "ds_sensor_id": [sensor_id],
                    "nam": nam,
                    "datetime_from": bat_dau,
                    "datetime_to": ket_thuc,
                    "so_ban_ghi": len(ban_ghi_nam),
                },
                "results": ban_ghi_nam,
            }
            try:
                tep.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=tep.parent) as thu_muc_tam:
                    tep_tam = Path(thu_muc_tam) / tep.name
                    with tep_tam.open("w", encoding="utf-8") as f:
                        json.dump(du_lieu, f, ensure_ascii=False)
                    tep_tam.replace(tep)
            except OSError as loi:
                raise LoiGoiApiError(f"Khong ghi duoc tep '{tep}': {loi}.") from loi

            nhat_ky.info("Da luu '%s' (%d ban ghi).", tep, len(ban_ghi_nam))

        return ds_tep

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
