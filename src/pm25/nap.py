"""Cac lop nap du lieu tu OpenAQ (REST API + JSON) va WAQI (CSV)."""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .cau_hinh import CauHinh
from .lop_co_so import (
    LoiGoiApiError,
    LoiNapDuLieuError,
    LoiPM25Error,
    NguonDuLieu,
    ThieuCotError,
)

nhat_ky = logging.getLogger(__name__)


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

    def _goi_get_json(
        self,
        phien: requests.Session,
        url: str,
        tham_so: dict[str, Any] | None,
        timeout: int,
        so_lan_thu: int,
    ) -> dict[str, Any]:
        """Goi HTTP GET co xu ly rate limit 429 va thu lai khi loi tam thoi."""
        for lan in range(1, so_lan_thu + 1):
            try:
                phan_hoi = phien.get(url, params=tham_so, timeout=timeout)
            except requests.RequestException as loi:
                if lan == so_lan_thu:
                    raise LoiGoiApiError(
                        f"Loi ket noi toi '{url}' sau {so_lan_thu} lan thu: {loi}"
                    ) from loi
                time.sleep(2.0 * lan)
                continue

            if phan_hoi.status_code in (401, 403):
                raise LoiGoiApiError(
                    "OpenAQ tu choi truy cap (401/403). Hay kiem tra API key."
                )
            if phan_hoi.status_code == 429:
                cho = float(phan_hoi.headers.get("x-ratelimit-reset", 10))
                nhat_ky.warning("Cham gioi han OpenAQ (429), tam nghi %.1f giay.", cho)
                time.sleep(max(cho, 2.0))
                continue
            if phan_hoi.status_code == 408 or phan_hoi.status_code >= 500:
                if lan == so_lan_thu:
                    raise LoiGoiApiError(
                        f"May chu OpenAQ loi {phan_hoi.status_code} tai '{url}'."
                    )
                nhat_ky.warning(
                    "OpenAQ tra ma %d (lan %d/%d), thu lai...",
                    phan_hoi.status_code,
                    lan,
                    so_lan_thu,
                )
                time.sleep(3.0 * lan)
                continue
            if phan_hoi.status_code != 200:
                raise LoiGoiApiError(
                    f"OpenAQ tra ma HTTP {phan_hoi.status_code} tai '{url}'."
                )

            con_lai = phan_hoi.headers.get("x-ratelimit-remaining")
            if con_lai is not None and con_lai.isdigit() and int(con_lai) <= 1:
                cho = float(phan_hoi.headers.get("x-ratelimit-reset", 5))
                time.sleep(max(cho, 1.0))

            try:
                return phan_hoi.json()
            except ValueError as loi:
                raise LoiGoiApiError(f"Phan hoi tu '{url}' khong phai JSON.") from loi

        raise LoiGoiApiError(f"Khong lay duoc du lieu tu '{url}'.")

    def tai_ve_bo_dem(self, tai_lai: bool = False) -> list[Path]:
        """Tai du lieu OpenAQ v3 co phan trang va luu thanh 5 tep JSON vao bo dem.

        Tham so:
            tai_lai: neu True thi tai de len tep dem da co.

        Tra ve:
            Danh sach duong dan cac tep JSON trong bo dem.

        Ngoai le:
            LoiGoiApiError: khi thieu cau hinh, thieu API key hoac loi mang.
        """
        if self._cau_hinh is None:
            raise LoiGoiApiError("Can cung cap CauHinh khi tai du lieu tu API.")

        cfg = self._cau_hinh["openaq"]
        ten_bien = str(cfg["bien_moi_truong_key"])
        api_key = os.getenv(ten_bien, "").strip()
        if not api_key:
            raise LoiGoiApiError(
                f"Chua dat bien moi truong '{ten_bien}' chua API key OpenAQ."
            )

        url_goc = str(cfg["url_goc"]).rstrip("/")
        location_id = int(cfg["location_id"])
        ten_tham_so = str(cfg["tham_so"]).lower()
        limit = int(cfg["limit"])
        timeout = int(cfg["timeout_giay"])
        nghi_giay = float(cfg["nghi_giua_trang_giay"])
        so_lan_thu = int(cfg["so_lan_thu_lai"])
        mau_tep = str(cfg["mau_tep_dem"])

        phien = requests.Session()
        phien.headers.update({"X-API-Key": api_key, "Accept": "application/json"})

        url_tram = f"{url_goc}/locations/{location_id}"
        dl_tram = self._goi_get_json(phien, url_tram, None, timeout, so_lan_thu)
        ds_tram = dl_tram.get("results", [])
        if not ds_tram:
            raise LoiGoiApiError(f"Khong tim thay tram location_id={location_id}.")

        thong_tin_tram = ds_tram[0]
        ds_sensor_id = [
            int(s["id"])
            for s in thong_tin_tram.get("sensors", [])
            if str(s.get("parameter", {}).get("name", "")).lower() == ten_tham_so
        ]
        if not ds_sensor_id:
            raise LoiGoiApiError(
                f"Tram {location_id} khong co cam bien cho '{ten_tham_so}'."
            )

        nhat_ky.info(
            "Tram %s co cac sensor '%s': %s", location_id, ten_tham_so, ds_sensor_id
        )

        tep_da_luu: list[Path] = []
        for nam in cfg["cac_nam"]:
            tep = Path(mau_tep.format(nam=nam))
            tep.parent.mkdir(parents=True, exist_ok=True)
            if tep.is_file() and not tai_lai:
                nhat_ky.info("Bo qua nam %s vi da co bo dem '%s'.", nam, tep)
                tep_da_luu.append(tep)
                continue

            tu_ngay = f"{nam}-01-01T00:00:00Z"
            den_ngay = f"{int(nam) + 1}-01-01T00:00:00Z"
            ban_ghi_nam: list[dict[str, Any]] = []

            for sensor_id in ds_sensor_id:
                trang = 1
                url_do = f"{url_goc}/sensors/{sensor_id}/measurements"
                while True:
                    tham_so = {
                        "datetime_from": tu_ngay,
                        "datetime_to": den_ngay,
                        "limit": limit,
                        "page": trang,
                    }
                    goi = self._goi_get_json(
                        phien, url_do, tham_so, timeout, so_lan_thu
                    )
                    ket_qua = goi.get("results", [])
                    for muc in ket_qua:
                        muc["_sensor_id"] = sensor_id
                        muc["_location_id"] = location_id
                    ban_ghi_nam.extend(ket_qua)
                    nhat_ky.info(
                        "Nam %s | sensor %s | trang %d: +%d dong (tong %d)",
                        nam,
                        sensor_id,
                        trang,
                        len(ket_qua),
                        len(ban_ghi_nam),
                    )
                    if len(ket_qua) < limit:
                        break
                    trang += 1
                    time.sleep(nghi_giay)

            tep_tam = tep.with_suffix(".json.tmp")
            goi_luu = {
                "meta_tram": {
                    "location_id": location_id,
                    "ten_tram": thong_tin_tram.get("name"),
                    "mui_gio": thong_tin_tram.get("timezone"),
                    "giay_phep": thong_tin_tram.get("licenses", []),
                    "ds_sensor_id": ds_sensor_id,
                    "nam": int(nam),
                    "datetime_from": tu_ngay,
                    "datetime_to": den_ngay,
                    "so_ban_ghi": len(ban_ghi_nam),
                },
                "results": ban_ghi_nam,
            }
            tep_tam.write_text(
                json.dumps(goi_luu, ensure_ascii=False), encoding="utf-8"
            )
            tep_tam.replace(tep)
            nhat_ky.info("Da luu '%s' (%d ban ghi).", tep, len(ban_ghi_nam))
            tep_da_luu.append(tep)

        return tep_da_luu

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
        if self.duong_dan.is_dir():
            ds_tep = sorted(self.duong_dan.glob("openaq_*.json"))
            if not ds_tep:
                ds_tep = sorted(self.duong_dan.glob("*.json"))
        elif self.duong_dan.is_file():
            ds_tep = [self.duong_dan]
        else:
            raise LoiNapDuLieuError(
                f"Khong tim thay duong dan OpenAQ: '{self.duong_dan}'."
            )

        if not ds_tep:
            raise LoiNapDuLieuError(
                f"Khong co tep JSON nao trong thu muc '{self.duong_dan}'."
            )

        dong_phang: list[dict[str, Any]] = []
        for tep in ds_tep:
            try:
                noi_dung = json.loads(tep.read_text(encoding="utf-8"))
            except (OSError, ValueError) as loi:
                raise LoiNapDuLieuError(
                    f"Khong doc duoc tep JSON '{tep}': {loi}"
                ) from loi

            if isinstance(noi_dung, dict) and "results" in noi_dung:
                ds_ket_qua = noi_dung["results"]
                loc_id = (noi_dung.get("meta_tram") or {}).get("location_id")
            elif isinstance(noi_dung, list):
                ds_ket_qua = noi_dung
                loc_id = None
            else:
                raise LoiNapDuLieuError(
                    f"Tep JSON '{tep}' khong dung cau truc OpenAQ mong doi."
                )

            for muc in ds_ket_qua:
                dong_phang.append(self._lam_phang_ban_ghi(muc, loc_id))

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
        if self.duong_dan.is_dir():
            ds_tep = sorted(self.duong_dan.glob("waqi-*.csv"))
            if not ds_tep:
                ds_tep = sorted(self.duong_dan.glob("*.csv"))
        elif self.duong_dan.is_file():
            ds_tep = [self.duong_dan]
        else:
            raise LoiNapDuLieuError(
                f"Khong tim thay duong dan WAQI: '{self.duong_dan}'."
            )

        if not ds_tep:
            raise LoiNapDuLieuError(
                f"Khong co tep CSV nao trong thu muc '{self.duong_dan}'."
            )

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
            except ThieuCotError:
                raise
            except Exception as loi:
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
        if list(p.glob("*.json")) and not list(p.glob("*.csv")):
            return NapOpenAQ(p).doc()
        if list(p.glob("*.csv")) and not list(p.glob("*.json")):
            return NapWAQI(p).doc()
        return NapOpenAQ(p).doc()

    raise LoiNapDuLieuError(f"Khong ho tro dinh dang tep: '{p.suffix}'.")


def _chay_cli() -> int:
    """Diem vao dong lenh ho tro tai bo dem OpenAQ lan dau."""
    bo_phan_tich = argparse.ArgumentParser(
        description="Cong cu tai du lieu OpenAQ v3 ve bo dem data/raw/."
    )
    bo_phan_tich.add_argument(
        "--tai-api",
        action="store_true",
        help="Goi REST API OpenAQ v3 de luu 5 tep JSON vao data/raw/.",
    )
    bo_phan_tich.add_argument(
        "--tai-lai",
        action="store_true",
        help="Tai de lai ke ca khi tep JSON nam do da ton tai.",
    )
    bo_phan_tich.add_argument(
        "--cau-hinh",
        default="cau_hinh.yaml",
        help="Duong dan toi tep cau hinh YAML.",
    )
    tham_so = bo_phan_tich.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    try:
        cau_hinh = CauHinh.tu_tep(tham_so.cau_hinh)
        thu_muc_raw = cau_hinh["duong_dan"]["thu_muc_raw"]
        bo_nap = NapOpenAQ(thu_muc_raw, cau_hinh=cau_hinh)
        if tham_so.tai_api:
            bo_nap.tai_ve_bo_dem(tai_lai=tham_so.tai_lai)
    except LoiPM25Error as loi:
        logging.error("That bai: %s", loi)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_chay_cli())



