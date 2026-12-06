"""Cac lop lam sach, thong ke khuyet tat va hop nhat du lieu OpenAQ - WAQI."""

import logging
from pathlib import Path
import pandas as pd

from .cau_hinh import CauHinh
from .lop_co_so import CotToanThieuError, DuLieuRongError, ThieuCotError

nhat_ky = logging.getLogger(__name__)


class BoLamSach:
    """Lam sach va thong ke khuyet tat cho bang du lieu OpenAQ hoac WAQI."""

    COT_OPENAQ = ("thoi_gian_utc", "pm25", "don_vi", "co_loi")
    COT_WAQI = (
        "Date",
        "Country",
        "City",
        "Specie",
        "count",
        "min",
        "max",
        "median",
        "variance",
    )
    COT_SO_WAQI = ("count", "min", "max", "median", "variance")

    def __init__(self, cau_hinh: CauHinh | None = None) -> None:
        """Khoi tao bo lam sach voi doi tuong CauHinh tuy chon.

        Tham so:
            cau_hinh: doi tuong CauHinh chua quy tac chuan hoa va nguong loc.

        Tra ve:
            None.

        Ngoai le:
            Khong phat sinh ngoai le.
        """
        if cau_hinh is None and Path("cau_hinh.yaml").is_file():
            cau_hinh = CauHinh.tu_tep("cau_hinh.yaml")
        self._cau_hinh = cau_hinh

    @property
    def quy_tac_specie(self) -> dict[str, str]:
        """Tra ve bang anh xa chuan hoa ten bien Specie cua WAQI.

        Tham so:
            Khong co.

        Tra ve:
            Tu dien anh xa chuoi cu sang chuoi chuan.

        Ngoai le:
            Khong phat sinh ngoai le.
        """
        mac_dinh = {"wind speed": "wind-speed", "wind gust": "wind-gust"}
        if self._cau_hinh is None:
            return mac_dinh
        return dict(self._cau_hinh["lam_sach"].get("chuan_hoa_specie", mac_dinh))

    @property
    def quy_tac_don_vi(self) -> dict[str, str]:
        """Tra ve bang anh xa chuan hoa don vi do PM2.5 cua OpenAQ.

        Tham so:
            Khong co.

        Tra ve:
            Tu dien anh xa chuoi don vi cu sang don vi chuan.

        Ngoai le:
            Khong phat sinh ngoai le.
        """
        mac_dinh = {
            "ug/m3": "µg/m³",
            "ug/m³": "µg/m³",
            "µg/m3": "µg/m³",
        }
        if self._cau_hinh is None:
            return mac_dinh
        return dict(self._cau_hinh["lam_sach"].get("chuan_hoa_don_vi", mac_dinh))

    def __repr__(self) -> str:
        """Bieu dien ngan gon doi tuong BoLamSach."""
        co_cfg = self._cau_hinh is not None
        return f"BoLamSach(co_cau_hinh={co_cfg})"

    @staticmethod
    def _xac_dinh_loai_bang(df: pd.DataFrame) -> str:
        """Nhan dien luoc do bang OpenAQ hay WAQI va kiem tra 3 ca bien."""
        if df.empty:
            raise DuLieuRongError("Bang du lieu dau vao dang rong (0 dong).")

        tap_cot = set(df.columns)
        co_dau_hieu_oaq = "thoi_gian_utc" in tap_cot or "pm25" in tap_cot
        co_dau_hieu_waqi = "Specie" in tap_cot or "Date" in tap_cot

        if co_dau_hieu_oaq and not co_dau_hieu_waqi:
            thieu = [c for c in BoLamSach.COT_OPENAQ if c not in tap_cot]
            if thieu:
                raise ThieuCotError(f"Bang OpenAQ thieu cot bat buoc: {thieu}.")
            for cot in ("thoi_gian_utc", "pm25"):
                if df[cot].isna().all() or (
                    df[cot].astype(str).str.strip() == ""
                ).all():
                    raise CotToanThieuError(
                        f"Cot bat buoc '{cot}' toan gia tri thieu."
                    )
            return "openaq"

        if co_dau_hieu_waqi:
            thieu = [c for c in BoLamSach.COT_WAQI if c not in tap_cot]
            if thieu:
                raise ThieuCotError(f"Bang WAQI thieu cot bat buoc: {thieu}.")
            for cot in ("Date", "Specie", "median"):
                if df[cot].isna().all() or (
                    df[cot].astype(str).str.strip() == ""
                ).all():
                    raise CotToanThieuError(
                        f"Cot bat buoc '{cot}' toan gia tri thieu."
                    )
            return "waqi"

        raise ThieuCotError(
            "Bang khong khop luoc do cot cua OpenAQ hay WAQI."
        )

    @staticmethod
    def _la_thieu(s: pd.Series) -> pd.Series:
        """Danh dau cac o NaN hoac chuoi chi chua khoang trang."""
        ket_qua = s.isna()
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            ket_qua = ket_qua | (s.fillna("").astype(str).str.strip() == "")
        return ket_qua

    def _lam_sach_openaq(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lam sach bang theo gio cua OpenAQ ma khong sua bang goc."""
        bang = df.copy(deep=True)
        pm25_min = 0.0
        loai_co = True
        don_vi_chuan = "µg/m³"
        if self._cau_hinh is not None:
            cfg_ls = self._cau_hinh["lam_sach"]
            pm25_min = float(cfg_ls.get("pm25_toi_thieu", 0.0))
            loai_co = bool(cfg_ls.get("loai_bo_co_loi", True))
            don_vi_chuan = str(
                self._cau_hinh["openaq"].get("don_vi_chuan", "µg/m³")
            )

        moc_gio = pd.to_datetime(bang["thoi_gian_utc"], utc=True, errors="coerce")
        gia_tri = pd.to_numeric(bang["pm25"], errors="coerce")
        don_vi = (
            bang["don_vi"]
            .astype("string")
            .str.strip()
            .replace(self.quy_tac_don_vi)
        )
        co_loi = bang["co_loi"].fillna(False).astype(bool)

        hop_le = (
            moc_gio.notna()
            & gia_tri.notna()
            & (gia_tri >= pm25_min)
            & (don_vi == don_vi_chuan)
        )
        if loai_co:
            hop_le = hop_le & (~co_loi)

        bang = bang.loc[hop_le].copy()
        bang["thoi_gian_utc"] = moc_gio.loc[hop_le].dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        bang["pm25"] = gia_tri.loc[hop_le].astype("float64")
        bang["don_vi"] = don_vi.loc[hop_le].astype("object")
        bang["co_loi"] = co_loi.loc[hop_le].astype(bool)

        bang = bang.sort_values("thoi_gian_utc", kind="mergesort")
        bang = bang.drop_duplicates(subset=["thoi_gian_utc"], keep="first")
        return bang.reset_index(drop=True)

    def _lam_sach_waqi(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lam sach bang theo ngay cua WAQI ma khong sua bang goc."""
        bang = df.copy(deep=True)
        ngay = pd.to_datetime(
            bang["Date"], format="mixed", errors="coerce"
        )
        specie_goc = bang["Specie"].astype("string").str.strip().str.lower()
        specie_chuan = specie_goc.replace(self.quy_tac_specie)

        cot_so_ep: dict[str, pd.Series] = {}
        for cot in self.COT_SO_WAQI:
            cot_so_ep[cot] = pd.to_numeric(bang[cot], errors="coerce")

        hop_le = (
            ngay.notna()
            & (~self._la_thieu(bang["Specie"]))
            & cot_so_ep["count"].notna()
            & (cot_so_ep["count"] > 0)
            & cot_so_ep["median"].notna()
        )
        for cot in ("min", "max", "variance"):
            hop_le = hop_le & cot_so_ep[cot].notna()

        bang = bang.loc[hop_le].copy()
        bang["Date"] = ngay.loc[hop_le].dt.strftime("%Y-%m-%d")
        bang["Country"] = (
            bang["Country"].astype(str).str.strip().astype("object")
        )
        bang["City"] = bang["City"].astype(str).str.strip().astype("object")
        bang["Specie"] = specie_chuan.loc[hop_le].astype("object")
        for cot in self.COT_SO_WAQI:
            bang[cot] = cot_so_ep[cot].loc[hop_le].astype("float64")

        bang = bang.sort_values(
            by=["Date", "Country", "City", "Specie", "count"],
            ascending=[True, True, True, True, False],
            kind="mergesort",
        )
        bang = bang.drop_duplicates(
            subset=["Date", "Country", "City", "Specie"], keep="first"
        )
        return bang.reset_index(drop=True)

    def thuc_hien(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lam sach bang du lieu dau vao va tra ve bang moi.

        Tham so:
            df: bang du lieu tho tu OpenAQ hoac WAQI.

        Tra ve:
            Bang DataFrame moi da duoc lam sach.

        Ngoai le:
            DuLieuRongError: khi df rong.
            ThieuCotError: khi df thieu cot bat buoc.
            CotToanThieuError: khi cot trong yeu toan gia tri thieu.
        """
        loai = self._xac_dinh_loai_bang(df)
        if loai == "openaq":
            return self._lam_sach_openaq(df)
        return self._lam_sach_waqi(df)

    def thong_ke(
        self, truoc: pd.DataFrame, sau: pd.DataFrame
    ) -> dict[str, int]:
        """Dem so luong 4 nhom khuyet tat da xu ly giua bang truoc va sau.

        Tham so:
            truoc: bang du lieu truoc khi lam sach.
            sau: bang du lieu sau khi lam sach.

        Tra ve:
            Tu dien co dung 4 khoa: gia_tri_thieu, ban_ghi_trung,
            kieu_sai, danh_muc_chuan_hoa.

        Ngoai le:
            DuLieuRongError: khi bang truoc rong.
            ThieuCotError: khi bang truoc thieu cot bat buoc.
            CotToanThieuError: khi cot trong yeu toan gia tri thieu.
        """
        loai = self._xac_dinh_loai_bang(truoc)
        _ = len(sau)

        if loai == "openaq":
            cot_xet = self.COT_OPENAQ
            gia_tri_thieu = sum(
                int(self._la_thieu(truoc[c]).sum()) for c in cot_xet
            )
            moc_gio = pd.to_datetime(
                truoc["thoi_gian_utc"], utc=True, errors="coerce"
            )
            sai_gio = int(
                (~self._la_thieu(truoc["thoi_gian_utc"]) & moc_gio.isna()).sum()
            )
            so_pm = pd.to_numeric(truoc["pm25"], errors="coerce")
            khong_thieu_pm = ~self._la_thieu(truoc["pm25"])
            co_loi = truoc["co_loi"].fillna(False).astype(bool)
            sai_pm = int(
                (
                    khong_thieu_pm
                    & (so_pm.isna() | (so_pm < 0) | co_loi)
                ).sum()
            )
            kieu_sai = sai_gio + sai_pm

            dv_goc = truoc["don_vi"].fillna("").astype(str).str.strip()
            dv_moi = dv_goc.replace(self.quy_tac_don_vi)
            danh_muc = int((dv_goc != dv_moi).sum())

            gio_chuan = moc_gio.dropna().dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            ban_ghi_trung = int(gio_chuan.duplicated().sum())
        else:
            cot_xet = self.COT_WAQI
            gia_tri_thieu = sum(
                int(self._la_thieu(truoc[c]).sum()) for c in cot_xet
            )
            ngay = pd.to_datetime(
                truoc["Date"], format="mixed", errors="coerce"
            )
            sai_ngay = int(
                (~self._la_thieu(truoc["Date"]) & ngay.isna()).sum()
            )
            sai_so = 0
            for cot in self.COT_SO_WAQI:
                ep = pd.to_numeric(truoc[cot], errors="coerce")
                sai_so += int((~self._la_thieu(truoc[cot]) & ep.isna()).sum())
            kieu_sai = sai_ngay + sai_so

            sp_goc = truoc["Specie"].fillna("").astype(str).str.strip()
            sp_moi = sp_goc.str.lower().replace(self.quy_tac_specie)
            danh_muc = int(((sp_goc != "") & (sp_goc != sp_moi)).sum())

            khoa_tam = pd.DataFrame(
                {
                    "d": ngay.dt.strftime("%Y-%m-%d"),
                    "c": truoc["Country"].astype(str).str.strip(),
                    "ct": truoc["City"].astype(str).str.strip(),
                    "s": sp_moi,
                }
            ).dropna(subset=["d"])
            khoa_tam = khoa_tam[khoa_tam["s"] != ""]
            ban_ghi_trung = int(khoa_tam.duplicated().sum())

        return {
            "gia_tri_thieu": gia_tri_thieu,
            "ban_ghi_trung": ban_ghi_trung,
            "kieu_sai": kieu_sai,
            "danh_muc_chuan_hoa": danh_muc,
        }


class BoHopNhatDuLieu:
    """Hop nhat bang OpenAQ sach va bang WAQI sach thanh bang gio va bang ngay."""

    def __init__(self, cau_hinh: CauHinh) -> None:
        """Khoi tao bo hop nhat voi doi tuong CauHinh.

        Tham so:
            cau_hinh: doi tuong CauHinh chua mien ngay va danh sach bien.

        Tra ve:
            None.

        Ngoai le:
            Khong phat sinh ngoai le.
        """
        self._cau_hinh = cau_hinh

    def hop_nhat(
        self, df_openaq_sach: pd.DataFrame, df_waqi_sach: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Hop nhat hai nguon sach thanh bang gio, bang ngay UTC va khoa lech.

        Tham so:
            df_openaq_sach: bang OpenAQ theo gio da qua BoLamSach.
            df_waqi_sach: bang WAQI theo ngay da qua BoLamSach.

        Tra ve:
            Bo ba DataFrame: (bang_gio_hop_nhat, bang_ngay_utc, bang_khoa_lech).

        Ngoai le:
            ThieuCotError: khi bang truyen vao thieu cot can thiet.
        """
        cfg_ls = self._cau_hinh["lam_sach"]
        tu_ngay = str(cfg_ls["ngay_bat_dau"])
        den_ngay = str(cfg_ls["ngay_ket_thuc"])
        ds_bien = list(cfg_ls["bien_khi_tuong"])

        oaq = df_openaq_sach.copy()
        oaq["ngay"] = oaq["thoi_gian_utc"].str.slice(0, 10)
        oaq = oaq[(oaq["ngay"] >= tu_ngay) & (oaq["ngay"] <= den_ngay)].copy()

        waqi = df_waqi_sach[
            (df_waqi_sach["Date"] >= tu_ngay)
            & (df_waqi_sach["Date"] <= den_ngay)
            & (df_waqi_sach["Specie"].isin(ds_bien))
        ].copy()

        waqi_rong = waqi.pivot(
            index="Date", columns="Specie", values="median"
        ).reset_index()
        waqi_rong.columns.name = None
        doi_ten = {"Date": "ngay", "wind-speed": "wind_speed"}
        waqi_rong = waqi_rong.rename(columns=doi_ten)
        for bien in ds_bien:
            ten_cot = "wind_speed" if bien == "wind-speed" else bien
            if ten_cot not in waqi_rong.columns:
                waqi_rong[ten_cot] = float("nan")

        bang_gio = oaq.merge(waqi_rong, on="ngay", how="left")

        pm_ngay = (
            oaq.groupby("ngay", as_index=False)
            .agg(
                pm25_trung_binh=("pm25", "mean"),
                so_gio_hop_le=("pm25", "count"),
            )
        )

        lich_day_du = pd.DataFrame(
            {
                "ngay": pd.date_range(tu_ngay, den_ngay, freq="D").strftime(
                    "%Y-%m-%d"
                )
            }
        )
        bang_ngay = lich_day_du.merge(pm_ngay, on="ngay", how="left").merge(
            waqi_rong, on="ngay", how="left"
        )
        bang_ngay["so_gio_hop_le"] = (
            bang_ngay["so_gio_hop_le"].fillna(0).astype(int)
        )

        co_pm = bang_ngay["pm25_trung_binh"].notna()
        co_gio = bang_ngay["wind_speed"].notna()
        khoa_lech = bang_ngay.loc[
            co_pm != co_gio, ["ngay", "so_gio_hop_le", "pm25_trung_binh", "wind_speed"]
        ].copy()
        khoa_lech["loai_lech"] = khoa_lech["pm25_trung_binh"].notna().map(
            {True: "co_pm25_thieu_gio", False: "co_gio_thieu_pm25"}
        )

        nhat_ky.info(
            "Hop nhat xong: bang_gio=%d dong, bang_ngay=%d dong, khoa_lech=%d ngay.",
            len(bang_gio),
            len(bang_ngay),
            len(khoa_lech),
        )
        return bang_gio, bang_ngay, khoa_lech

    def luu_ket_qua(
        self,
        df_openaq_sach: pd.DataFrame,
        df_waqi_sach: pd.DataFrame,
    ) -> dict[str, Path]:
        """Hop nhat va luu cac bang trung gian cung bang sach ra thu muc data/.

        Tham so:
            df_openaq_sach: bang OpenAQ theo gio da lam sach.
            df_waqi_sach: bang WAQI theo ngay da lam sach.

        Tra ve:
            Tu dien anh xa ten bang sang duong dan tep da luu.

        Ngoai le:
            ThieuCotError: khi bang dau vao thieu cot can thiet.
        """
        bang_gio, bang_ngay, khoa_lech = self.hop_nhat(
            df_openaq_sach, df_waqi_sach
        )
        dd = self._cau_hinh["duong_dan"]
        ket_qua_tep = {
            "openaq_sach": Path(dd["tep_openaq_sach"]),
            "waqi_sach": Path(dd["tep_waqi_sach"]),
            "khoa_lech": Path(dd["tep_khoa_lech"]),
            "gio_hop_nhat": Path(dd["tep_gio_hop_nhat"]),
            "ngay_sach": Path(dd["tep_ngay_sach"]),
        }
        for duong_dan_tep in ket_qua_tep.values():
            duong_dan_tep.parent.mkdir(parents=True, exist_ok=True)

        df_openaq_sach.to_csv(
            ket_qua_tep["openaq_sach"], index=False, encoding="utf-8"
        )
        df_waqi_sach.to_csv(
            ket_qua_tep["waqi_sach"], index=False, encoding="utf-8"
        )
        khoa_lech.to_csv(
            ket_qua_tep["khoa_lech"], index=False, encoding="utf-8"
        )
        bang_gio.to_csv(
            ket_qua_tep["gio_hop_nhat"], index=False, encoding="utf-8"
        )
        bang_ngay.to_csv(
            ket_qua_tep["ngay_sach"], index=False, encoding="utf-8"
        )
        return ket_qua_tep


def lam_sach(df: pd.DataFrame) -> pd.DataFrame:
    """Ham cong khai lam sach bang du lieu tho ma khong sua bang dau vao.

    Tham so:
        df: bang du lieu tho tu OpenAQ hoac WAQI.

    Tra ve:
        Bang DataFrame moi da duoc lam sach.

    Ngoai le:
        DuLieuRongError: khi df rong.
        ThieuCotError: khi df thieu cot bat buoc.
        CotToanThieuError: khi cot trong yeu toan gia tri thieu.
    """
    return BoLamSach().thuc_hien(df)


def thong_ke_lam_sach(
    truoc: pd.DataFrame, sau: pd.DataFrame
) -> dict[str, int]:
    """Ham cong khai thong ke so luong khuyet tat da xu ly.

    Tham so:
        truoc: bang du lieu truoc khi lam sach.
        sau: bang du lieu sau khi lam sach.

    Tra ve:
        Tu dien 4 khoa: gia_tri_thieu, ban_ghi_trung, kieu_sai,
        danh_muc_chuan_hoa.

    Ngoai le:
        DuLieuRongError: khi bang truoc rong.
        ThieuCotError: khi bang truoc thieu cot bat buoc.
        CotToanThieuError: khi cot trong yeu toan gia tri thieu.
    """
    return BoLamSach().thong_ke(truoc, sau)


def _chay_cli() -> int:
    """Chay doc lap khau lam sach va xuat bang ngay.csv ban giao."""
    import argparse
    from .lop_co_so import LoiPM25Error
    from .nap import NapOpenAQ, NapWAQI

    bo_phan_tich = argparse.ArgumentParser(
        description="Lam sach va hop nhat du lieu OpenAQ - WAQI."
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
        cfg = CauHinh.tu_tep(tham_so.cau_hinh)
        thu_muc_raw = cfg["duong_dan"]["thu_muc_raw"]
        oaq_tho = NapOpenAQ(thu_muc_raw, cau_hinh=cfg).doc()
        waqi_tho = NapWAQI(thu_muc_raw, cau_hinh=cfg).doc()
        bo_ls = BoLamSach(cfg)
        oaq_sach = bo_ls.thuc_hien(oaq_tho)
        waqi_sach = bo_ls.thuc_hien(waqi_tho)
        BoHopNhatDuLieu(cfg).luu_ket_qua(oaq_sach, waqi_sach)
    except LoiPM25Error as loi:
        logging.error("That bai: %s", loi)
        return 1
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_chay_cli())
