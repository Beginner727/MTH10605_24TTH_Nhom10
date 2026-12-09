"""Cac lop lam sach, thong ke khuyet tat va hop nhat du lieu OpenAQ - WAQI."""

import logging
from pathlib import Path
import pandas as pd

from .cau_hinh import CauHinh
from .lop_co_so import CotToanThieuError, DuLieuRongError, LoiPM25Error, ThieuCotError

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
        if "Specie" in tap_cot or "Date" in tap_cot:
            loai, cot_bat_buoc = "waqi", BoLamSach.COT_WAQI
            cot_trong_yeu = ("Date", "Specie", "median")
        elif "thoi_gian_utc" in tap_cot or "pm25" in tap_cot:
            loai, cot_bat_buoc = "openaq", BoLamSach.COT_OPENAQ
            cot_trong_yeu = ("thoi_gian_utc", "pm25")
        else:
            raise ThieuCotError("Bang khong khop luoc do cot cua OpenAQ hay WAQI.")

        thieu = [cot for cot in cot_bat_buoc if cot not in tap_cot]
        if thieu:
            raise ThieuCotError(f"Bang {loai} thieu cot bat buoc: {thieu}.")
        for cot in cot_trong_yeu:
            if BoLamSach._la_thieu(df[cot]).all():
                raise CotToanThieuError(f"Cot bat buoc '{cot}' toan gia tri thieu.")
        return loai

    @staticmethod
    def _la_thieu(s: pd.Series) -> pd.Series:
        """Danh dau cac o NaN hoac chuoi chi chua khoang trang."""
        ket_qua = s.isna()
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            ket_qua = ket_qua | (s.fillna("").astype(str).str.strip() == "")
        return ket_qua

    def _lam_sach_openaq(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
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
        don_vi_goc = bang["don_vi"].astype("string")
        don_vi = don_vi_goc.str.strip().replace(self.quy_tac_don_vi)

        co_chu = bang["co_loi"].astype("string").str.strip().str.lower()
        co_da_doc = co_chu.map({
            "true": True, "1": True, "1.0": True,
            "false": False, "0": False, "0.0": False,
        })
        co_sai = co_da_doc.isna() & ~self._la_thieu(bang["co_loi"])
        co_loi = co_da_doc.eq(True)

        gio_hop_le = moc_gio.notna()
        pm25_hop_le = gia_tri.notna() & (gia_tri >= pm25_min)
        if loai_co:
            pm25_hop_le = pm25_hop_le & ~co_loi
        don_vi_hop_le = don_vi.eq(don_vi_chuan).fillna(False)
        hop_le = gio_hop_le & pm25_hop_le & don_vi_hop_le & ~co_sai

        # Dem theo quy tac loc. Gia tri thieu da duoc dem rieng.
        sai_gio = ~gio_hop_le & ~self._la_thieu(bang["thoi_gian_utc"])
        sai_pm25 = ~pm25_hop_le & ~self._la_thieu(bang["pm25"])
        sai_don_vi = ~don_vi_hop_le & ~self._la_thieu(bang["don_vi"])
        kieu_sai = int(sai_gio.sum() + sai_pm25.sum() + sai_don_vi.sum() + co_sai.sum())
        danh_muc = int((don_vi_goc.ne(don_vi) & hop_le).sum())

        bang = bang.loc[hop_le].copy()
        bang["thoi_gian_utc"] = moc_gio.loc[hop_le].dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        bang["pm25"] = gia_tri.loc[hop_le].astype("float64")
        bang["don_vi"] = don_vi.loc[hop_le].astype("object")
        bang["co_loi"] = co_loi.loc[hop_le].astype(bool)

        bang = bang.sort_values("thoi_gian_utc", kind="mergesort")
        truoc_khu_trung = len(bang)
        bang = bang.drop_duplicates(subset=["thoi_gian_utc"], keep="first")
        thong_ke = {
            "gia_tri_thieu": self._dem_o_thieu(df, self.COT_OPENAQ),
            "ban_ghi_trung": truoc_khu_trung - len(bang),
            "kieu_sai": kieu_sai,
            "danh_muc_chuan_hoa": danh_muc,
        }
        return bang.reset_index(drop=True), thong_ke

    def _dem_o_thieu(self, bang: pd.DataFrame, cac_cot: tuple[str, ...]) -> int:
        """Dem cac o thieu trong nhom cot duoc kiem tra."""
        return sum(int(self._la_thieu(bang[cot]).sum()) for cot in cac_cot)

    def _lam_sach_waqi(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Lam sach bang theo ngay cua WAQI ma khong sua bang goc."""
        bang = df.copy(deep=True)
        ngay = pd.to_datetime(
            bang["Date"], format="mixed", errors="coerce"
        )
        specie_goc = bang["Specie"].astype("string")
        specie_chuan = specie_goc.str.strip().str.lower().replace(self.quy_tac_specie)

        ngay_hop_le = ngay.notna()
        specie_hop_le = ~self._la_thieu(bang["Specie"])
        sai_ngay = ~ngay_hop_le & ~self._la_thieu(bang["Date"])
        kieu_sai = int(sai_ngay.sum())

        cot_so_ep = {}
        so_hop_le = pd.Series(True, index=bang.index)
        for cot in self.COT_SO_WAQI:
            so = pd.to_numeric(bang[cot], errors="coerce")
            cot_so_ep[cot] = so
            cot_hop_le = so.notna()
            if cot == "count":
                cot_hop_le = cot_hop_le & (so > 0)
            so_hop_le = so_hop_le & cot_hop_le
            kieu_sai += int((~cot_hop_le & ~self._la_thieu(bang[cot])).sum())

        hop_le = ngay_hop_le & specie_hop_le & so_hop_le
        danh_muc = int((specie_goc.ne(specie_chuan) & hop_le).sum())
        bang = bang.loc[hop_le].copy()
        bang["Date"] = ngay.loc[hop_le].dt.strftime("%Y-%m-%d")
        bang["Country"] = (
            bang["Country"].astype(str).str.strip().astype("object")
        )
        bang["City"] = bang["City"].astype(str).str.strip().astype("object")
        bang["Specie"] = specie_chuan.loc[hop_le].astype("object")
        for cot in self.COT_SO_WAQI:
            bang[cot] = cot_so_ep[cot].loc[hop_le].astype("float64")

        khoa_trung = ["Date", "Country", "City", "Specie"]
        bang = bang.sort_values(
            by=khoa_trung + ["count"],
            ascending=[True, True, True, True, False],
            kind="mergesort",
        )
        truoc_khu_trung = len(bang)
        bang = bang.drop_duplicates(subset=khoa_trung, keep="first")
        thong_ke = {
            "gia_tri_thieu": self._dem_o_thieu(df, self.COT_WAQI),
            "ban_ghi_trung": truoc_khu_trung - len(bang),
            "kieu_sai": kieu_sai,
            "danh_muc_chuan_hoa": danh_muc,
        }
        return bang.reset_index(drop=True), thong_ke

    def _xu_ly(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Chon quy tac theo nguon va tra ca bang sach lan thong ke."""
        if self._xac_dinh_loai_bang(df) == "openaq":
            return self._lam_sach_openaq(df)
        return self._lam_sach_waqi(df)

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
        bang_sach, _ = self._xu_ly(df)
        return bang_sach

    def thong_ke(
        self, truoc: pd.DataFrame, sau: pd.DataFrame
    ) -> dict[str, int]:
        """Dem so luong 4 nhom khuyet tat da xu ly giua bang truoc va sau.

        Tham so:
            truoc: bang du lieu truoc khi lam sach.
            sau: bang du lieu sau khi lam sach.

        Tra ve:
            Bon bo dem: o thieu trong cac cot kiem tra, dong bi khu trung,
            gia tri sai quy tac loc, va o danh muc da chuan hoa truoc khu trung.

        Ngoai le:
            DuLieuRongError: khi bang truoc rong.
            ThieuCotError: khi bang truoc thieu cot bat buoc.
            CotToanThieuError: khi cot trong yeu toan gia tri thieu.
            LoiPM25Error: khi so dong cua bang sau khong khop quy tac lam sach.
        """
        bang_sach, thong_ke = self._xu_ly(truoc)
        if len(sau) != len(bang_sach):
            raise LoiPM25Error(
                f"Bang sau co {len(sau)} dong, quy tac lam sach cho {len(bang_sach)} dong."
            )
        nhat_ky.info("Lam sach loai %d dong.", len(truoc) - len(sau))
        return thong_ke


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
            LoiPM25Error: khi WAQI trung khoa ngay va bien khi tuong.
        """
        cfg_ls = self._cau_hinh["lam_sach"]
        tu_ngay = str(cfg_ls["ngay_bat_dau"])
        den_ngay = str(cfg_ls["ngay_ket_thuc"])
        ds_bien = list(cfg_ls["bien_khi_tuong"])

        for ten_nguon, bang, cot_can in (
            ("OpenAQ", df_openaq_sach, {"thoi_gian_utc", "pm25"}),
            ("WAQI", df_waqi_sach, {"Date", "Specie", "median"}),
        ):
            cot_thieu = sorted(cot_can - set(bang.columns))
            if cot_thieu:
                raise ThieuCotError(f"Bang {ten_nguon} thieu cot: {cot_thieu}.")

        oaq = df_openaq_sach.copy()
        oaq["ngay"] = oaq["thoi_gian_utc"].str.slice(0, 10)
        oaq = oaq[(oaq["ngay"] >= tu_ngay) & (oaq["ngay"] <= den_ngay)].copy()

        pm_ngay = (
            oaq.groupby("ngay", as_index=False)
            .agg(
                pm25_trung_binh=("pm25", "mean"),
                so_gio_hop_le=("pm25", "count"),
            )
        )

        waqi = df_waqi_sach[
            (df_waqi_sach["Date"] >= tu_ngay)
            & (df_waqi_sach["Date"] <= den_ngay)
            & (df_waqi_sach["Specie"].isin(ds_bien))
        ].copy()

        khoa_waqi = ["Date", "Specie"]
        trung = waqi.duplicated(subset=khoa_waqi, keep=False)
        if trung.any():
            khoa = waqi.loc[trung, khoa_waqi].iloc[0]
            raise LoiPM25Error(
                f"WAQI trung khoa Date–Specie: {khoa['Date']}, {khoa['Specie']}. "
                "Kiem tra du lieu da loc dung thanh pho."
            )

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

        if "wind_speed" not in waqi_rong.columns:
            waqi_rong["wind_speed"] = float("nan")

        bang_gio = oaq.merge(waqi_rong, on="ngay", how="left")

        ngay_lich = pd.date_range(tu_ngay, den_ngay, freq="D").strftime("%Y-%m-%d")
        lich_day_du = pd.DataFrame({"ngay": ngay_lich})
        bang_ngay = lich_day_du.merge(pm_ngay, on="ngay", how="left")
        bang_ngay = bang_ngay.merge(waqi_rong, on="ngay", how="left")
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
            LoiPM25Error: khi WAQI trung khoa ngay va bien khi tuong.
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
        cac_bang = {
            "openaq_sach": df_openaq_sach,
            "waqi_sach": df_waqi_sach,
            "khoa_lech": khoa_lech,
            "gio_hop_nhat": bang_gio,
            "ngay_sach": bang_ngay,
        }
        for ten, bang in cac_bang.items():
            tep = ket_qua_tep[ten]
            tep.parent.mkdir(parents=True, exist_ok=True)
            bang.to_csv(tep, index=False, encoding="utf-8")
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
        LoiPM25Error: khi so dong cua bang sau khong khop quy tac lam sach.
    """
    return BoLamSach().thong_ke(truoc, sau)
