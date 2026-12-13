"""Phan tich chenh lech PM2.5 giua ngay gio yeu va gio manh."""

from numbers import Integral, Real

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .cau_hinh import CauHinh
from .lop_co_so import (
    DuLieuRongError,
    LoiCauHinhError,
    LoiPM25Error,
    ThieuCotError,
)

NGAY = "ngay"
PM25 = "pm25_trung_binh"
SO_GIO = "so_gio_hop_le"
GIO = "wind_speed"
COT_BAT_BUOC = (NGAY, PM25, SO_GIO, GIO)


def ly_do_loai_thang(
    so_ngay: int,
    q_thap: float,
    q_cao: float,
    so_yeu: int,
    so_manh: int,
    cau_hinh_phan_tich: dict,
) -> str:
    """Xac dinh ly do loai mot thang theo quy tac phan tich.

    Tham so:
        so_ngay: so ngay hop le trong thang.
        q_thap: nguong phan vi toc do gio yeu.
        q_cao: nguong phan vi toc do gio manh.
        so_yeu: so ngay thuoc nhom gio yeu.
        so_manh: so ngay thuoc nhom gio manh.
        cau_hinh_phan_tich: tu dien chua cac nguong phan tich.

    Tra ve:
        Chuoi ma ly do loai thang; chuoi rong neu thang hop le.

    Ngoai le:
        KeyError: khi khoa cau hinh duoc truy cap khong ton tai.
    """
    if so_ngay < cau_hinh_phan_tich["so_ngay_moi_thang_toi_thieu"]:
        return "thieu_ngay"
    if pd.isna(q_thap) or pd.isna(q_cao):
        return "nguong_khong_hop_le"
    if q_thap == q_cao:
        return "hai_nguong_trung"
    if q_thap > q_cao:
        return "nguong_khong_hop_le"
    if min(so_yeu, so_manh) < cau_hinh_phan_tich["so_ngay_moi_nhom_toi_thieu"]:
        return "nhom_qua_nho"
    return ""


class PhanTich:
    """Phan tich chenh lech PM2.5 giua hai nhom toc do gio.

    Tham so:
        df: bang du lieu theo ngay da duoc lam sach.
        cau_hinh: doi tuong chua cac quy tac phan tich.

    Tra ve:
        Doi tuong quan ly du lieu va cac phuong thuc phan tich.

    Ngoai le:
        LoiCauHinhError: khi cau hinh khong hop le.
        ThieuCotError: khi thieu cot bat buoc.
        DuLieuRongError: khi bang du lieu rong.
        LoiPM25Error: khi du lieu dau vao khong hop le.
    """

    def __init__(
        self, df: pd.DataFrame, cau_hinh: CauHinh | None = None
    ) -> None:
        """Khoi tao doi tuong phan tich va kiem tra du lieu dau vao.

        Tham so:
            df: bang du lieu theo ngay da duoc lam sach.
            cau_hinh: doi tuong CauHinh; neu la None thi doc tu tep mac dinh.

        Tra ve:
            None. Khoi tao ban sao du lieu, cau hinh va khoang ngay phan tich.

        Ngoai le:
            LoiCauHinhError: khi tham so phan tich hoac khoang ngay khong hop le.
            LoiPM25Error: khi dau vao khong phai DataFrame, ngay khong hop le,
                ngay bi trung, kieu so hoac gia tri do luong khong hop le.
            DuLieuRongError: khi bang du lieu dau vao khong co dong nao.
            ThieuCotError: khi thieu cot du lieu bat buoc.
        """
        # Cho phep truyen CauHinh gia lap khi pytest; chay that doc YAML.
        self.cau_hinh = cau_hinh if cau_hinh is not None else CauHinh.tu_tep()
        self.c = self.cau_hinh["phan_tich"]
        self._kiem_tra_tham_so_phan_tich()

        if not isinstance(df, pd.DataFrame):
            raise LoiPM25Error("Dau vao phan tich phai la DataFrame.")
        if df.empty:
            raise DuLieuRongError("Bang ngay dau vao khong co dong nao.")

        thieu = sorted(set(COT_BAT_BUOC) - set(df.columns))
        if thieu:
            raise ThieuCotError(f"Bang ngay thieu cot: {', '.join(thieu)}")

        self.b = df.copy(deep=True)
        try:
            self.b[NGAY] = pd.to_datetime(self.b[NGAY], utc=True, errors="raise", format="mixed")
        except (TypeError, ValueError, OverflowError) as loi:
            raise LoiPM25Error(f"Cot '{NGAY}' chua ngay khong hop le.") from loi

        if self.b[NGAY].isna().any():
            raise LoiPM25Error(f"Cot '{NGAY}' chua gia tri thieu.")

        # Chuyen tu UTC timezone-aware ve ngay UTC khong timezone.
        self.b[NGAY] = self.b[NGAY].dt.tz_localize(None)
        if not self.b[NGAY].eq(self.b[NGAY].dt.normalize()).all():
            raise LoiPM25Error("Cot 'ngay' phai la moc 00:00 cua ngay UTC.")
        if self.b[NGAY].duplicated().any():
            raise LoiPM25Error("Cot 'ngay' co ngay UTC bi trung.")

        for cot in (PM25, SO_GIO, GIO):
            if not is_numeric_dtype(self.b[cot]):
                raise LoiPM25Error(f"Cot '{cot}' phai la kieu so, SV1 can lam sach.")

        # Xac nhan so gio 0..24 va khong cho gia tri am o cac bien do luong.
        gio = self.b[SO_GIO].dropna()
        if ((gio < 0) | (gio > 24) | ~np.isfinite(gio)).any():
            raise LoiPM25Error("'so_gio_hop_le' phai nam trong [0, 24].")
        for cot in (PM25, GIO):
            gia_tri = self.b[cot].dropna()
            if ((gia_tri < 0) | ~np.isfinite(gia_tri)).any():
                raise LoiPM25Error(f"Cot '{cot}' chua gia tri am/vo cuc.")

        nhom_lam_sach = self.cau_hinh["lam_sach"]
        try:
            bat_dau = nhom_lam_sach.get("ngay_bat_dau", self.b[NGAY].min())
            ket_thuc = nhom_lam_sach.get("ngay_ket_thuc", self.b[NGAY].max())
            self.ngay_bat_dau = pd.Timestamp(bat_dau).normalize()
            self.ngay_ket_thuc = pd.Timestamp(ket_thuc).normalize()
        except (TypeError, ValueError) as loi:
            raise LoiCauHinhError("Khoang ngay phan tich khong hop le.") from loi
        if self.ngay_bat_dau > self.ngay_ket_thuc:
            raise LoiCauHinhError("Ngay bat dau phai khong lon hon ngay ket thuc.")

    def _kiem_tra_tham_so_phan_tich(self) -> None:
        """Kiem tra cac tham so cau hinh cua bai toan phan tich.

        Tham so:
            Khong co tham so bo sung ngoai self.

        Tra ve:
            None. Ket thuc neu cac tham so hop le.

        Ngoai le:
            LoiCauHinhError: khi thieu khoa, sai kieu, nguong so gio vuot
                24 hoac cac nguong va phan vi khong thoa dieu kien.
        """
        khoa_nguyen = (
            "so_gio_hop_le_toi_thieu",
            "so_ngay_moi_thang_toi_thieu",
            "so_ngay_moi_nhom_toi_thieu",
        )
        khoa_phan_vi = ("phan_vi_gio_yeu", "phan_vi_gio_manh")
        for khoa in (*khoa_nguyen, *khoa_phan_vi):
            if khoa not in self.c:
                raise LoiCauHinhError(f"Thieu cau hinh phan_tich.{khoa}.")
        for khoa in khoa_nguyen:
            gia_tri = self.c[khoa]
            if isinstance(gia_tri, bool) or not isinstance(gia_tri, Integral):
                raise LoiCauHinhError(f"phan_tich.{khoa} phai la so nguyen.")
            if gia_tri < 1:
                raise LoiCauHinhError(f"phan_tich.{khoa} phai >= 1.")
        if self.c["so_gio_hop_le_toi_thieu"] > 24:
            raise LoiCauHinhError("Nguong so gio khong duoc vuot 24.")

        q_yeu = self.c["phan_vi_gio_yeu"]
        q_manh = self.c["phan_vi_gio_manh"]
        if not all(isinstance(q, Real) and not isinstance(q, bool) for q in (q_yeu, q_manh)):
            raise LoiCauHinhError("Hai phan vi gio phai la so.")
        if not (0 < q_yeu < q_manh < 1):
            raise LoiCauHinhError("Can 0 < phan_vi_gio_yeu < phan_vi_gio_manh < 1.")

    def _nguong_phan_tich(
        self,
        so_gio_toi_thieu: int | None = None,
        q_yeu: float | None = None,
        q_manh: float | None = None,
    ) -> tuple[int, float, float]:
        """Xac dinh va kiem tra cac nguong phan tich.

        Tham so:
            so_gio_toi_thieu: so gio PM2.5 hop le toi thieu.
            q_yeu: phan vi xac dinh nhom gio yeu.
            q_manh: phan vi xac dinh nhom gio manh.
            Cac tham so None se su dung cau hinh mac dinh.

        Tra ve:
            Bo ba gom nguong so gio, phan vi gio yeu
            va phan vi gio manh.

        Ngoai le:
            LoiCauHinhError: khi cac nguong khong hop le.
        """
        gio = (self.c["so_gio_hop_le_toi_thieu"] if so_gio_toi_thieu is None else so_gio_toi_thieu)
        thap = (self.c["phan_vi_gio_yeu"] if q_yeu is None else q_yeu)
        cao = (self.c["phan_vi_gio_manh"] if q_manh is None else q_manh)
        if (isinstance(gio, bool) or not isinstance(gio, Integral) or not 1 <= gio <= 24):
            raise LoiCauHinhError("Nguong gio phai la so nguyen trong [1, 24].")
        if not all(isinstance(q, Real) and not isinstance(q, bool) for q in (thap, cao)):
            raise LoiCauHinhError("Phan vi gio phai la so thuc.")
        if not (0 < thap < cao < 1):
            raise LoiCauHinhError("Can 0 < q_yeu < q_manh < 1.")

        return int(gio), float(thap), float(cao)

    def ngay_hop_le(
        self,
        so_gio_toi_thieu: int | None = None,
    ) -> pd.DataFrame:
        """Chon cac ngay du dieu kien phan tich PM2.5 va toc do gio.

        Tham so:
            so_gio_toi_thieu: nguong so gio PM2.5 hop le.
                Neu la None thi su dung cau hinh mac dinh.

        Tra ve:
            Bang du lieu gom cac ngay hop le.

        Ngoai le:
            LoiCauHinhError: khi nguong phan tich khong hop le.
        """
        gio, _, _ = self._nguong_phan_tich(so_gio_toi_thieu)
        mask = (
            self.b[SO_GIO].ge(gio)
            & self.b[PM25].notna()
            & self.b[GIO].notna()
            & self.b[NGAY].between(self.ngay_bat_dau, self.ngay_ket_thuc)
        )
        return self.b.loc[mask].copy()

    def mot_thang(
        self,
        nam: int,
        thang: int,
        *,
        so_gio_toi_thieu: int | None = None,
        q_yeu: float | None = None,
        q_manh: float | None = None,
    ) -> dict[str, object]:
        """Tinh chenh lech PM2.5 trung vi giua hai nhom gio trong mot thang.

        Tham so:
            nam: nam can phan tich.
            thang: thang can phan tich, tu 1 den 12.
            so_gio_toi_thieu: nguong so gio hop le.
            q_yeu: phan vi gio yeu.
            q_manh: phan vi gio manh.
            Cac tham so None se su dung cau hinh mac dinh.

        Tra ve:
            Tu dien chua thang, so ngay, hai nguong gio, kich thuoc hai nhom,
            PM2.5 trung vi, delta va ly do loai thang.
            PM2.5 trung vi va delta la NaN neu thang khong hop le.

        Ngoai le:
            LoiPM25Error: khi thang nam ngoai khoang tu 1 den 12.
            LoiCauHinhError: khi cac nguong khong hop le.
        """
        if not 1 <= thang <= 12:
            raise LoiPM25Error("Thang phai nam trong [1, 12].")

        gio, thap, cao = self._nguong_phan_tich(so_gio_toi_thieu, q_yeu, q_manh)

        ngay = self.ngay_hop_le(gio)
        d = ngay.loc[ngay[NGAY].dt.year.eq(nam) & ngay[NGAY].dt.month.eq(thang)]
        return self._tinh_thang(d, nam, thang, thap, cao)

    def _tinh_thang(
        self, d: pd.DataFrame, nam: int, thang: int, thap: float, cao: float
    ) -> dict[str, object]:
        """Tinh thong ke cho cac ngay hop le cua mot thang.

        Tham so:
            d: bang ngay hop le cua thang can tinh.
            nam: nam cua thang can tinh.
            thang: so thu tu cua thang trong nam.
            thap: phan vi gio yeu.
            cao: phan vi gio manh.

        Tra ve:
            Ket qua thong ke va ly do loai thang.

        Ngoai le:
            KeyError: khi thieu cot du lieu hoac khoa cau hinh can thiet.
        """
        q_thap = d[GIO].quantile(thap)
        q_cao = d[GIO].quantile(cao)

        # Cac ngay bang nguong duoc giu lai; q_thap == q_cao se bi loai.
        yeu = d.loc[d[GIO].le(q_thap)]
        manh = d.loc[d[GIO].ge(q_cao)]
        ly_do = ly_do_loai_thang(len(d), q_thap, q_cao, len(yeu), len(manh), self.c)

        pm_yeu = float(yeu[PM25].median()) if not ly_do else float("nan")
        pm_manh = float(manh[PM25].median()) if not ly_do else float("nan")

        return {
            "thang": f"{nam:04d}-{thang:02d}",
            "n_ngay": int(len(d)),
            "q_thap": float(q_thap),
            "q_cao": float(q_cao),
            "n_yeu": int(len(yeu)),
            "n_manh": int(len(manh)),
            "pm_yeu": pm_yeu,
            "pm_manh": pm_manh,
            "delta": pm_yeu - pm_manh,
            "ly_do": ly_do,
        }

    def bang_thang(
        self,
        *,
        so_gio_toi_thieu: int | None = None,
        q_yeu: float | None = None,
        q_manh: float | None = None,
    ) -> pd.DataFrame:
        """Tong hop ket qua cua tat ca cac thang trong khoang nghien cuu.

        Tham so:
            so_gio_toi_thieu: nguong so gio hop le.
            q_yeu: phan vi gio yeu.
            q_manh: phan vi gio manh.
            Cac tham so None se su dung cau hinh mac dinh.

        Tra ve:
            Bang ket qua theo thang, bao gom ca cac thang
            khong du dieu kien phan tich.

        Ngoai le:
            LoiCauHinhError: khi cac nguong khong hop le.
        """
        gio, thap, cao = self._nguong_phan_tich(so_gio_toi_thieu, q_yeu, q_manh)

        return self._bang_thang_tu_ngay(self.ngay_hop_le(gio), thap, cao)

    def _bang_thang_tu_ngay(
        self, ngay: pd.DataFrame, thap: float, cao: float
    ) -> pd.DataFrame:
        """Tong hop cac thang tu bang ngay da loc.

        Tham so:
            ngay: bang ngay hop le trong khoang nghien cuu.
            thap: phan vi gio yeu.
            cao: phan vi gio manh.

        Tra ve:
            Bang thong ke theo thang, gom ca thang khong co ngay hop le.

        Ngoai le:
            KeyError: khi thieu cot du lieu hoac khoa cau hinh can thiet.
        """
        cac_thang = pd.period_range(
            self.ngay_bat_dau, self.ngay_ket_thuc, freq="M"
        )
        nhom = {
            ky: d
            for ky, d in ngay.groupby(ngay[NGAY].dt.to_period("M"), sort=False)
        }
        rong = ngay.iloc[:0]
        return pd.DataFrame([
            self._tinh_thang(nhom.get(p, rong), p.year, p.month, thap, cao)
            for p in cac_thang
        ])

    def phan_nhom_ngay(self) -> pd.DataFrame:
        """Phan nhom cac ngay theo nguong toc do gio cua tung thang.

        Tham so:
            Khong co tham so bo sung ngoai self.

        Tra ve:
            Bang ngay hop le kem thang, hai nguong gio, ly do loai thang
            va nhan nhom gio: gio_yeu, gio_manh, trung_gian hoac khong_du_mau.

        Ngoai le:
            pandas.errors.MergeError: khi bang nguong co nhieu dong cung thang
                va khong thoa rang buoc ghep many_to_one.
        """
        gio, thap, cao = self._nguong_phan_tich()
        ngay = self.ngay_hop_le(gio)
        bang = self._bang_thang_tu_ngay(ngay, thap, cao)
        return self._ghep_nhom_ngay(ngay, bang)

    def _ghep_nhom_ngay(
        self, ngay: pd.DataFrame, bang: pd.DataFrame
    ) -> pd.DataFrame:
        """Gan nhom gio tu cac nguong thang da tinh.

        Tham so:
            ngay: bang ngay hop le rieng cua lan goi hien tai.
            bang: bang thong ke theo thang.

        Tra ve:
            Bang ngay kem nguong, ly do loai thang va nhom gio.

        Ngoai le:
            pandas.errors.MergeError: khi bang nguong co thang trung lap.
        """
        ngay["thang"] = ngay[NGAY].dt.strftime("%Y-%m")
        bang = bang[["thang", "q_thap", "q_cao", "ly_do"]]
        ngay = ngay.merge(
            bang,
            on="thang",
            how="left",
            validate="many_to_one",
        )
        ngay["nhom_gio"] = "khong_du_mau"   # Gan nhan mac dinh
        hop_le = ngay["ly_do"].eq("")
        ngay.loc[hop_le, "nhom_gio"] = "trung_gian"
        ngay.loc[hop_le & ngay[GIO].le(ngay["q_thap"]), "nhom_gio"] = "gio_yeu"
        ngay.loc[hop_le & ngay[GIO].ge(ngay["q_cao"]), "nhom_gio"] = "gio_manh"
        # Doi ten cot de tranh hieu nham
        return ngay.rename(columns={"ly_do": "ly_do_thang"})

    def khi_tuong_nhom(self) -> pd.DataFrame:
        """So sanh trung vi khi tuong giua hai nhom gio trong thang hop le.

        Tham so:
            Khong co tham so bo sung ngoai self.

        Tra ve:
            Bang du lieu, moi dong la mot bien khi tuong cua mot thang.
            Gom so ngay co du lieu, trung vi cua hai nhom va chenh lech
            trung vi gio yeu tru gio manh. Trung vi la NaN neu nhom thieu
            toan bo du lieu cua bien; bang rong neu khong co nhom phu hop.

        Ngoai le:
            ThieuCotError: khi thieu cot temperature, humidity hoac pressure.
            LoiPM25Error: khi cot khi tuong khong co kieu so,
                chua gia tri vo cuc hoac nam ngoai mien gia tri
                vat ly hop le.
            pandas.errors.MergeError: khi phep ghep trong phan_nhom_ngay
                khong thoa rang buoc many_to_one.
        """

        return self._khi_tuong_nhom()

    def _khi_tuong_nhom(
        self, ngay: pd.DataFrame | None = None, bang: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Kiem tra va tong hop khi tuong theo nhom gio.

        Tham so:
            ngay: bang ngay hop le, neu da loc trong lan goi hien tai.
            bang: bang thong ke thang di kem ngay, neu da tinh.

        Tra ve:
            Bang thong ke khi tuong cua hai nhom gio theo thang.

        Ngoai le:
            ThieuCotError: khi thieu cot khi tuong.
            LoiPM25Error: khi du lieu khi tuong khong hop le.
            pandas.errors.MergeError: khi bang nguong co thang trung lap.
        """
        cac_bien = ("temperature", "humidity", "pressure",)
        cot_ket_qua = (
            "thang",
            "bien",
            "n_yeu_co_du_lieu",
            "n_manh_co_du_lieu",
            "trung_vi_yeu",
            "trung_vi_manh",
            "chenh_lech_yeu_tru_manh",
        )

        # Kiem tra cac cot khi tuong
        thieu = sorted(set(cac_bien) - set(self.b.columns))
        if thieu:
            raise ThieuCotError(f"Thieu cot khi tuong: {', '.join(thieu)}.")

        # Cac cot khi tuong phai la kieu so
        for bien in cac_bien:
            if not is_numeric_dtype(self.b[bien]):
                raise LoiPM25Error(f"Cot '{bien}' phai co kieu so.")

            gia_tri = self.b[bien].dropna()
            if not np.isfinite(gia_tri).all():
                raise LoiPM25Error(f"Cot '{bien}' chua gia tri vo cuc.")
            if bien == "humidity":
                if not gia_tri.between(0, 100).all():
                    raise LoiPM25Error("Do am phai nam trong [0, 100].")
            if bien == "pressure":
                if gia_tri.le(0).any():
                    raise LoiPM25Error("Ap suat phai la so duong.")

        if ngay is None or bang is None:
            ngay = self.phan_nhom_ngay()
        else:
            ngay = self._ghep_nhom_ngay(ngay, bang)
        ngay = ngay.loc[ngay["nhom_gio"].isin(("gio_yeu", "gio_manh"))]

        ket_qua = []

        # Phan tich rieng tung thang
        for thang, du_lieu in ngay.groupby("thang", sort=True):
            yeu = du_lieu.loc[du_lieu["nhom_gio"].eq("gio_yeu")]
            manh = du_lieu.loc[du_lieu["nhom_gio"].eq("gio_manh")]

            # Phan tich tung bien khi tuong
            for bien in cac_bien:
                a = yeu[bien].dropna()
                b = manh[bien].dropna()

                # Trung vi
                m_yeu = float(a.median()) if not a.empty else float("nan")
                m_manh = float(b.median()) if not b.empty else float("nan")
                ket_qua.append({
                    "thang": thang,
                    "bien": bien,
                    "n_yeu_co_du_lieu": int(len(a)),
                    "n_manh_co_du_lieu": int(len(b)),
                    "trung_vi_yeu": m_yeu,
                    "trung_vi_manh": m_manh,
                    "chenh_lech_yeu_tru_manh": (m_yeu - m_manh),
                })
        return pd.DataFrame(ket_qua, columns=cot_ket_qua,)

    def thang_chenh_lech_lon(self) -> pd.DataFrame:
        """Chon cac thang co tri tuyet doi delta lon va ghep ket qua khi tuong.

        Tham so:
            Khong co tham so bo sung ngoai self.

        Tra ve:
            Bang du lieu cac thang hop le co |delta| lon hon hoac bang
            nguong phan vi cau hinh, kem delta, |delta|, nguong va cac
            thong ke khi tuong theo bien. Bang rong co du cot neu khong
            co thang hop le.

        Ngoai le:
            LoiCauHinhError: khi phan_vi_delta_lon khong la so huu han
                trong khoang (0, 1).
            ThieuCotError: khi can ghep khi tuong nhung thieu cot bat buoc.
            LoiPM25Error: khi cot khi tuong khong co kieu so,
                chua gia tri vo cuc hoac nam ngoai mien gia tri
                vat ly hop le.
            pandas.errors.MergeError: khi phep ghep khong thoa rang buoc
                so luong dong theo khoa thang.
        """

        # Doc va kiem tra cau hinh
        phan_vi = self.c.get("phan_vi_delta_lon")
        if (
            isinstance(phan_vi, bool)
            or not isinstance(phan_vi, Real)
            or not np.isfinite(phan_vi)
            or not (0 < phan_vi < 1)
        ):
            raise LoiCauHinhError("phan_tich.phan_vi_delta_lon phai la so trong (0, 1).")

        # Lay ket qua phan tich theo huong
        gio, thap, cao = self._nguong_phan_tich()
        ngay = self.ngay_hop_le(gio)
        bang = self._bang_thang_tu_ngay(ngay, thap, cao)
        hop_le = bang.loc[
            bang["ly_do"].eq("") & bang["delta"].notna(),
            ["thang", "delta"],
        ].copy()

        # Xac dinh cau truc bang dau ra
        cot_khi_tuong = [
            "bien",
            "n_yeu_co_du_lieu",
            "n_manh_co_du_lieu",
            "trung_vi_yeu",
            "trung_vi_manh",
            "chenh_lech_yeu_tru_manh",
        ]
        cot_dau_ra = [
            "thang",
            "delta",
            "delta_tuyet_doi",
            "nguong_delta_tuyet_doi",
            *cot_khi_tuong,
        ]

        if hop_le.empty:
            return pd.DataFrame(columns=cot_dau_ra)

        hop_le["delta_tuyet_doi"] = (hop_le["delta"].abs()) # Tri tuyet doi delta
        nguong = float(hop_le["delta_tuyet_doi"].quantile(phan_vi)) # Phan vi tren thang hop le

        # Chon thang co |delta| lon
        noi_bat = hop_le.loc[hop_le["delta_tuyet_doi"].ge(nguong)].copy()
        noi_bat["nguong_delta_tuyet_doi"] = nguong

        khi_tuong = self._khi_tuong_nhom(ngay, bang)
        ket_qua = noi_bat.merge(
            khi_tuong,
            on="thang",
            how="left",
            validate="one_to_many"
        )
        return (
            ket_qua[cot_dau_ra].sort_values(["thang", "bien"]).reset_index(drop=True)
        )

    def do_nhay(self) -> pd.DataFrame:
        """Danh gia do nhay cua ket qua theo bon kich ban.

        Tham so:
            Khong co tham so bo sung ngoai self.
            Cac nguong thay the duoc lay tu cau hinh do_nhay.

        Tra ve:
            Bang ket qua gom bon kich ban, so thang hop le,
            trung vi delta, thay doi so voi kich ban goc
            va chenh lech tren cac thang hop le chung.

        Ngoai le:
            LoiCauHinhError: khi thieu cau hinh do nhay
                hoac cac nguong thay the khong hop le.
        """
        # Doc cau hinh do nhay
        c = self.c.get("do_nhay")
        if not isinstance(c, dict):
            raise LoiCauHinhError("Thieu phan_tich.do_nhay trong cau_hinh.yaml.")

        try:
            gio_moi = c["so_gio_thay_the"]
            yeu_moi = c["phan_vi_gio_yeu_thay_the"]
            manh_moi = c["phan_vi_gio_manh_thay_the"]
        except KeyError as loi:
            raise LoiCauHinhError("Thieu nguong trong phan_tich.do_nhay.") from loi

        # Kiem tra nguong thay the
        if any(q is None for q in (gio_moi, yeu_moi, manh_moi)):
            raise LoiCauHinhError("Nguong thay the khong duoc la None.")

        gio_moi, yeu_moi, manh_moi = self._nguong_phan_tich(gio_moi, yeu_moi, manh_moi)

        # Lay nguong goc
        gio_goc, yeu_goc, manh_goc = self._nguong_phan_tich()

        kich_ban = (
            ("goc", gio_goc, yeu_goc, manh_goc),
            ("doi_gio", gio_moi, yeu_goc, manh_goc),
            ("doi_phan_vi", gio_goc, yeu_moi, manh_moi),
            ("doi_ca_hai", gio_moi, yeu_moi, manh_moi),
        )
        bang_goc = self.bang_thang()
        goc = bang_goc.loc[bang_goc["ly_do"].eq(""), ["thang", "delta"]]
        delta_goc = (float(goc["delta"].median()) if not goc.empty else float("nan"))

        ket_qua = []
        for ten, gio, yeu, manh in kich_ban:
            if (gio, yeu, manh) == (gio_goc, yeu_goc, manh_goc):
                hop_le, delta = goc, delta_goc
            else:
                bang = self.bang_thang(
                    so_gio_toi_thieu=gio, q_yeu=yeu, q_manh=manh
                )
                hop_le = bang.loc[bang["ly_do"].eq(""), ["thang", "delta"]]
                delta = float(hop_le["delta"].median())

            # Xac dinh cac thang hop le chung
            chung = goc.merge(
                hop_le,
                on="thang",
                how="inner",
                suffixes=("_goc", "_moi"),
                validate="one_to_one",
            )

            # Trung vi chenh lech tren cung mot thang
            chenh_cung_thang = (
                float(
                    (chung["delta_moi"] - chung["delta_goc"]).median()
                )
                if not chung.empty else float("nan")
            )

            ket_qua.append({
                "kich_ban": ten,
                "so_gio_toi_thieu": gio,
                "phan_vi_yeu": yeu,
                "phan_vi_manh": manh,
                "so_thang_hop_le": int(len(hop_le)),
                "trung_vi_delta": delta,
                "thay_doi_trung_vi_so_voi_goc": delta - delta_goc,
                "so_thang_chung": int(len(chung)),
                "trung_vi_chenh_delta_cung_thang": chenh_cung_thang,
            })

        return pd.DataFrame(ket_qua)

    def tra_loi(self) -> dict[str, object]:
        """Tong hop cau tra loi dinh luong cho toan ky nghien cuu.

        Tham so:
            Khong co tham so bo sung ngoai self.

        Tra ve:
            Tu dien chua so ngay hop le, tong so thang, so thang hop le,
            so thang bi loai, trung vi delta cua cac thang hop le va don vi.

        Ngoai le:
            DuLieuRongError: khi khong co thang nao du dieu kien phan tich.
        """
        gio, thap, cao = self._nguong_phan_tich()
        ngay = self.ngay_hop_le(gio)
        bang = self._bang_thang_tu_ngay(ngay, thap, cao)
        hop_le = bang.loc[bang["ly_do"].eq("")]
        if hop_le.empty:
            raise DuLieuRongError("Khong co thang nao du dieu kien phan tich.")
        return {
            "so_ngay_hop_le": int(len(ngay)),
            "so_thang": int(len(bang)),
            "so_thang_hop_le": int(len(hop_le)),
            "so_thang_bi_loai": int(len(bang) - len(hop_le)),
            "trung_vi_delta": float(hop_le["delta"].median()),
            "don_vi": "µg/m³",
        }

    def theo_nhom(self, theo: list[str]) -> pd.DataFrame:
        """Tong hop so ngay va trung vi PM2.5, toc do gio theo cac cot nhom.

        Tham so:
            theo: danh sach khong rong cac ten cot dung de nhom.

        Tra ve:
            Bang moi, moi dong la mot nhom, kem so ngay, PM2.5 trung vi
            va toc do gio trung vi.

        Ngoai le:
            LoiPM25Error: khi theo khong phai danh sach hoac danh sach rong.
            ThieuCotError: khi mot ten cot trong theo khong ton tai trong bang nhom.
        """
        if not isinstance(theo, list) or not theo:
            raise LoiPM25Error("'theo' phai la danh sach cot khong rong.")
        ngay = self.ngay_hop_le()
        ngay["nam"] = ngay[NGAY].dt.year
        ngay["thang"] = ngay[NGAY].dt.month
        thieu = sorted(set(theo) - set(ngay.columns))
        if thieu:
            raise ThieuCotError(f"Khong co cot nhom: {', '.join(thieu)}")
        return (
            ngay.groupby(theo, dropna=False)
            .agg(
                n_ngay=(NGAY, "size"),
                pm25_trung_vi=(PM25, "median"),
                gio_trung_vi=(GIO, "median"),
            )
            .reset_index()
        )


def tong_hop(df: pd.DataFrame, theo: list[str]) -> pd.DataFrame:
    """Tong hop so lieu theo cac cot duoc chi dinh.

    Tham so:
        df: bang du lieu theo ngay da duoc lam sach.
        theo: danh sach ten cot dung de nhom.

    Tra ve:
        Bang moi, moi dong la mot nhom, kem so ngay, PM2.5 trung vi
        va toc do gio trung vi.

    Ngoai le:
        ThieuCotError: khi thieu cot bat buoc hoac cot dung de nhom.
        LoiPM25Error: khi du lieu dau vao hoac theo khong hop le.
        DuLieuRongError: khi bang du lieu dau vao rong.
        LoiCauHinhError: khi cau hinh phan tich hoac khoang ngay khong hop le.
    """
    return PhanTich(df).theo_nhom(theo)


def tra_loi_cau_hoi(df: pd.DataFrame) -> dict[str, object]:
    """Tra loi cau hoi nghien cuu ve chenh lech PM2.5 trong toan ky.

    Tham so:
        df: bang du lieu theo ngay da duoc lam sach.

    Tra ve:
        Tu dien chua so ngay hop le, so thang, so thang hop le,
        so thang bi loai, trung vi delta va don vi.

    Ngoai le:
        DuLieuRongError: khi bang dau vao rong hoac khong co thang hop le.
        ThieuCotError: khi bang dau vao thieu cot bat buoc.
        LoiPM25Error: khi du lieu dau vao khong hop le.
        LoiCauHinhError: khi cau hinh phan tich hoac khoang ngay khong hop le.
    """
    return PhanTich(df).tra_loi()
