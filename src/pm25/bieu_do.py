"""Truc quan hoa ket qua phan tich PM2.5 va toc do gio."""
from pathlib import Path
from numbers import Real, Integral

import pandas as pd
import matplotlib.dates as mdates

from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.container import BarContainer
from matplotlib.backends.backend_agg import FigureCanvasAgg

from .cau_hinh import CauHinh
from .phan_tich import PhanTich
from .lop_co_so import LoiCauHinhError

class BieuDo:
    """Truc quan hoa ket qua phan tich PM2.5 va toc do gio.

    Tham so:
        df: bang du lieu theo ngay da duoc lam sach.
        cau_hinh: doi tuong chua cac tham so phan tich
            va cau hinh truc quan hoa.

    Tra ve:
        Doi tuong BieuDo quan ly qua trinh truc quan hoa
        va xuat bieu do.

    Ngoai le:
        LoiCauHinhError: khi cau hinh khong hop le.
        ThieuCotError: khi thieu cot du lieu bat buoc.
        DuLieuRongError: khi bang du lieu dau vao rong.
        LoiPM25Error: khi du lieu dau vao khong hop le.
    """

    FONT_TIEU_DE = 16
    FONT_TIEU_DE_PHU = 13
    FONT_NHAN_TRUC = 12
    FONT_MAC_DINH = 10

    def __init__(
        self,
        df: pd.DataFrame,
        cau_hinh: CauHinh | None = None,
    ) -> None:
        """Khoi tao doi tuong truc quan hoa du lieu.

        Tham so:
            df: bang du lieu theo ngay da duoc lam sach.
            cau_hinh: doi tuong CauHinh, neu la None thi
                su dung cau hinh mac dinh.

        Tra ve:
            None. Khoi tao doi tuong phan tich va bang thang.

        Ngoai le:
            LoiCauHinhError: khi cau hinh khong hop le.
            ThieuCotError: khi bang du lieu thieu cot bat buoc.
            DuLieuRongError: khi bang du lieu rong.
            LoiPM25Error: khi du lieu dau vao khong hop le.
        """
        self.pt = PhanTich(df, cau_hinh)
        self.cau_hinh = self.pt.cau_hinh
        self.c = self.cau_hinh["bieu_do"]

        self.dpi = self.c.get("dpi" , 150)
        if (
            isinstance(self.dpi, bool)
            or not isinstance(self.dpi, Integral)
            or self.dpi < 150
        ):
            raise LoiCauHinhError("bieu_do.dpi phai la so nguyen tu 150 tro len.")

        kich_thuoc = self.c.get("kich_thuoc")
        if (
            not isinstance(kich_thuoc, (list, tuple))
            or len(kich_thuoc) != 2
            or not all(
                isinstance(x, Real)
                and not isinstance(x, bool)
                and 0 < x < float("inf")
                for x in kich_thuoc
            )
        ):
            raise LoiCauHinhError("bieu_do.kich_thuoc phai gom hai so duong huu han.")

        self.kich_thuoc = tuple(kich_thuoc)
        self.bang = self.pt.bang_thang()
        self.thang = pd.to_datetime(self.bang["thang"], format="%Y-%m")

    def _luu_hinh(
        self,
        fig: Figure,
        thu_muc_ra: str | Path,
        ten_tep: str,
    ) -> Path:
        """Luu bieu do duoi dinh dang PNG.

        Tham so:
            fig: doi tuong Figure can luu.
            thu_muc_ra: thu muc chua bieu do dau ra.
            ten_tep: ten tep PNG.

        Tra ve:
            Duong dan den tep bieu do da luu.

        Ngoai le:
            OSError: khi khong the tao thu muc hoac ghi tep.
        """
        thu_muc = Path(thu_muc_ra)
        thu_muc.mkdir(parents=True, exist_ok=True)
        duong_dan = thu_muc / ten_tep

        FigureCanvasAgg(fig)
        fig.savefig(
            duong_dan,
            dpi=self.dpi,
            bbox_inches="tight",
            format="png",
        )

        return duong_dan

    def _dinh_dang_truc_thang(
        self,
        ax: Axes,
    ) -> None:
        """Dinh dang truc thoi gian theo khoang nghien cuu.

        Tham so:
            ax: doi tuong Axes can dinh dang.

        Tra ve:
            None. Cap nhat nhan va luoi cua truc toa do.

        Ngoai le:
            Khong co ngoai le nghiep vu duoc khai bao truc tiep.
        """
        locator = mdates.AutoDateLocator(minticks=3, maxticks=10)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_xlabel("Time (month/year)", fontsize=self.FONT_NHAN_TRUC)
        ax.grid(axis="y", alpha=0.25)

    def ve_do_phu_du_lieu(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """Ve so ngay hop le theo tung thang.

        Tham so:
            thu_muc_ra: thu muc chua bieu do dau ra.

        Tra ve:
            Duong dan den tep bieu do do phu du lieu.

        Ngoai le:
            OSError: khi khong the ghi tep bieu do.
        """
        fig = Figure(figsize=self.kich_thuoc)
        ax = fig.subplots()
        ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)

        hop_le = self.bang["ly_do"].eq("")
        nguong = self.pt.c["so_ngay_moi_thang_toi_thieu"]

        ax.bar(
            self.thang[hop_le],
            self.bang.loc[hop_le, "n_ngay"],
            width=20,
            color="steelblue",
            label="Valid months",
        )
        ax.bar(
            self.thang[~hop_le],
            self.bang.loc[~hop_le, "n_ngay"],
            width=20,
            color="indianred",
            label="Excluded months",
        )
        ax.axhline(
            y=nguong,
            color="darkorange",
            linestyle="--",
            label=f"Minimum: {nguong} days",
        )
        ax.set_title("Monthly Data Coverage", fontsize=self.FONT_TIEU_DE)
        ax.set_ylabel("Number of valid days", fontsize=self.FONT_NHAN_TRUC)
        ax.legend(fontsize=self.FONT_MAC_DINH)

        self._dinh_dang_truc_thang(ax)

        return self._luu_hinh(fig, thu_muc_ra, "01_do_phu_du_lieu.png")

    def ve_pm_hai_nhom_gio(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """So sanh PM2.5 trung vi giua hai nhom gio.

        Tham so:
            thu_muc_ra: thu muc chua bieu do ra.

        Tra ve:
            Duong dan den tep bieu do PM2.5 hai nhom gio.

        Ngoai le:
            OSError: khi khong the ghi tep bieu do.
        """
        fig = Figure(figsize=self.kich_thuoc)
        ax = fig.subplots()
        ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)

        ax.plot(
            self.thang,
            self.bang["pm_yeu"],
            color="darkorange",
            marker="o",
            markersize=3,
            label="Low wind speed",
        )
        ax.plot(
            self.thang,
            self.bang["pm_manh"],
            color="steelblue",
            marker="o",
            markersize=3,
            label="High wind speed",
        )
        ax.set_title("Monthly Median PM2.5 by Wind Speed Group", fontsize=self.FONT_TIEU_DE)
        ax.set_ylabel("Median PM2.5 (µg/m³)", fontsize=self.FONT_NHAN_TRUC)
        ax.legend(fontsize=self.FONT_MAC_DINH)

        self._dinh_dang_truc_thang(ax)

        return self._luu_hinh(fig, thu_muc_ra, "02_pm25_hai_nhom_gio.png")

    def ve_delta_theo_thang(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """Ve chenh lech PM2.5 giua hai nhom gio theo thang.

        Tham so:
            thu_muc_ra: thu muc chua bieu do dau ra.

        Tra ve:
            Duong dan den tep bieu do delta theo thang.

        Ngoai le:
            OSError: khi khong the ghi tep bieu do.
        """
        fig = Figure(figsize=self.kich_thuoc)
        ax = fig.subplots()
        ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)

        hop_le = (self.bang["ly_do"].eq("") & self.bang["delta"].notna())
        duong = hop_le & self.bang["delta"].ge(0)
        am = hop_le & self.bang["delta"].lt(0)

        ax.bar(
            self.thang[duong],
            self.bang.loc[duong, "delta"],
            width=20,
            color="steelblue",
            label="Δ ≥ 0",
        )
        ax.bar(
            self.thang[am],
            self.bang.loc[am, "delta"],
            width=20,
            color="indianred",
            label="Δ < 0",
        )
        ax.axhline(
            y=0,
            color="black",
            linestyle="--",
            linewidth=1,
        )

        if hop_le.any():
            trung_vi = self.bang.loc[hop_le, "delta"].median()
            ax.axhline(
                y=trung_vi,
                color="darkorange",
                linestyle="--",
                label=f"Overall median: {trung_vi:.2f} µg/m³",
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No valid months",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=self.FONT_MAC_DINH,
            )
        ax.set_title("Monthly PM2.5 Differences: Low vs. High Wind Speed", fontsize=self.FONT_TIEU_DE)
        ax.set_ylabel("PM2.5 Differences (µg/m³)", fontsize=self.FONT_NHAN_TRUC)

        # Giu cau truc thoi gian cho ca cac thang bi loai.
        ax.set_xlim(
            self.thang.min() - pd.Timedelta(days=15),
            self.thang.max() + pd.Timedelta(days=15),
        )
        ax.legend(fontsize=self.FONT_MAC_DINH)

        self._dinh_dang_truc_thang(ax)

        return self._luu_hinh(fig, thu_muc_ra, "03_delta_theo_thang.png")

    def ve_phan_bo_delta(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """Ve phan bo chenh lech PM2.5 cua cac thang hop le.

        Tham so:
            thu_muc_ra: thu muc chua chua bieu do dau ra.

        Tra ve:
            Duong dan den tep bieu do phan bo delta.

        Ngoai le:
            OSError: khi khong the ghi tep bieu do.
        """
        fig = Figure(figsize=self.kich_thuoc)
        ax = fig.subplots()
        ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)

        hop_le = (self.bang["ly_do"].eq("") & self.bang["delta"].notna())
        delta = self.bang.loc[hop_le, "delta"]
        if not delta.empty:
            ax.hist(
                delta,
                bins="auto",
                color="steelblue",
                edgecolor="black",
                alpha=0.8,
                label="Monthly differences",
            )
            trung_vi = delta.median()
            ax.axvline(
                x=trung_vi,
                color="darkorange",
                linestyle="--",
                linewidth=2,
                label=f"Overall median: {trung_vi:.2f} µg/m³",
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No valid months",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=self.FONT_MAC_DINH,
            )
        ax.axvline(
            x=0,
            color="indianred",
            linestyle="--",
            linewidth=1.5,
            label="Zero difference",
        )
        ax.set_title("Distribution of Monthly PM2.5 Differences", fontsize=self.FONT_TIEU_DE)
        ax.set_xlabel("PM2.5 differences (µg/m³)", fontsize=self.FONT_NHAN_TRUC)
        ax.set_ylabel("Frequency (months)", fontsize=self.FONT_NHAN_TRUC)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=self.FONT_MAC_DINH)

        return self._luu_hinh(fig, thu_muc_ra, "04_phan_bo_delta.png")

    def ve_khi_tuong_thang_lon(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """Ve chenh lech khi tuong cua cac thang noi bat.

        Tham so:
            thu_muc_ra: thu muc chua bieu do dau ra.

        Tra ve:
            Duong dan den tep bieu do chenh lech khi tuong.

        Ngoai le:
            LoiCauHinhError: khi nguong phan vi delta khong hop le.
            ThieuCotError: khi thieu cot khi tuong bat buoc.
            LoiPM25Error: khi du lieu khi tuong khong hop le.
            OSError: khi khong the ghi tep bieu do.
        """
        bang = self.pt.thang_chenh_lech_lon()
        fig = Figure(figsize=self.kich_thuoc, layout="constrained")
        fig.get_layout_engine().set(
            h_pad=0.08,
            w_pad=0.08,
            hspace=0.12,
        )
        axes = fig.subplots(3, 1, sharex=True)
        for ax in axes:
            ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)

        cac_bien = (
            ("temperature", "Temperature", "Differences (°C)"),
            ("humidity", "Relative Humidity", "Differences (pp)"),
            ("pressure", "Atmospheric Pressure", "Differences (hPa)"),
        )
        cot_chenh_lech = "chenh_lech_yeu_tru_manh"
        cac_thang = sorted(bang["thang"].unique().tolist())
        vi_tri = list(range(len(cac_thang)))

        for ax, (bien, tieu_de, nhan_y) in zip(axes, cac_bien):
            d = (bang.loc[bang["bien"].eq(bien)].set_index("thang").reindex(cac_thang))
            chenh_lech = d[cot_chenh_lech]
            duong = chenh_lech.ge(0)
            am = chenh_lech.lt(0)

            ax.bar(
                [i for i, hop_le in zip(vi_tri, duong) if hop_le],
                chenh_lech.loc[duong],
                color="steelblue",
                label="Difference ≥ 0",
            )
            ax.bar(
                [i for i, hop_le in zip(vi_tri, am) if hop_le],
                chenh_lech.loc[am],
                color="indianred",
                label="Difference < 0",
            )
            ax.axhline(
                y=0,
                color="black",
                linestyle="--",
                linewidth=1,
            )

            if chenh_lech.dropna().empty:
                ax.text(
                    0.5,
                    0.5,
                    "No valid data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=self.FONT_MAC_DINH,
                )
            ax.set_title(tieu_de, fontsize=self.FONT_TIEU_DE_PHU)
            ax.set_ylabel(nhan_y, fontsize=self.FONT_NHAN_TRUC)
            ax.grid(axis="y", alpha=0.25)

        axes[0].legend(loc="upper right", fontsize=self.FONT_MAC_DINH)
        axes[-1].set_xticks(vi_tri)
        axes[-1].set_xticklabels(cac_thang, rotation=45, ha="right", fontsize=self.FONT_MAC_DINH)
        axes[-1].set_xlabel("Selected months", fontsize=self.FONT_NHAN_TRUC)

        fig.suptitle(
            "Meteorological Differences in Selected Months",
            fontsize=self.FONT_TIEU_DE,
        )

        return self._luu_hinh(fig, thu_muc_ra, "05_khi_tuong_thang_lon.png")

    def ve_do_nhay(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """Ve ket qua phan tich do nhay cua bon kich ban.

        Tham so:
            thu_muc_ra: thu muc chua bieu do dau ra.

        Tra ve:
            Duong dan den tep bieu do phan tich do nhay.

        Ngoai le:
            LoiCauHinhError: khi cau hinh do nhay khong hop le.
            OSError: khi khong the ghi tep bieu do.
        """
        bang = self.pt.do_nhay()
        fig = Figure(figsize=self.kich_thuoc, layout="constrained")
        fig.get_layout_engine().set(
            h_pad=0.08,
            w_pad=0.08,
            hspace=0.12,
        )
        ax1, ax2, ax3 = fig.subplots(3, 1, sharex=True)
        for ax in (ax1, ax2, ax3):
            ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)

        ten_kich_ban = {
            "goc": "Baseline",
            "doi_gio": "Modified\nhours",
            "doi_phan_vi": "Modified\nquantiles",
            "doi_ca_hai": "Combined",
        }
        nhan = bang["kich_ban"].map(ten_kich_ban)
        vi_tri = list(range(len(bang)))
        mau = [
            "darkorange" if ten == "goc"
            else "steelblue"
            for ten in bang["kich_ban"]
        ]

        do_rong = 0.36
        vi_tri_trai = [
            i - do_rong / 2
            for i in vi_tri
        ]
        vi_tri_phai = [
            i + do_rong / 2
            for i in vi_tri
        ]

        self._ve_delta_kich_ban(ax1, bang, vi_tri, mau)
        self._ve_do_phu_kich_ban(ax2, bang, vi_tri_trai, vi_tri_phai, do_rong)
        self._ve_thay_doi_kich_ban(ax3, bang, vi_tri_trai, vi_tri_phai, do_rong)
        for ax in (ax2, ax3):
            ax.set_xticks(vi_tri)
            ax.set_xticklabels(nhan, fontsize=self.FONT_MAC_DINH)

        fig.suptitle(
            "Sensitivity Analysis of PM2.5 Differences",
            fontsize=self.FONT_TIEU_DE,
        )

        return self._luu_hinh(fig, thu_muc_ra, "06_do_nhay.png")

    def _ve_delta_kich_ban(
        self, ax: Axes, bang: pd.DataFrame, vi_tri: list[int], mau: list[str]
    ) -> None:
        """Ve trung vi delta cua tung kich ban.

        Tham so:
            ax: truc cua bieu do delta.
            bang: bang ket qua do nhay.
            vi_tri: toa do tam cot cua cac kich ban.
            mau: mau cot cua cac kich ban.

        Tra ve:
            None. Cap nhat truc duoc truyen vao.

        Ngoai le:
            KeyError: khi thieu cot trung vi delta.
        """
        cot = ax.bar(
            vi_tri,
            bang["trung_vi_delta"],
            color=mau,
            edgecolor="black",
            label="Median PM2.5 differences",
        )
        self._gan_nhan_delta(ax, cot, bang["trung_vi_delta"], vi_tri)
        ax.axhline(
            y=0,
            color="black",
            linestyle="--",
            linewidth=1,
        )
        ax.set_title(
            "Median PM2.5 Difference by Scenario", fontsize=self.FONT_TIEU_DE_PHU
        )
        ax.set_ylabel("PM2.5 difference (µg/m³)", fontsize=self.FONT_NHAN_TRUC)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(y=0.25)

    def _ve_do_phu_kich_ban(
        self,
        ax: Axes,
        bang: pd.DataFrame,
        vi_tri_trai: list[float],
        vi_tri_phai: list[float],
        do_rong: float,
    ) -> None:
        """Ve so thang hop le va so thang chung.

        Tham so:
            ax: truc cua bieu do.
            bang: bang ket qua do nhay.
            vi_tri_trai: toa do tam cac cot ben trai.
            vi_tri_phai: toa do tam cac cot ben phai.
            do_rong: do rong moi cot.

        Tra ve:
            None. Cap nhat truc duoc truyen vao.

        Ngoai le:
            KeyError: khi thieu cot ket qua can ve.
        """
        cot_hop_le = ax.bar(
            vi_tri_trai,
            bang["so_thang_hop_le"],
            width=do_rong,
            color="steelblue",
            label="Valid months",
        )

        cot_chung = ax.bar(
            vi_tri_phai,
            bang["so_thang_chung"],
            width=do_rong,
            color="lightsteelblue",
            label="Common months with baseline",
        )

        for cot in (cot_hop_le, cot_chung):
            ax.bar_label(cot, fmt="%d", padding=3, fontsize=self.FONT_MAC_DINH)

        ax.set_title(
            "Data Coverage by Scenario", fontsize=self.FONT_TIEU_DE_PHU
        )
        ax.set_ylabel("Number of months", fontsize=self.FONT_NHAN_TRUC)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(y=0.25)
        ax.legend(fontsize=self.FONT_MAC_DINH)

    def _ve_thay_doi_kich_ban(
        self,
        ax: Axes,
        bang: pd.DataFrame,
        vi_tri_trai: list[float],
        vi_tri_phai: list[float],
        do_rong: float,
    ) -> None:
        """Ve hai dai luong thay doi so voi kich ban goc.

        Tham so:
            ax: truc cua bieu do.
            bang: bang ket qua do nhay.
            vi_tri_trai: toa do tam cac cot ben trai.
            vi_tri_phai: toa do tam cac cot ben phai.
            do_rong: do rong moi cot.

        Tra ve:
            None. Cap nhat truc duoc truyen vao.

        Ngoai le:
            KeyError: khi thieu cot ket qua can ve.
        """
        thay_doi_toan_ky = bang["thay_doi_trung_vi_so_voi_goc"]
        thay_doi_cung_thang = bang["trung_vi_chenh_delta_cung_thang"]

        cot_toan_ky = ax.bar(
            vi_tri_trai,
            thay_doi_toan_ky,
            width=do_rong,
            color="steelblue",
            label="Change in overall median",
        )
        cot_cung_thang = ax.bar(
            vi_tri_phai,
            thay_doi_cung_thang,
            width=do_rong,
            color="darkorange",
            label="Median change on common months",
        )
        for cot, gia_tri, toa_do in (
            (cot_toan_ky, thay_doi_toan_ky, vi_tri_trai),
            (cot_cung_thang, thay_doi_cung_thang, vi_tri_phai),
        ):
            self._gan_nhan_delta(ax, cot, gia_tri, toa_do)
        ax.axhline(
            y=0,
            color="black",
            linestyle="--",
            linewidth=1,
        )
        ax.set_title(
            "Changes Relative to Baseline", fontsize=self.FONT_TIEU_DE_PHU
        )
        ax.set_ylabel("Change (µg/m³)", fontsize=self.FONT_NHAN_TRUC)
        ax.set_xlabel("Sensitivity scenarios", fontsize=self.FONT_NHAN_TRUC)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(y=0.25)
        ax.legend(fontsize=self.FONT_MAC_DINH)

    def _gan_nhan_delta(
        self,
        ax: Axes,
        cot: BarContainer,
        gia_tri: pd.Series,
        vi_tri: list[int] | list[float],
    ) -> None:
        """Gan nhan gia tri delta va danh dau cac gia tri thieu.

        Tham so:
            ax: truc chua cac cot can gan nhan.
            cot: nhom cot do Matplotlib tra ve.
            gia_tri: gia tri delta theo thu tu cot.
            vi_tri: toa do tam cot de dat nhan N/A.

        Tra ve:
            None. Them nhan vao truc.

        Ngoai le:
            ValueError: khi Matplotlib khong the gan nhan cho nhom cot.
        """
        nhan = [f"{x:.2f}" if pd.notna(x) else "" for x in gia_tri]
        ax.bar_label(cot, labels=nhan, padding=3, fontsize=self.FONT_MAC_DINH)
        for x, y in zip(vi_tri, gia_tri):
            if pd.isna(y):
                ax.annotate(
                    "N/A",
                    xy=(x, 0),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=self.FONT_MAC_DINH,
                )

    def ve_tuong_quan_gio_pm25(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """Ve moi lien he giua toc do gio va nong do PM2.5.

        Tham so:
            thu_muc_ra: thu muc chua bieu do dau ra.

        Tra ve:
            Duong dan den tep bieu do tuong quan.

        Ngoai le:
            OSError: khi khong the ghi tep bieu do.
        """
        df = self.pt.ngay_hop_le()
        df = df[["wind_speed", "pm25_trung_binh"]].dropna()

        fig = Figure(figsize=self.kich_thuoc, layout="constrained")
        ax = fig.subplots()
        ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)
        gio = df["wind_speed"]
        pm25 = df["pm25_trung_binh"]

        ax.scatter(
            gio,
            pm25,
            color="steelblue",
            alpha=0.45,
            s=18,
            edgecolor="none",
            label="Valid days",
        )

        # Tinh he so tuong quan Spearman.
        rho = float("nan")
        if (len(df) >= 2 and gio.nunique() > 1 and pm25.nunique() > 1):
            rho = gio.rank(method="average").corr(pm25.rank(method="average"))
        if pd.notna(rho):
                nhan_rho = f"Spearman ρ = {rho:.3f}"
        else:
            nhan_rho = "Spearman ρ = N/A"

        ax.text(
            0.98,
            0.98,
            f"{nhan_rho}\nn = {len(df)} days",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=self.FONT_MAC_DINH,
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "edgecolor": "gray",
                "alpha": 0.9,
            },
        )
        if df.empty:
            ax.text(
                0.5,
                0.5,
                "No valid data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=self.FONT_MAC_DINH,
            )
        ax.set_title("Relationship Between Wind Speed and PM2.5", fontsize=self.FONT_TIEU_DE)
        ax.set_xlabel("Wind speed (m/s)", fontsize=self.FONT_NHAN_TRUC)
        ax.set_ylabel("Daily mean PM2.5 (µg/m³)", fontsize=self.FONT_NHAN_TRUC)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=self.FONT_MAC_DINH)

        return self._luu_hinh(fig, thu_muc_ra, "07_tuong_quan_gio_pm25.png")

    def ve_delta_theo_thang_trong_nam(
        self,
        thu_muc_ra: str | Path,
    ) -> Path:
        """Ve phan bo delta theo thang trong nam qua cac nam.

        Tham so:
            thu_muc_ra: thu muc chua bieu do dau ra.

        Tra ve:
            Duong dan den tep bieu do delta theo thang trong nam.

        Ngoai le:
            OSError: khi khong the ghi tep bieu do.
        """
        fig = Figure(figsize=self.kich_thuoc, layout="constrained")
        ax = fig.subplots()
        ax.tick_params(axis="both", labelsize=self.FONT_MAC_DINH)

        hop_le = (self.bang["ly_do"].eq("") & self.bang["delta"].notna())
        bang = self.bang.loc[hop_le, ["thang", "delta"]].copy()
        bang["thang_trong_nam"] = pd.to_datetime(bang["thang"], format="%Y-%m").dt.month
        ten_thang = [
            "Jan", "Feb", "Mar", "Apr",
            "May", "Jun", "Jul", "Aug",
            "Sep", "Oct", "Nov", "Dec",
        ]
        du_lieu = []
        vi_tri = []
        so_quan_sat = []

        diem_x = []
        diem_y = []
        for thang in range(1, 13):
            delta = bang.loc[bang["thang_trong_nam"].eq(thang), "delta"]
            n = len(delta)
            so_quan_sat.append(n)

            if delta.empty:
                continue
            du_lieu.append(delta.tolist())
            vi_tri.append(thang)

            # Dich chuyen nhe cac diem de tranh chong len nhau.
            for i, gia_tri in enumerate(delta):
                if n == 1:
                    do_lech = 0.0
                else:
                    do_lech = -0.16 + 0.32 * i / (n - 1)

                diem_x.append(thang + do_lech)
                diem_y.append(gia_tri)
        if du_lieu:
            ax.boxplot(
                du_lieu,
                positions=vi_tri,
                widths=0.5,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={
                    "facecolor": "lightsteelblue",
                    "edgecolor": "steelblue",
                },
                medianprops={
                    "color": "darkorange",
                    "linewidth": 2,
                },
                whiskerprops={
                    "color": "steelblue",
                },
                capprops={
                    "color": "steelblue",
                },
            )
            ax.scatter(
                diem_x,
                diem_y,
                color="steelblue",
                alpha=0.8,
                s=22,
                zorder=3,
                label="Individual observations",
            )
            ax.plot(
                [],
                [],
                color="darkorange",
                linewidth=2,
                label="Median",
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No valid months",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=self.FONT_MAC_DINH,
            )
        ax.axhline(
            y=0,
            color="black",
            linestyle="--",
            linewidth=1,
            label="Zero difference",
        )
        nhan = [
            f"{ten}\n(n={n})"
            for ten, n in zip(ten_thang, so_quan_sat)
        ]
        ax.set_xticks(list(range(1, 13)))
        ax.set_xticklabels(nhan, fontsize=self.FONT_MAC_DINH)
        ax.set_xlim(0.5, 12.5)
        ax.set_title("Monthly Patterns of PM2.5 Differences Across Years", fontsize=self.FONT_TIEU_DE)
        ax.set_xlabel("Calendar month", fontsize=self.FONT_NHAN_TRUC)
        ax.set_ylabel("PM2.5 difference (µg/m³)", fontsize=self.FONT_NHAN_TRUC)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=self.FONT_MAC_DINH)

        return self._luu_hinh(fig, thu_muc_ra, "08_delta_theo_thang_trong_nam.png")

    def ve_tat_ca(
        self,
        thu_muc_ra: str | Path,
    ) -> list[Path]:
        """Tom tat ca cac bieu do phan tich.

        Tham so:
            thu_muc_ra: thu muc chua cac bieu do dau ra.

        Tra ve:
            Danh sach duong dan den cac tep bieu do.

        Ngoai le:
            OSError: khi khong the ghi tep bieu do.
        """
        return [
            self.ve_do_phu_du_lieu(thu_muc_ra),
            self.ve_pm_hai_nhom_gio(thu_muc_ra),
            self.ve_delta_theo_thang(thu_muc_ra),
            self.ve_phan_bo_delta(thu_muc_ra),
            self.ve_khi_tuong_thang_lon(thu_muc_ra),
            self.ve_do_nhay(thu_muc_ra),
            self.ve_tuong_quan_gio_pm25(thu_muc_ra),
            self.ve_delta_theo_thang_trong_nam(thu_muc_ra),
        ]


def ve_bieu_do(
    df: pd.DataFrame,
    thu_muc_ra: str | Path,
) -> list[Path]:
    """Tao cac bieu do truc quan hoa ket qua phan tich.

    Tham so:
        df: bng du lieu theongay da duoc lam sach.
        thu_muc_ra: thu muc chua bieu do dau ra.

    Tra ve:
        Danh sach duong dan den cac tep PNG.

    Ngoai le:
        LoiCauHinhError: khi cau hinh khong hop le.
        ThieuCotError: khi du lieu thieu cot bat buoc.
        DuLieuRongError: khi du lieu dau vao rong.
        LoiPM25Error: khi du lieu dau vao khong hop le.
        OSError: khi khong the ghi tep bieu do.
    """
    return BieuDo(df).ve_tat_ca(thu_muc_ra)
