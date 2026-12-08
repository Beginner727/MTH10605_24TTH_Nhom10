"""Truc quan hoa ket qua phan tich PM2.5 va toc do gio."""
from pathlib import Path
from numbers import Real, Integral

import pandas as pd
import matplotlib.dates as mdates

from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg

from .cau_hinh import CauHinh
from .phan_tich import PhanTich
from .lop_co_so import LoiCauHinhError

class BieuDo:
    """Quan ly va truc quan hoa ket qua phan tich PM2.5."""
    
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
        
        self.kich_thuoc = tuple(self.c["kich_thuoc"])
        if (
            not isinstance(self.kich_thuoc, (list, tuple))
            or len(self.kich_thuoc) != 2
            or not all(
                isinstance(x, Real)
                and not isinstance(x, bool)
                and 0 < x < float("inf")
                for x in self.kich_thuoc
            )
        ):
            raise LoiCauHinhError("bieu_do.kich_thuoc phai gom hai so duong huu han.")
        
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
        ax.set_xlabel("Time (month/year)")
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
        ax.set_title("Monthly Data Coverage")
        ax.set_ylabel("Number of valid days")
        ax.legend()
        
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
        ax.set_title("Monthly Median PM2.5 by Wind Speed Group")
        ax.set_ylabel("Median PM2.5 (µg/m³)")
        ax.legend()
        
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
        
        hop_le = (self.bang["ly_do"].eq("") & self.bang["delta"].notna())
        duong = hop_le & self.bang["delta"].ge(0)
        am = hop_le & self.bang["delta"].lt(0)
        
        ax.bar(
            self.thang[duong],
            self.bang.loc[duong, "delta"],
            width=20,
            color="steelblue",
            label="Delta >= 0",
        )   
        ax.bar(
            self.thang[am],
            self.bang.loc[am, "delta"],
            width=20,
            color="indianred",
            label="Delta < 0",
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
            )
        ax.set_title("Monthly PM2.5 Differences: Low vs. High Wind Speed")
        ax.set_ylabel("Delta PM2.5 (µg/m³)")
        
        # Giu cau truc thoi gian cho ca cac thang bi loai.
        ax.set_xlim(
            self.thang.min() - pd.Timedelta(days=15),
            self.thang.max() + pd.Timedelta(days=15),
        )
        ax.legend()
        
        self._dinh_dang_truc_thang(ax)
        
        return self._luu_hinh(fig, thu_muc_ra, "03_delta_theo_thang.png")
    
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
