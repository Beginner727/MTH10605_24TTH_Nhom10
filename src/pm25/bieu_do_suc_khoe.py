"""Bieu do bieu dien cho phan_tich_suc_khoe"""

from pathlib import Path
import numpy as np 
import pandas as pd
from matplotlib.figure import Figure
from .cau_hinh import CauHinh
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .bieu_do import BieuDo

def ve_bieu_do(bang: dict[str, pd.DataFrame], cfg: CauHinh) -> list[Path]:
    """Ve 4 bieu do tu bang ket qua
    Tham so:
        bang: ket qua cua PhanTichSucKhoe.tong_hop()
        cfg: cau hinh du an
    Tra ve:
        Cac tep PNG
    Ngoai le:
        OSError neu khong ghi duoc hinh
        """
    folder = Path(cfg["duong_dan"]["thu_muc_hinh"])
    folder.mkdir(parents = True, exist_ok = True)
    moc = cfg["suc_khoe"]["nguong_chinh"]
    files = []
    c = cfg["bieu_do"]


    def tao(tieu_de, truc_x, truc_y):
        """Tao bieu do theo kich thuoc trong cau_hinh.yaml"""
        fig = Figure(figsize=tuple(c["kich_thuoc"]))

        ax = fig.subplots()
        ax.set_title(tieu_de, fontsize=BieuDo.FONT_TIEU_DE)
        ax.set_xlabel(truc_x, fontsize=BieuDo.FONT_NHAN_TRUC)
        ax.set_ylabel(truc_y, fontsize=BieuDo.FONT_NHAN_TRUC)
        ax.tick_params(axis="both", labelsize=BieuDo.FONT_MAC_DINH)
        ax.grid(axis="y", alpha=0.25)

        return ax

    def luu(ax, ten):
        """Luu bieu do vao tep PNG"""
        tep = folder / ten


        ax.legend(fontsize=BieuDo.FONT_MAC_DINH)
        FigureCanvasAgg(ax.figure)
        ax.figure.savefig(
            tep,
            dpi=c["dpi"],
            bbox_inches="tight",
            format="png",
        )
        files.append(tep)

    nguong = bang["nguong"]
    tong = nguong.loc[nguong["ky"] == "toan_ky"]
    nhan = [f"{n:g}" for n in tong["nguong"]]
    ax = tao(
        "PM2.5 exceedance by threshold",
        "Daily PM2.5 threshold (µg/m³)",
        "Valid days above threshold (%)"
    )
    cot = ax.bar(nhan, tong["ty_le_pct"], width = 0.58, color = "steelblue", label = "All valid days")
    ax.bar_label(cot, fmt = "%.1f%%", padding = 4)
    ax.set_ylim(0,115)
    luu(ax, "07_ty_le_vuot_nguong_WHO.png")

    gio = bang["gio_tong_hop"]
    x = np.arange(len(gio))
    ax = tao(
        "PM2.5 exceedances by wind group",
        "24-hour reference level (µg/m³)",
        "Mean monthly exceedance rate (%)"
    )
    for cot, dx, mau, ten in [("tb_yeu_pct", -0.19, "darkorange", "Low wind"),
                              ("tb_manh_pct", 0.19, "steelblue", "High wind")
                              ]:
        thanh = ax.bar(x + dx, gio[cot], width = 0.36, color = mau, label = ten)
        ax.bar_label(thanh, fmt = "%.1f", padding = 3)
    ax.set_xticks(x, [f"{n:g}" for n in gio["nguong"]])
    ax.set_ylim(0, 115)
    luu(ax, "08_vuot_nguong_nhom_gio.png")

    dot = bang["dot"]
    ax = tao(f"Consecutive days above {moc:g} µg/m³",
             "Episode start date (UTC)",
             "Observed duration (days)"
             )
    ax.vlines(dot["bat_dau"], 0, dot["so_ngay"], color = "steelblue", alpha = 0.55)
    ax.scatter(dot["bat_dau"], dot["so_ngay"], color = "steelblue", s = 22,
               label = f"Observed episodes n = {len(dot)}")
    ax.set_ylim(bottom = 0)
    if len(dot):
        ax.set_ylim(0, dot["so_ngay"].max() * 1.22)
    luu(ax, "09_do_dai_dot_o_nhiem.png")

    thang = bang["xep_hang_thang"].sort_values("thang")
    ax = tao(
        "Typical daily PM2.5 by calendar month",
        "Calendar month",
        "Median daily PM2.5 (µg/m³)"
    )
    cot = ax.bar(thang["thang"], thang["trung_vi_pm"], color="steelblue", label="Monthly median")
    ax.bar_label(cot, fmt="%.1f", padding=4)
    ax.axhline(moc, ls="--", color="darkorange", label=f"Daily reference ({moc:g} µg/m³)")
    ax.set_xticks(range(1, 13), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    ax.set_ylim(0, max(moc, thang["trung_vi_pm"].max()) * 1.35)
    luu(ax, "10_trung_vi_pm25_theo_thang.png")
    return files
