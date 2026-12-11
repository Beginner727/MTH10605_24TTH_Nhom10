import pandas as pd
import numpy as np
from .lop_co_so import DuLieuRongError, LoiCauHinhError
from .cau_hinh import CauHinh
from .phan_tich import NGAY, PM25, SO_GIO, PhanTich

class PhanTichSucKhoe:
    """Tong hop cac ngay vuot nguong tham chieu cua WHO va so sanh nhom gio
    
    Tham so:
        phan_tich: doi tuong da kiem tra bang ngay va cau hinh
    Tra ve:
        Doi tuong giu lich PM2.5 hop le va cac quy tac thong ke
    Ngoai le:
        LoiCauHinhError neu nguong sai, DuLieuRongError neu thieu toan bo pm2.5"""

    def __init__(self, phan_tich: PhanTich)->None:
        self.phan_tich = phan_tich
        cfg = phan_tich.cau_hinh["suc_khoe"]

        self.moc = cfg["nguong_chinh"] 
        self.cac_moc = [self.moc, *cfg["nguong_bo_sung"]]
        self.toi_thieu = cfg["so_ngay_lien_tiep"]

        for moc in self.cac_moc:
            if type(moc) not in(int, float) or moc <= 0:
                raise LoiCauHinhError("Cac nguong pm2.5 phai la so duong")
        if len(set(self.cac_moc)) != len(self.cac_moc):
            raise LoiCauHinhError("Cac nguong pm2.5 phai khac nhau")
        if type(self.toi_thieu) is not int or self.toi_thieu < 1:
            raise LoiCauHinhError("So_ngay_lien_tiep phai la so nguyen duong")

        # Ngay thieu du lieu hoac < 18 gio do van duoc giu trong lich, nhung gia tri pm2.5 cua ngay do la NaN
        lich = pd.date_range(phan_tich.ngay_bat_dau, phan_tich.ngay_ket_thuc)
        b = phan_tich.b.set_index(NGAY).reindex(lich)
        du_gio = b[SO_GIO] >= phan_tich.c["so_gio_hop_le_toi_thieu"]
        self.pm = b[PM25].where(du_gio)
        if self.pm.count() == 0:
            raise DuLieuRongError("Khong co ngay du so gio do pm2.5")

    def _ty_le(self) -> pd.DataFrame:
        """Tinh ty le ngay co pm2.5 vuot tung nguong theo nam va toan ky"""

        dong = []
        cac_ky = list(self.pm.groupby(self.pm.index.year))
        cac_ky.append(("toan_ky", self.pm))
        for ky, chuoi in cac_ky:
            n = chuoi.count()
            for moc in self.cac_moc:
                vuot = int((chuoi>moc).sum())
                dong.append({
                "ky": str(ky), "nguong": moc,
                "so_ngay_lich": len(chuoi),
                "hop_le": n,
                "so_ngay_vuot": vuot,
                "ty_le_pct": 100 * vuot / n if n > 0 else None,
            })
                
        return pd.DataFrame(dong)

    
    def _theo_gio(self, nhom: pd.DataFrame)->pd.DataFrame:
        """So sanh ty le ngay co pm2.5 vuot nguong giua nhom gio yeu va nhom gio manh trong cung thang-nam"""
        
        chon = nhom[nhom["nhom_gio"].isin(["gio_yeu", "gio_manh"])]
        dong = []
        for thang, bang in chon.groupby("thang"):
            yeu = bang.loc[bang["nhom_gio"] == "gio_yeu", PM25]
            manh = bang.loc[bang["nhom_gio"] == "gio_manh", PM25]
            if yeu.empty or manh.empty:
                continue
            for moc in self.cac_moc:
                a = int((yeu > moc).sum())
                b = int((manh > moc).sum())
                p = 100 * a / len(yeu)
                q = 100 * b / len(manh)
                dong.append({
                    "thang": thang, "nguong": moc,
                    "n_yeu": len(yeu),
                    "vuot_yeu": a,
                    "ty_le_yeu_pct": p,
                    "n_manh" : len(manh),
                    "vuot_manh": b,
                    "ty_le_manh_pct": q,
                    "chenh_lech_pct": p - q,
                })
        if not dong:
            raise DuLieuRongError("Thang khong co du du lieu o ca hai nhom gio")
        
        return pd.DataFrame(dong)
    
    def _cac_dot(self) -> pd.DataFrame:
        """Tim cac dot pm2.5 vuot nguong va luu vao bang"""
        
        co_du_lieu = self.pm.notna()
        vuot = co_du_lieu & (self.pm > self.moc)
        ma_dot = (~vuot).cumsum()
        dong = []
        for _, dot in self.pm[vuot].groupby(ma_dot[vuot]):
            if len(dot) >= self.toi_thieu:
                dong.append([
                    dot.index.min(), dot.index.max(),
                    len(dot),
                    dot.mean(),
                    dot.max(), dot.idxmax(),
                ])

        return pd.DataFrame(dong, columns = [
            "bat_dau", "ket_thuc", "so_ngay", 
            "pm_tb", "pm_max", "ngay_dinh",
        ])

    def _theo_thang(self)->pd.DataFrame:
        """Gop du lieu theo 12 thang trong nam va xep hang ty le ngay vuot nguong pm2.5"""
        
        bang = self.pm.groupby(self.pm.index.month).agg(["size", "count", "median"])
        bang.columns = ["so_ngay_lich", "hop_le", "trung_vi_pm"]
        vuot = self.pm > self.moc
        bang["so_ngay_vuot"] = vuot.groupby(vuot.index.month).sum()
        bang["ty_le_pct"] = 100*bang["so_ngay_vuot"] / bang["hop_le"].replace(0, float("nan"))
       
        return bang.rename_axis("thang").reset_index().sort_values([
            "ty_le_pct", "trung_vi_pm", "thang"],
            ascending = [False, False, True] 
        )

    def tong_hop(self, nhom: pd.DataFrame)->dict[str, pd.DataFrame]:
        """Tao cac bang ket qua

        Tham so:
            nhom: bang do PhanTich.phan_nhom_ngay() tra ve
        Tra ve:
            Tu dien ten bang va du lieu de xuat csv, ve bieu do
        Ngoai le:
            DuLieuRongError neu khong con thang ghep cap
            """
        
        gio = self._theo_gio(nhom)
        tom_tat = gio.groupby("nguong", as_index = False).agg(
            so_thang = ("thang", "size"),
            tb_yeu_pct = ("ty_le_yeu_pct", "mean"),
            tb_manh_pct = ("ty_le_manh_pct", "mean"),
            tb_chenh_diem_pct = ("chenh_lech_pct", "mean"),
            trung_vi_chenh_diem_pct = ("chenh_lech_pct", "median"),
        )

        dot = self._cac_dot()
        nam = self.pm.groupby(self.pm.index.year).count().rename("hop_le").to_frame()

        #
        bat_dau = pd.to_datetime(dot["bat_dau"])
        dem = bat_dau.dt.year.value_counts()
        nam["so_dot_bat_dau"] = dem.reindex(nam.index, fill_value = 0)
        so_ngay = dot["so_ngay"].groupby(bat_dau.dt.year)
        nam["trung_vi_do_dai"] = so_ngay.median()
        nam["dai_nhat"] = so_ngay.max()
        return {
            "nguong": self._ty_le(),
            "gio_thang": gio,
            "gio_tong_hop": tom_tat,
            "dot": dot,
            "dot_nam": nam.rename_axis("nam").reset_index(),
            "xep_hang_thang": self._theo_thang(),
        }
