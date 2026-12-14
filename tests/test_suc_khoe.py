"""Chay thu cach tinh ty le ngay vuot nguong pm2.5 va xac dinh cac dot vuot nguong"""


import sys
from pathlib import Path
import pandas as pd
import pytest

THU_MUC_SRC = Path(__file__).resolve().parents[1] / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from pm25.cau_hinh import CauHinh 
from pm25.lop_co_so import DuLieuRongError, LoiCauHinhError  
from pm25.phan_tich import PhanTich  
from pm25.phan_tich_suc_khoe import PhanTichSucKhoe  


def tao(pm, gio=None, so_gio=None):
    """ Tao doi tuong phan tich tu du lieu mau, mac dinh moi ngay co 24h do hop le"""
    cfg = CauHinh.tu_tep()
    cfg["lam_sach"]["ngay_bat_dau"] = "2023-12-30"
    cfg["lam_sach"]["ngay_ket_thuc"] = "2024-01-31"
    bang = pd.DataFrame({
        "ngay": pd.date_range("2023-12-30", periods=len(pm)),
        "pm25_trung_binh": pm,
        "wind_speed": gio if gio is not None else 1.0,
        "so_gio_hop_le": so_gio if so_gio is not None else 24,
    })
    return PhanTichSucKhoe(PhanTich(bang, cfg))


def test_mau_so_va_nguong():
    sv = tao([15, 16, 30, None], [1, None, 3, 2], [18, 24, 17, 24])
    bang = sv._ty_le()
    tong = bang.query("ky == 'toan_ky' and nguong == 15").iloc[0]
    assert tong["hop_le"] == 2
    assert tong["ty_le_pct"] == 50
    assert bang.loc[bang.ky == "2024", "ty_le_pct"].isna().all()


def test_dot_qua_nam_va_gian_doan():
    sv = tao([16, 22, 30, None, 45, 15, 16, 17])
    dot = sv._cac_dot()

    assert dot.so_ngay.tolist() == [3, 2]
    assert dot.ket_thuc.iloc[0] == pd.Timestamp("2024-01-01")


def test_ngay_bi_xoa_ngat_dot():
    sv = tao([17, 17, 17, 17, 17])
    pt = sv.phan_tich
    pt.b = pt.b.drop(index=2)
    assert PhanTichSucKhoe(pt)._cac_dot().so_ngay.tolist() == [2, 2]


def test_khong_co_dot():
    sv = tao([10] * 22, list(range(22)))
    bang = sv.tong_hop(sv.phan_tich.phan_nhom_ngay())

    assert bang["dot"].empty
    assert bang["dot_nam"].so_dot_bat_dau.sum() == 0
    assert bang["xep_hang_thang"].ty_le_pct.eq(0).all()


def test_chia_nhom():
    sv = tao([12, 18] + [35] * 5 + [12] * 15, list(range(22)))
    bang = sv.tong_hop(sv.phan_tich.phan_nhom_ngay())
    dong = bang["gio_thang"].query("thang == '2024-01' and nguong == 15").iloc[0]

    assert dong.thang == "2024-01"
    assert dong.n_yeu == dong.n_manh == 5
    assert dong.chenh_lech_pct == 100
    assert bang["gio_tong_hop"].iloc[0].so_thang == 1


def test_mau_thang_khac_nhau():
    sv = tao([20, 25])
    nhom = pd.DataFrame({
        "thang": ["2023-12"] * 3 + ["2024-01"] * 4,
        "nhom_gio": ["gio_yeu", "gio_manh", "gio_manh"] + ["gio_yeu"] * 3 + ["gio_manh"],
        "pm25_trung_binh": [20, 10, 20, 10, 10, 10, 30],
    })
    bang = sv.tong_hop(nhom)
    
    dong = bang["gio_tong_hop"].query("nguong == 15").iloc[0]
    assert dong.tb_chenh_diem_pct == -25 # Thang 12 chenh 50%, thang 1 chenh -100% nen tb_chenh_diem_pct = -25


def test_nguong_sai_va_thieu_pm():
    with pytest.raises(DuLieuRongError):
        tao([22], so_gio=[2])
    pt = tao([22]).phan_tich
    pt.cau_hinh["suc_khoe"]["so_ngay_lien_tiep"] = 0

    with pytest.raises(LoiCauHinhError):
        PhanTichSucKhoe(pt)
