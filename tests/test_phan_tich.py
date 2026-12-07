"""Kiem thu ngoai tuyen cho phan_tich.py; khong can data/raw hoac processed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

THU_MUC_SRC = Path(__file__).resolve().parents[1] / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from pm25.cau_hinh import CauHinh  
from pm25.lop_co_so import (  
    DuLieuRongError,
    LoiCauHinhError,
    LoiPM25Error,
    ThieuCotError,
)
from pm25.phan_tich import (  
    PhanTich,
    ly_do_loai_thang,
    tong_hop,
    tra_loi_cau_hoi,
)


@pytest.fixture
def cau_hinh_mau() -> CauHinh:
    """Cau hinh gia lap day du cac muc cap cao do SV1 quy dinh."""
    return CauHinh(
        {
            "du_an": {"seed": 20262},
            "duong_dan": {},
            "openaq": {},
            "waqi": {},
            "lam_sach": {
                "ngay_bat_dau": "2021-01-01",
                "ngay_ket_thuc": "2021-03-31",
            },
            "phan_tich": {
                "so_gio_hop_le_toi_thieu": 18,
                "so_ngay_moi_thang_toi_thieu": 15,
                "phan_vi_gio_yeu": 0.25,
                "phan_vi_gio_manh": 0.75,
                "so_ngay_moi_nhom_toi_thieu": 4,
            },
            "bieu_do": {},
        }
    )


@pytest.fixture
def du_lieu_mau() -> pd.DataFrame:
    """Thang 01/2021: 16 ngay, trung vi yeu=11, manh=3, delta=8."""
    return pd.DataFrame(
        {
            "ngay": pd.date_range("2021-01-01", periods=16, freq="D"),
            "so_gio_hop_le": [24] * 16,
            "pm25_trung_binh": [10, 10, 12, 12] + [7] * 8 + [2, 2, 4, 4],
            "wind_speed": list(range(16)),
            "temperature": [20.0] * 16,
        }
    )


def test_ngay_hop_le_dung_nguong_18_va_loai_thieu(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = du_lieu_mau.copy()
    df.loc[0, "so_gio_hop_le"] = 18  # duoc giu
    df.loc[1, "so_gio_hop_le"] = 17  # bi loai
    df.loc[2, "wind_speed"] = np.nan  # bi loai
    df.loc[3, "pm25_trung_binh"] = np.nan  # bi loai
    ngay = PhanTich(df, cau_hinh_mau).ngay_hop_le()
    assert len(ngay) == 13
    assert pd.Timestamp("2021-01-01") in set(ngay["ngay"])


def test_mot_thang_tinh_tay(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    kq = PhanTich(du_lieu_mau, cau_hinh_mau).mot_thang(2021, 1)
    assert kq["n_ngay"] == 16
    assert kq["n_yeu"] == 4
    assert kq["n_manh"] == 4
    assert kq["q_thap"] == pytest.approx(3.75)
    assert kq["q_cao"] == pytest.approx(11.25)
    assert kq["pm_yeu"] == pytest.approx(11)
    assert kq["pm_manh"] == pytest.approx(3)
    assert kq["delta"] == pytest.approx(8)
    assert kq["ly_do"] == ""


def test_dung_15_ngay_van_hop_le(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    kq = PhanTich(du_lieu_mau.iloc[:15], cau_hinh_mau).mot_thang(2021, 1)
    assert kq["n_ngay"] == 15
    assert kq["ly_do"] == ""


def test_thieu_14_ngay(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    kq = PhanTich(du_lieu_mau.iloc[:14], cau_hinh_mau).mot_thang(2021, 1)
    assert kq["ly_do"] == "thieu_ngay"
    assert np.isnan(kq["delta"])


def test_hai_nguong_trung(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = du_lieu_mau.assign(wind_speed=2.0)
    kq = PhanTich(df, cau_hinh_mau).mot_thang(2021, 1)
    assert kq["ly_do"] == "hai_nguong_trung"
    assert pd.isna(kq["delta"])


def test_dong_hang_tai_nguong_duoc_giu(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = du_lieu_mau.copy()
    df["wind_speed"] = [0] * 5 + list(range(1, 12))
    kq = PhanTich(df, cau_hinh_mau).mot_thang(2021, 1)
    assert kq["n_yeu"] == 5
    assert kq["n_manh"] == 4
    assert kq["ly_do"] == ""


def test_nhom_qua_nho(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    cau_hinh_mau["phan_tich"]["so_ngay_moi_nhom_toi_thieu"] = 5
    kq = PhanTich(du_lieu_mau, cau_hinh_mau).mot_thang(2021, 1)
    assert kq["ly_do"] == "nhom_qua_nho"
    assert pd.isna(kq["delta"])


@pytest.mark.parametrize(
    ("q_thap", "q_cao", "ket_qua"),
    [
        (float("nan"), 4.0, "nguong_khong_hop_le"),
        (2.0, float("nan"), "nguong_khong_hop_le"),
        (3.0, 3.0, "hai_nguong_trung"),
        (4.0, 3.0, "nguong_khong_hop_le"),
    ],
)
def test_ly_do_nguong_bat_thuong(
    q_thap: float, q_cao: float, ket_qua: str, cau_hinh_mau: CauHinh
) -> None:
    assert (
        ly_do_loai_thang(16, q_thap, q_cao, 4, 4, cau_hinh_mau["phan_tich"])
        == ket_qua
    )


def test_bang_thang_giu_thang_khong_co_ngay(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    bang = PhanTich(du_lieu_mau, cau_hinh_mau).bang_thang()
    assert bang["thang"].tolist() == ["2021-01", "2021-02", "2021-03"]
    feb = bang.loc[bang["thang"].eq("2021-02")].iloc[0]
    assert feb["n_ngay"] == 0
    assert feb["ly_do"] == "thieu_ngay"
    assert pd.isna(feb["delta"])


def test_tra_loi_chi_dung_thang_hop_le(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    kq = PhanTich(du_lieu_mau, cau_hinh_mau).tra_loi()
    assert kq["so_thang"] == 3
    assert kq["so_thang_hop_le"] == 1
    assert kq["so_thang_bi_loai"] == 2
    assert kq["trung_vi_delta"] == pytest.approx(8)


def test_khong_co_thang_hop_le_bao_loi(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = du_lieu_mau.assign(wind_speed=np.nan)
    with pytest.raises(DuLieuRongError, match="Khong co thang"):
        PhanTich(df, cau_hinh_mau).tra_loi()


def test_thieu_cot(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    with pytest.raises(ThieuCotError, match="wind_speed"):
        PhanTich(du_lieu_mau.drop(columns=["wind_speed"]), cau_hinh_mau)


def test_ngay_trung(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = pd.concat([du_lieu_mau, du_lieu_mau.iloc[[0]]], ignore_index=True)
    with pytest.raises(LoiPM25Error, match="trung"):
        PhanTich(df, cau_hinh_mau)


def test_ngay_sai_dinh_dang(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = du_lieu_mau.copy()
    df["ngay"] = df["ngay"].astype(object)
    df.loc[0, "ngay"] = "khong_phai_ngay"
    with pytest.raises(LoiPM25Error, match="ngay khong hop le"):
        PhanTich(df, cau_hinh_mau)


def test_so_gio_vuot_24(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = du_lieu_mau.copy()
    df.loc[0, "so_gio_hop_le"] = 25
    with pytest.raises(LoiPM25Error, match="so_gio_hop_le"):
        PhanTich(df, cau_hinh_mau)


def test_kieu_so_chua_duoc_lam_sach(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    df = du_lieu_mau.copy()
    df["wind_speed"] = df["wind_speed"].astype(str)
    with pytest.raises(LoiPM25Error, match="wind_speed"):
        PhanTich(df, cau_hinh_mau)


def test_bang_goc_khong_bi_thay_doi(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    ban_sao = du_lieu_mau.copy(deep=True)
    PhanTich(du_lieu_mau, cau_hinh_mau).mot_thang(2021, 1)
    pd.testing.assert_frame_equal(du_lieu_mau, ban_sao)


def test_tham_so_sai_bao_loi_cau_hinh(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    cau_hinh_mau["phan_tich"]["phan_vi_gio_manh"] = 0.1
    with pytest.raises(LoiCauHinhError, match="phan_vi_gio_yeu"):
        PhanTich(du_lieu_mau, cau_hinh_mau)


def test_theo_nhom_theo_nam_thang(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    bang = PhanTich(du_lieu_mau, cau_hinh_mau).theo_nhom(["nam", "thang"])
    assert len(bang) == 1
    assert bang.iloc[0]["n_ngay"] == 16
    assert bang.iloc[0]["pm25_trung_vi"] == pytest.approx(7)


def test_theo_nhom_cot_khong_ton_tai(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    with pytest.raises(ThieuCotError, match="Khong co cot nhom"):
        PhanTich(du_lieu_mau, cau_hinh_mau).theo_nhom(["cot_la"])


def test_hai_ham_cong_khai_khong_can_data(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ham cong khai chi co tham so theo rubric nen monkeypatch bo doc YAML o test.
    monkeypatch.setattr(
        CauHinh,
        "tu_tep",
        classmethod(lambda cls, duong_dan="cau_hinh.yaml": cau_hinh_mau),
    )
    bang = tong_hop(du_lieu_mau, ["nam"])
    dap_an = tra_loi_cau_hoi(du_lieu_mau)
    assert bang.iloc[0]["n_ngay"] == 16
    assert dap_an["trung_vi_delta"] == pytest.approx(8)


def test_phan_nhom_ngay_co_du_ba_nhom(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    pt = PhanTich(du_lieu_mau, cau_hinh_mau)
    kq = pt.phan_nhom_ngay()
    dem = kq["nhom_gio"].value_counts()
    assert len(kq) == 16
    assert dem["gio_yeu"] == 4
    assert dem["trung_gian"] == 8
    assert dem["gio_manh"] == 4
    assert set(kq["ly_do_thang"]) == {""}
    

def test_phan_nhom_ngay_thang_thieu_ngay(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    # Chi su dung 14 ngay, nho hon nguong 15
    df = du_lieu_mau.iloc[:14].copy()
    pt = PhanTich(df, cau_hinh_mau)
    kq = pt.phan_nhom_ngay()
    assert len(kq) == 14
    assert kq["nhom_gio"].eq("khong_du_mau").all()
    assert kq["ly_do_thang"].eq("thieu_ngay").all()
    
    
def test_phan_nhom_ngay_giu_dong_hang_ngoai_nguong(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    df = du_lieu_mau.copy()
    df["wind_speed"] = [0] * 5 + list(range(1, 12))
    kq = PhanTich(df, cau_hinh_mau).phan_nhom_ngay()
    assert kq["nhom_gio"].eq("gio_yeu").sum() == 5
    assert kq["nhom_gio"].eq("gio_manh").sum() == 4
    assert kq["nhom_gio"].eq("trung_gian").sum() == 7
    
    
def test_phan_nhom_ngay_khong_sua_dataframe_goc(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    ban_sao = du_lieu_mau.copy(deep=True)
    pt = PhanTich(du_lieu_mau, cau_hinh_mau)
    pt.phan_nhom_ngay()
    pd.testing.assert_frame_equal(du_lieu_mau, ban_sao)


@pytest.fixture
def du_lieu_khi_tuong(
    du_lieu_mau: pd.DataFrame,
) -> pd.DataFrame:
    """Tao du lieu de kiem tra bang tay."""
    df = du_lieu_mau.copy(deep=True)
    df["temperature"] = ([10.0] * 4 + [15.0] * 8 + [20.0] * 4)
    df["humidity"] = ([80.0] * 4 + [70.0] * 8 + [60.0] * 4)
    df["pressure"] = ([1010.0] * 4 + [1012.0] * 8 + [1014.0] * 4)
    return df


def test_khi_tuong_nhom_tinh_trung_vi(
    du_lieu_khi_tuong,
    cau_hinh_mau,
):
    pt = PhanTich(du_lieu_khi_tuong, cau_hinh_mau,)
    bang = pt.khi_tuong_nhom()
    assert len(bang) == 3
    
    nhiet = bang.loc[bang["bien"].eq("temperature")].iloc[0]
    assert nhiet["n_yeu_co_du_lieu"] == 4
    assert nhiet["n_manh_co_du_lieu"] == 4
    assert nhiet["trung_vi_yeu"] == pytest.approx(10)
    assert nhiet["trung_vi_manh"] == pytest.approx(20)
    assert nhiet["chenh_lech_yeu_tru_manh"] == pytest.approx(-10)
    
    am = bang.loc[bang["bien"].eq("humidity")].iloc[0]
    assert am["chenh_lech_yeu_tru_manh"] == pytest.approx(20)
    
    ap_suat = bang.loc[bang["bien"].eq("pressure")].iloc[0]
    assert ap_suat["chenh_lech_yeu_tru_manh"] == pytest.approx(-4)
    

def test_khi_tuong_nhom_toan_nan(
    du_lieu_khi_tuong,
    cau_hinh_mau,
):    
    df = du_lieu_khi_tuong.copy()
    df["pressure"] = np.nan
    bang = PhanTich(df, cau_hinh_mau).khi_tuong_nhom()
    ap_suat = bang.loc[bang["bien"].eq("pressure")].iloc[0]
    assert ap_suat["n_yeu_co_du_lieu"] == 0
    assert ap_suat["n_manh_co_du_lieu"] == 0
    assert pd.isna(ap_suat["chenh_lech_yeu_tru_manh"])
    

def test_khi_tuong_nhom_thieu_mot_phan(
    du_lieu_khi_tuong,
    cau_hinh_mau,
):
    df = du_lieu_khi_tuong.copy()
    
    # Mot ngay gio yeu thieu nhiet do
    df.loc[0, "temperature"] = np.nan
    bang = PhanTich(df, cau_hinh_mau).khi_tuong_nhom()
    nhiet = bang.loc[bang["bien"].eq("temperature")].iloc[0]
    assert nhiet["n_yeu_co_du_lieu"] == 3
    assert nhiet["n_manh_co_du_lieu"] == 4
    assert nhiet["trung_vi_yeu"] == pytest.approx(10)
    assert nhiet["chenh_lech_yeu_tru_manh"] == pytest.approx(-10)
    
    
def test_khi_tuong_nhom_thieu_cot(
    du_lieu_khi_tuong,
    cau_hinh_mau,
):
    df = du_lieu_khi_tuong.drop(columns="humidity")
    with pytest.raises(ThieuCotError, match="humidity"):
        PhanTich(df, cau_hinh_mau).khi_tuong_nhom()



def test_khi_nhom_sai_kieu(
    du_lieu_khi_tuong,
    cau_hinh_mau,
):
    df = du_lieu_khi_tuong.copy()
    df["temperature"] = df["temperature"].astype(str)
    with pytest.raises(LoiPM25Error, match="temperature"):
        PhanTich(df, cau_hinh_mau).khi_tuong_nhom()
        
        

def test_khi_tuong_nhom_thang_bi_loai(
    du_lieu_khi_tuong,
    cau_hinh_mau,
):
    # Chi con 14 ngay, khong du 15 ngay
    df = du_lieu_khi_tuong.iloc[:14].copy()
    bang = PhanTich(df, cau_hinh_mau).khi_tuong_nhom()
    assert bang.empty
    assert "chenh_lech_yeu_tru_manh" in bang.columns


def test_khi_tuong_nhom_khong_sua_df(
    du_lieu_khi_tuong,
    cau_hinh_mau,
):
    ban_goc = du_lieu_khi_tuong.copy(deep=True)

    PhanTich(du_lieu_khi_tuong, cau_hinh_mau,).khi_tuong_nhom()

    pd.testing.assert_frame_equal(du_lieu_khi_tuong, ban_goc,)
