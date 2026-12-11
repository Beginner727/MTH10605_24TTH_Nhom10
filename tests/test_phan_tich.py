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


# Chuan bi: cau hinh gia lap va du lieu ngay tu tests/du_lieu_mau/.
@pytest.fixture
def cau_hinh_mau() -> CauHinh:
    """Tao cau hinh gia lap day du cac muc cap cao do SV1 quy dinh."""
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
    """Tao du lieu 16 ngay trong thang 01/2021 de kiem thu."""
    duong_dan = (Path(__file__).resolve().parent /  "du_lieu_mau" / "ngay_mau.csv")
    
    return pd.read_csv(duong_dan, parse_dates=["ngay"])


# Giai doan loc du lieu: chon ngay hop le theo so gio va gia tri do.
def test_ngay_hop_le_dung_nguong_18_va_loai_thieu(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra giu ngay du 18 gio va loai ngay thieu gio, PM2.5 hoac toc do gio."""
    df = du_lieu_mau.copy()
    df.loc[0, "so_gio_hop_le"] = 18  # duoc giu
    df.loc[1, "so_gio_hop_le"] = 17  # bi loai
    df.loc[2, "wind_speed"] = np.nan  # bi loai
    df.loc[3, "pm25_trung_binh"] = np.nan  # bi loai
    ngay = PhanTich(df, cau_hinh_mau).ngay_hop_le()
    assert len(ngay) == 13
    assert pd.Timestamp("2021-01-01") in set(ngay["ngay"])


# Giai doan phan tich tung thang: phan vi gio, trung vi PM2.5 va ly do loai thang.
def test_mot_thang_tinh_tay(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra ket qua phan tich mot thang bang cac gia tri tinh tay."""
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


def test_mot_thang_dung_15_ngay_van_hop_le(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra thang co dung 15 ngay van hop le."""
    kq = PhanTich(du_lieu_mau.iloc[:15], cau_hinh_mau).mot_thang(2021, 1)
    assert kq["n_ngay"] == 15
    assert kq["ly_do"] == ""


def test_mot_thang_chi_co_14_ngay(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra thang chi co 14 ngay bi loai va delta la NaN."""
    kq = PhanTich(du_lieu_mau.iloc[:14], cau_hinh_mau).mot_thang(2021, 1)
    assert kq["ly_do"] == "thieu_ngay"
    assert np.isnan(kq["delta"])


def test_mot_thang_hai_nguong_trung(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra thang bi loai khi hai nguong phan vi gio trung nhau."""
    df = du_lieu_mau.assign(wind_speed=2.0)
    kq = PhanTich(df, cau_hinh_mau).mot_thang(2021, 1)
    assert kq["ly_do"] == "hai_nguong_trung"
    assert pd.isna(kq["delta"])


def test_mot_thang_dong_hang_tai_nguong_duoc_giu(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra cac ngay co toc do gio bang nguong van duoc giu."""
    df = du_lieu_mau.copy()
    df["wind_speed"] = [0] * 5 + list(range(1, 12))
    kq = PhanTich(df, cau_hinh_mau).mot_thang(2021, 1)
    assert kq["n_yeu"] == 5
    assert kq["n_manh"] == 4
    assert kq["ly_do"] == ""


def test_mot_thang_nhom_qua_nho(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra thang bi loai khi nhom gio co qua it ngay."""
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
def test_ly_do_loai_thang_nguong_bat_thuong(
    q_thap: float, q_cao: float, ket_qua: str, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra ly do loai thang voi cac cap nguong gio bat thuong."""
    assert (
        ly_do_loai_thang(16, q_thap, q_cao, 4, 4, cau_hinh_mau["phan_tich"])
        == ket_qua
    )


# Giai doan tong hop toan ky: bang thang, cau tra loi va thang khong hop le.
def test_bang_thang_giu_thang_khong_co_ngay(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra bang thang van giu cac thang khong co ngay du lieu."""
    bang = PhanTich(du_lieu_mau, cau_hinh_mau).bang_thang()
    assert bang["thang"].tolist() == ["2021-01", "2021-02", "2021-03"]
    feb = bang.loc[bang["thang"].eq("2021-02")].iloc[0]
    assert feb["n_ngay"] == 0
    assert feb["ly_do"] == "thieu_ngay"
    assert pd.isna(feb["delta"])


def test_tra_loi_chi_dung_thang_hop_le(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra cau tra loi toan ky chi tinh delta tu cac thang hop le."""
    kq = PhanTich(du_lieu_mau, cau_hinh_mau).tra_loi()
    assert kq["so_thang"] == 3
    assert kq["so_thang_hop_le"] == 1
    assert kq["so_thang_bi_loai"] == 2
    assert kq["trung_vi_delta"] == pytest.approx(8)


def test_tra_loi_khong_co_thang_hop_le_bao_loi(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra DuLieuRongError khi tra loi ma khong co thang hop le."""
    df = du_lieu_mau.assign(wind_speed=np.nan)
    with pytest.raises(DuLieuRongError, match="Khong co thang"):
        PhanTich(df, cau_hinh_mau).tra_loi()


# Kiem tra dau vao: cot bat buoc, ngay, kieu so, cau hinh va tinh bat bien.
def test___init___phan_tich_thieu_cot(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra ThieuCotError khi bang dau vao thieu cot wind_speed."""
    with pytest.raises(ThieuCotError, match="wind_speed"):
        PhanTich(du_lieu_mau.drop(columns=["wind_speed"]), cau_hinh_mau)


def test___init___phan_tich_ngay_trung(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra LoiPM25Error khi bang du lieu co ngay trung lap."""
    df = pd.concat([du_lieu_mau, du_lieu_mau.iloc[[0]]], ignore_index=True)
    with pytest.raises(LoiPM25Error, match="trung"):
        PhanTich(df, cau_hinh_mau)


def test___init___phan_tich_ngay_sai_dinh_dang(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra LoiPM25Error khi cot ngay chua gia tri sai dinh dang."""
    df = du_lieu_mau.copy()
    df["ngay"] = df["ngay"].astype(object)
    df.loc[0, "ngay"] = "khong_phai_ngay"
    with pytest.raises(LoiPM25Error, match="ngay khong hop le"):
        PhanTich(df, cau_hinh_mau)


def test___init___phan_tich_so_gio_vuot_24(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra LoiPM25Error khi so gio hop le vuot qua 24."""
    df = du_lieu_mau.copy()
    df.loc[0, "so_gio_hop_le"] = 25
    with pytest.raises(LoiPM25Error, match="so_gio_hop_le"):
        PhanTich(df, cau_hinh_mau)


def test___init___phan_tich_kieu_so_chua_duoc_lam_sach(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra LoiPM25Error khi cot wind_speed co kieu chuoi."""
    df = du_lieu_mau.copy()
    df["wind_speed"] = df["wind_speed"].astype(str)
    with pytest.raises(LoiPM25Error, match="wind_speed"):
        PhanTich(df, cau_hinh_mau)


def test_mot_thang_khong_sua_bang_goc(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra phan tich mot thang khong lam thay doi bang du lieu goc."""
    ban_sao = du_lieu_mau.copy(deep=True)
    PhanTich(du_lieu_mau, cau_hinh_mau).mot_thang(2021, 1)
    pd.testing.assert_frame_equal(du_lieu_mau, ban_sao)


def test___init___phan_tich_tham_so_sai_bao_loi_cau_hinh(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra LoiCauHinhError khi thu tu hai phan vi gio khong hop le."""
    cau_hinh_mau["phan_tich"]["phan_vi_gio_manh"] = 0.1
    with pytest.raises(LoiCauHinhError, match="phan_vi_gio_yeu"):
        PhanTich(du_lieu_mau, cau_hinh_mau)


# Giai doan tong hop theo nhom: nhom nam/thang va cot nhom khong ton tai.
def test_theo_nhom_theo_nam_thang(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra tong hop theo nam va thang, so ngay va trung vi PM2.5."""
    bang = PhanTich(du_lieu_mau, cau_hinh_mau).theo_nhom(["nam", "thang"])
    assert len(bang) == 1
    assert bang.iloc[0]["n_ngay"] == 16
    assert bang.iloc[0]["pm25_trung_vi"] == pytest.approx(7)


def test_theo_nhom_cot_khong_ton_tai(
    du_lieu_mau: pd.DataFrame, cau_hinh_mau: CauHinh
) -> None:
    """Kiem tra ThieuCotError khi cot dung de nhom khong ton tai."""
    with pytest.raises(ThieuCotError, match="Khong co cot nhom"):
        PhanTich(du_lieu_mau, cau_hinh_mau).theo_nhom(["cot_la"])


# Giao dien cong khai tong_hop: truong hop thuong va ca bien theo muc 5.5.
def test_tong_hop_truong_hop_thuong(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra tong_hop tra ve bang gom mot nhom va trung vi PM2.5 dung."""
    monkeypatch.setattr(
        CauHinh,
        "tu_tep",
        classmethod(lambda cls, duong_dan="cau_hinh.yaml": cau_hinh_mau)
    )
    bang = tong_hop(du_lieu_mau, ["nam"])
    assert isinstance(bang, pd.DataFrame)
    assert len(bang) == 1
    assert bang.iloc[0]["n_ngay"] == 16
    assert bang.iloc[0]["pm25_trung_vi"] == pytest.approx(7)
    
    
def test_tong_hop_thieu_cot_nhom(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra tong_hop phat sinh ThieuCotError khi cot nhom khong ton tai."""
    monkeypatch.setattr(
        CauHinh,
        "tu_tep",
        classmethod(lambda cls, duong_dan="cau_hinh.yaml": cau_hinh_mau)
    )
    with pytest.raises(ThieuCotError):
        tong_hop(du_lieu_mau, ["cot_la"])

    
# Giao dien cong khai tra_loi_cau_hoi: truong hop thuong va ca bien theo muc 5.5.
def test_tra_loi_cau_hoi_truong_hop_thuong(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra tra_loi_cau_hoi tra ve ket qua toan ky va thong ke thang."""
    monkeypatch.setattr(
        CauHinh,
        "tu_tep",
        classmethod(lambda cls, duong_dan="cau_hinh.yaml": cau_hinh_mau)
    )
    ket_qua = tra_loi_cau_hoi(du_lieu_mau)
    assert isinstance(ket_qua, dict)
    assert ket_qua["trung_vi_delta"] == pytest.approx(8)
    assert ket_qua["so_thang_hop_le"] == 1
    assert ket_qua["so_thang_bi_loai"] == 2
    
    
def test_tra_loi_cau_hoi_toan_gio_thieu(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra tra_loi_cau_hoi phat sinh DuLieuRongError khi wind_speed toan NaN."""
    monkeypatch.setattr(
        CauHinh,
        "tu_tep",
        classmethod(lambda cls, duong_dan="cau_hinh.yaml": cau_hinh_mau)
    )
    df = du_lieu_mau.assign(wind_speed=float("nan"))
    with pytest.raises(DuLieuRongError):
        tra_loi_cau_hoi(df)


# Giai doan phan nhom ngay: gio yeu, trung gian, gio manh va thang bi loai.
def test_phan_nhom_ngay_co_du_ba_nhom(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra phan nhom ngay thanh gio yeu, trung gian va gio manh."""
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
    """Kiem tra nhan khong_du_mau va ly do thieu_ngay khi thang chi co 14 ngay."""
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
    """Kiem tra giu cac ngay bang nguong gio va so ngay cua tung nhom."""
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
    """Kiem tra phan nhom ngay khong lam thay doi DataFrame goc."""
    ban_sao = du_lieu_mau.copy(deep=True)
    pt = PhanTich(du_lieu_mau, cau_hinh_mau)
    pt.phan_nhom_ngay()
    pd.testing.assert_frame_equal(du_lieu_mau, ban_sao)


# Chuan bi du lieu cho giai doan so sanh khi tuong giua hai nhom gio.
@pytest.fixture
def du_lieu_khi_tuong(
    du_lieu_mau: pd.DataFrame,
) -> pd.DataFrame:
    """Tao du lieu khi tuong co trung vi biet truoc de kiem tra bang tay."""
    df = du_lieu_mau.copy(deep=True)
    df["temperature"] = ([10.0] * 4 + [15.0] * 8 + [20.0] * 4)
    df["humidity"] = ([80.0] * 4 + [70.0] * 8 + [60.0] * 4)
    df["pressure"] = ([1010.0] * 4 + [1012.0] * 8 + [1014.0] * 4)
    return df


# Giai doan so sanh khi tuong: trung vi, du lieu thieu va tinh bat bien.
def test_khi_tuong_nhom_tinh_trung_vi(
    du_lieu_khi_tuong: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra trung vi va chenh lech khi tuong giua hai nhom gio."""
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
    du_lieu_khi_tuong: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:    
    """Kiem tra so mau bang 0 va chenh lech la NaN khi ap suat thieu toan bo."""
    df = du_lieu_khi_tuong.copy()
    df["pressure"] = np.nan
    bang = PhanTich(df, cau_hinh_mau).khi_tuong_nhom()
    ap_suat = bang.loc[bang["bien"].eq("pressure")].iloc[0]
    assert ap_suat["n_yeu_co_du_lieu"] == 0
    assert ap_suat["n_manh_co_du_lieu"] == 0
    assert pd.isna(ap_suat["chenh_lech_yeu_tru_manh"])
    

def test_khi_tuong_nhom_thieu_mot_phan(
    du_lieu_khi_tuong: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra bo qua ngay thieu nhiet do khi dem mau va tinh trung vi."""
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
    du_lieu_khi_tuong: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra ThieuCotError khi bang khi tuong thieu cot humidity."""
    df = du_lieu_khi_tuong.drop(columns="humidity")
    with pytest.raises(ThieuCotError, match="humidity"):
        PhanTich(df, cau_hinh_mau).khi_tuong_nhom()


def test_khi_tuong_nhom_sai_kieu(
    du_lieu_khi_tuong: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra LoiPM25Error khi cot temperature co kieu chuoi."""
    df = du_lieu_khi_tuong.copy()
    df["temperature"] = df["temperature"].astype(str)
    with pytest.raises(LoiPM25Error, match="temperature"):
        PhanTich(df, cau_hinh_mau).khi_tuong_nhom()
        
        
def test_khi_tuong_nhom_thang_bi_loai(
    du_lieu_khi_tuong: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra bang khi tuong rong va giu cot ket qua khi thang bi loai."""
    # Chi con 14 ngay, khong du 15 ngay
    df = du_lieu_khi_tuong.iloc[:14].copy()
    bang = PhanTich(df, cau_hinh_mau).khi_tuong_nhom()
    assert bang.empty
    assert "chenh_lech_yeu_tru_manh" in bang.columns


def test_khi_tuong_nhom_khong_sua_df(
    du_lieu_khi_tuong: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra phan tich khi tuong khong lam thay doi DataFrame goc."""
    ban_goc = du_lieu_khi_tuong.copy(deep=True)

    PhanTich(du_lieu_khi_tuong, cau_hinh_mau,).khi_tuong_nhom()

    pd.testing.assert_frame_equal(du_lieu_khi_tuong, ban_goc,)
    

# Chuan bi cau hinh va du lieu bon thang voi delta biet truoc.
@pytest.fixture
def cau_hinh_noi_bat(cau_hinh_mau: CauHinh) -> CauHinh:
    """Tao cau hinh kiem thu cac thang co chenh lech lon."""
    cau_hinh_mau["lam_sach"]["ngay_ket_thuc"] = ("2021-04-30")
    cau_hinh_mau["phan_tich"]["phan_vi_delta_lon"] = 0.75
    return cau_hinh_mau


def du_lieu_bon_thang(kich_ban: str) -> pd.DataFrame:
    """Doc du lieu bon thang cua kich ban tu tep mau CSV."""
    duong_dan = Path(__file__).resolve().parent / "du_lieu_mau" / "bon_thang_mau.csv"
    bang = pd.read_csv(duong_dan, parse_dates=["ngay"])
    return (
        bang.loc[bang["kich_ban"].eq(kich_ban)]
        .drop(columns="kich_ban")
        .reset_index(drop=True)
    )


# Giai doan chon thang noi bat: phan vi |delta|, delta am va thang khong hop le.
def test_thang_chenh_lech_lon_chon_dung_phan_vi(cau_hinh_noi_bat: CauHinh) -> None:
    """Kiem tra chon thang co tri tuyet doi delta dat phan vi 75% va ghep khi tuong."""
    df = du_lieu_bon_thang("phan_vi")
    pt = PhanTich(df, cau_hinh_noi_bat)
    bang = pt.thang_chenh_lech_lon()
    
    # Q75 cua [10, 20, 30, 40] bang 32.5
    assert set(bang["thang"]) == {"2021-04"}
    assert bang["nguong_delta_tuyet_doi"].iloc[0] == pytest.approx(32.5)
    
    nhiet = bang.loc[bang["bien"].eq("temperature")].iloc[0]
    assert nhiet["chenh_lech_yeu_tru_manh"] == pytest.approx(-10)
    

def test_thang_chenh_lech_lon_chon_delta_am(cau_hinh_noi_bat: CauHinh) -> None:
    """Kiem tra thang co delta am nhung tri tuyet doi lon van duoc chon."""
    df = du_lieu_bon_thang("delta_am")
    bang = PhanTich(df, cau_hinh_noi_bat).thang_chenh_lech_lon()
    
    assert set(bang["thang"]) == {"2021-01"}
    assert bang["delta"].iloc[0] == pytest.approx(-60)
    assert bang["delta_tuyet_doi"].iloc[0] == pytest.approx(60)   
    

def test_thang_chenh_lech_lon_bo_thang_khong_hop_le(cau_hinh_noi_bat: CauHinh) -> None:
    """Kiem tra loai thang khong hop le truoc khi tinh phan vi tri tuyet doi delta."""
    df = du_lieu_bon_thang("thang_khong_hop_le")
    
    # Thang 01 chi con 14 ngay
    df = df.loc[
        ~((df["ngay"].dt.month == 1) & (df["ngay"].dt.day > 14))
    ]
    bang = PhanTich(df, cau_hinh_noi_bat).thang_chenh_lech_lon()
    
    # Chi tinh phan vi tu [20, 30, 40]
    assert set(bang["thang"]) == {"2021-04"}
    assert bang["nguong_delta_tuyet_doi"].iloc[0] == pytest.approx(35)


def test_thang_chenh_lech_lon_khong_co_thang_hop_le(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_noi_bat: CauHinh,
) -> None:
    """Kiem tra bang thang chenh lech lon rong va giu cac cot can thiet khi khong co thang hop le."""
    df = du_lieu_mau.copy()
    df["wind_speed"] = 2.0
    bang = PhanTich(df, cau_hinh_noi_bat).thang_chenh_lech_lon()
    assert isinstance(bang, pd.DataFrame)
    assert bang.empty
    assert "thang" in bang.columns
    assert "delta" in bang.columns
    assert "bien" in bang.columns


# Chuan bi cac nguong thay the cho giai doan phan tich do nhay.
@pytest.fixture
def cau_hinh_do_nhay(
    cau_hinh_mau: CauHinh,
) -> CauHinh:
    """Tao cau hinh gia lap cho phan tich do nhay."""
    cau_hinh_mau["phan_tich"]["do_nhay"] = {
        "so_gio_thay_the": 20,
        "phan_vi_gio_yeu_thay_the": 1 / 3,
        "phan_vi_gio_manh_thay_the": 2 / 3
    }
    return cau_hinh_mau


# Giai doan phan tich do nhay: bon kich ban, mat thang va bao toan dau vao.
def test_do_nhay_co_du_bon_kich_ban(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_do_nhay: CauHinh,
) -> None:
    """Kiem tra so luong va ket qua cua bon kich ban."""
    pt = PhanTich(du_lieu_mau, cau_hinh_do_nhay)
    bang = pt.do_nhay()
    assert bang["kich_ban"].tolist() == [
        "goc",
        "doi_gio",
        "doi_phan_vi",
        "doi_ca_hai",
    ]
    assert len(bang) == 4
    assert bang["trung_vi_delta"].tolist() == pytest.approx([8, 8, 6, 6])
    assert bang["thay_doi_trung_vi_so_voi_goc"].tolist() == pytest.approx([0, 0, -2, -2])
    assert bang["so_thang_chung"].tolist() == [1, 1, 1, 1]
    assert bang["trung_vi_chenh_delta_cung_thang"].tolist() == pytest.approx([0, 0, -2, -2])


def test_do_nhay_thieu_cau_hinh(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra loi khi thieu cau hinh do nhay."""
    with pytest.raises(LoiCauHinhError, match="do_nhay"):
        PhanTich(du_lieu_mau, cau_hinh_mau).do_nhay()
        
        
def test_do_nhay_mat_thang_do_thay_nguong_gio(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_do_nhay: CauHinh,
) -> None:
    """Kiem tra thang bi loai khi tang nguong so gio."""
    df = du_lieu_mau.copy()
    df.loc[[0, 1], "so_gio_hop_le"] = 18
    bang = PhanTich(df, cau_hinh_do_nhay).do_nhay()
    goc = bang.loc[bang["kich_ban"].eq("goc")].iloc[0]
    doi_gio = bang.loc[bang["kich_ban"].eq("doi_gio")].iloc[0]
    
    assert goc["so_thang_hop_le"] == 1
    assert doi_gio["so_thang_hop_le"] == 0
    assert pd.isna(doi_gio["trung_vi_delta"])
    assert doi_gio["so_thang_chung"] == 0
    assert pd.isna(doi_gio["trung_vi_chenh_delta_cung_thang"])
    

def test_do_nhay_khong_sua_du_lieu_va_cau_hinh(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_do_nhay: CauHinh,
) -> None:
    """Kiem tra do nhay khong lam thay doi dau vao."""
    from copy import deepcopy
    df_goc = du_lieu_mau.copy(deep=True)
    c_goc = deepcopy(cau_hinh_do_nhay["phan_tich"])
    pt = PhanTich(du_lieu_mau, cau_hinh_do_nhay)
    pt.do_nhay()
    pd.testing.assert_frame_equal(du_lieu_mau, df_goc)
    assert cau_hinh_do_nhay["phan_tich"] == c_goc
