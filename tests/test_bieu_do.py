"""Kiem thu cac chuc nang truc quan hoa du lieu."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure

THU_MUC_SRC = (Path(__file__).resolve().parents[1] / "src")

if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))
    
from pm25.cau_hinh import CauHinh
from pm25.bieu_do import BieuDo, ve_bieu_do
from pm25.lop_co_so import LoiCauHinhError, ThieuCotError, DuLieuRongError


# Chuan bi: cau hinh ve bieu do va du lieu ngay tu tests/du_lieu_mau/.
@pytest.fixture
def cau_hinh_mau() -> CauHinh:
    """Tao cau hinh gia lap de kiem thu bieu do."""
    return CauHinh({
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
            "phan_vi_delta_lon": 0.75,
            "do_nhay": {
                "so_gio_thay_the": 20,
                "phan_vi_gio_yeu_thay_the": 1 / 3,
                "phan_vi_gio_manh_thay_the": 2 / 3,
            },
        },
        "bieu_do": {
            "dpi": 150,
            "kich_thuoc": [12, 9],
        },
    })
    

@pytest.fixture
def du_lieu_mau() -> pd.DataFrame:
    """Tao bang du lieu gia lap gom 16 ngay."""
    duong_dan = (Path(__file__).resolve().parent / "du_lieu_mau" / "ngay_mau.csv")
    
    return pd.read_csv(duong_dan, parse_dates=["ngay"])
    

# Giai doan xuat hinh: ham ve_bieu_do tao du tam tep PNG trong thu muc chi dinh.
def test_ve_bieu_do_tao_du_tep(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra ham cong khia tao du cac tep PNG."""
    monkeypatch.setattr(
        CauHinh,
        "tu_tep",
        classmethod(lambda cls, duong_dan="cau_hinh.yaml": cau_hinh_mau),
    )
    thu_muc = tmp_path / "hinh"
    ket_qua = ve_bieu_do(du_lieu_mau, thu_muc)
    assert isinstance(ket_qua, list)
    assert len(ket_qua) == 8
    assert {tep.name for tep in ket_qua} == {
        "01_do_phu_du_lieu.png",
        "02_pm25_hai_nhom_gio.png",
        "03_delta_theo_thang.png",
        "04_phan_bo_delta.png",
        "05_khi_tuong_thang_lon.png",
        "06_do_nhay.png",
        "07_tuong_quan_gio_pm25.png",
        "08_delta_theo_thang_trong_nam.png"
    }
    for tep in ket_qua:
        assert isinstance(tep, Path)
        assert tep.exists()
        assert tep.is_file()
        assert tep.parent == thu_muc
        assert tep.suffix == ".png"
        assert tep.stat().st_size > 0
        
        with tep.open("rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"
            
            
# Kiem tra ve tong the: bao toan dau vao, thang bi loai, cot thieu va DPI.
def test_ve_tat_ca_khong_sua_df(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra viec ve bieu do khong sua du lieu goc."""
    ban_goc = du_lieu_mau.copy(deep=True)
    bd = BieuDo(du_lieu_mau, cau_hinh_mau)
    bd.ve_tat_ca(tmp_path)
    pd.testing.assert_frame_equal(du_lieu_mau, ban_goc)
    
    
def test_ve_tat_ca_khong_co_thang_hop_le(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra ve bieu do khi khong co thang hop le."""
    df = du_lieu_mau.copy()
    df["wind_speed"] = 2.0
    bd = BieuDo(df, cau_hinh_mau)
    assert bd.bang["delta"].isna().all()
    ket_qua = bd.ve_tat_ca(tmp_path)
    assert len(ket_qua) == 8
    
    assert all(
        tep.exists() and tep.stat().st_size > 0
        for tep in ket_qua
    )
    
    
def test___init___bieu_do_thieu_cot(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra loi khi du lieu thieu cot bat buoc."""
    
    df = du_lieu_mau.drop(columns=["wind_speed"])
    
    with pytest.raises(ThieuCotError, match="wind_speed"):
        BieuDo(df, cau_hinh_mau)
        

def test___init___bieu_do_dpi_khong_hop_le(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
) -> None:
    """Kiem tra loi khi dpi khong dat yeu cau."""
    cau_hinh_mau["bieu_do"]["dpi"] = 100
    
    with pytest.raises(LoiCauHinhError, match="dpi"):
        BieuDo(du_lieu_mau, cau_hinh_mau)
        

# Giao dien cong khai ve_bieu_do: bang rong phat sinh loi va khong tao tep.
def test_ve_bieu_do_bang_rong(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path, 
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra ve_bieu_do bao loi khi bang rong va khong tao tep."""
    monkeypatch.setattr(
        CauHinh,
        "tu_tep",
        classmethod(lambda cls, duong_dan="cau_hinh.yaml": cau_hinh_mau)
    )
    df = du_lieu_mau.iloc[:0].copy()
    with pytest.raises(DuLieuRongError):
        ve_bieu_do(df, tmp_path)
    assert not list(tmp_path.iterdir())


# Giai doan ve rieng tung hinh: phan bo delta, khi tuong va do nhay.
def test_ve_phan_bo_delta_tao_tep_png(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra tao bieu do phan bo delta."""
    bd = BieuDo(du_lieu_mau, cau_hinh_mau)
    tep = bd.ve_phan_bo_delta(tmp_path)
    assert isinstance(tep, Path)
    assert tep.name == "04_phan_bo_delta.png"
    assert tep.parent == tmp_path
    assert tep.is_file()
    assert tep.stat().st_size > 0
    

def test_ve_khi_tuong_thang_lon_tao_tep_png(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra tao bieu do khi tuong cua cac thang noi bat."""
    bd = BieuDo(du_lieu_mau, cau_hinh_mau)
    tep = bd.ve_khi_tuong_thang_lon(tmp_path)
    assert isinstance(tep, Path)
    assert tep.name == "05_khi_tuong_thang_lon.png"
    assert tep.parent == tmp_path
    assert tep.is_file()
    assert tep.stat().st_size > 0
    
    
def test_ve_do_nhay_tao_tep_png(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra tao bieu do phan tich do nhay."""
    bd = BieuDo(du_lieu_mau, cau_hinh_mau)
    tep = bd.ve_do_nhay(tmp_path)
    assert isinstance(tep, Path)
    assert tep.name == "06_do_nhay.png"
    assert tep.parent == tmp_path
    assert tep.is_file()
    assert tep.stat().st_size > 0
    
    
# Giai doan ve khi tuong: xu ly bien co toan bo gia tri thieu.
def test_ve_khi_tuong_thang_lon_co_bien_toan_thieu(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra ve bieu do khi mot bien khi tuong toan NaN."""
    df = du_lieu_mau.copy()
    df["pressure"] = float("nan")
    bd = BieuDo(df, cau_hinh_mau)
    tep = bd.ve_khi_tuong_thang_lon(tmp_path)
    assert tep.is_file()
    assert tep.stat().st_size > 0
    

# Kiem tra trinh bay phan bo delta: nhan va chu giai khi co/khong co du lieu.
@pytest.mark.parametrize("co_du_lieu", [True, False])
def test_ve_phan_bo_delta_luon_co_nhan_va_chu_giai(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    co_du_lieu: bool,
) -> None:
    """Kiem tra nhan va chu giai khi co hoac khong co thang hop le."""
    df = du_lieu_mau.copy()
    if not co_du_lieu:
        df["wind_speed"] = 2.0
    bd = BieuDo(df, cau_hinh_mau)
    hinh = []

    def ghi_nhan(fig: Figure, thu_muc_ra: str | Path, ten_tep: str) -> Path:
        hinh.append(fig)
        return Path(thu_muc_ra) / ten_tep

    monkeypatch.setattr(bd, "_luu_hinh", ghi_nhan)
    bd.ve_phan_bo_delta(tmp_path)
    ax = hinh[0].axes[0]
    assert ax.get_title() == "Distribution of Monthly PM2.5 Differences"
    assert ax.get_xlabel() == "PM2.5 differences (µg/m³)"
    assert ax.get_ylabel() == "Frequency (months)"
    assert ax.get_legend() is not None
    assert "Zero difference" in ax.get_legend_handles_labels()[1]
    
    
# Giai doan ve tuong quan va quy luat delta theo thang trong nam.
def test_ve_tuong_quan_gio_pm25_tao_tep_png(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra tao bieu do tuong quan gio va PM2.5."""
    bd = BieuDo(du_lieu_mau, cau_hinh_mau)
    tep = bd.ve_tuong_quan_gio_pm25(tmp_path)
    assert isinstance(tep, Path)
    assert tep.name == "07_tuong_quan_gio_pm25.png"
    assert tep.parent == tmp_path
    assert tep.is_file()
    assert tep.stat().st_size > 0
    
    
def test_ve_delta_theo_thang_trong_nam_tao_tep_png(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra tao bieu do delta theo thang trong nam."""
    bd = BieuDo(du_lieu_mau, cau_hinh_mau)
    tep = bd.ve_delta_theo_thang_trong_nam(tmp_path)
    assert isinstance(tep, Path)
    assert tep.name == "08_delta_theo_thang_trong_nam.png"
    assert tep.parent == tmp_path
    assert tep.is_file()
    assert tep.stat().st_size > 0
    
    
# Ca bien cua bieu do tuong quan: gio khong doi va khong co ngay hop le.
def test_ve_tuong_quan_gio_pm25_gio_khong_doi(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra ve tuong quan khi toc do gio khong doi."""
    df = du_lieu_mau.copy()
    df["wind_speed"] = 2.0
    bd = BieuDo(df, cau_hinh_mau)
    tep = bd.ve_tuong_quan_gio_pm25(tmp_path)
    assert tep.is_file()
    assert tep.stat().st_size > 0
    
    
def test_ve_tuong_quan_gio_pm25_khong_co_ngay_hop_le(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
) -> None:
    """Kiem tra ve tuong quan khi khong co ngay hop le."""
    df = du_lieu_mau.copy()
    df["so_gio_hop_le"] = 0
    bd = BieuDo(df, cau_hinh_mau)
    assert bd.pt.ngay_hop_le().empty
    tep = bd.ve_tuong_quan_gio_pm25(tmp_path)
    assert tep.is_file()
    assert tep.stat().st_size > 0
    
    
# Kiem tra noi dung do nhay: gia tri cot cua ba subplot va nhan N/A.
def test_ve_do_nhay_noi_dung(
    du_lieu_mau: pd.DataFrame,
    cau_hinh_mau: CauHinh,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra noi dung cua ba bieu do con do nhay."""
    bd = BieuDo(du_lieu_mau, cau_hinh_mau)
    nan = float("nan")
    bang = pd.DataFrame({
        "kich_ban": [
            "goc",
            "doi_gio",
            "doi_phan_vi",
            "doi_ca_hai",
        ],
        "trung_vi_delta": [14.0, 13.0, nan, 12.0],
        "so_thang_hop_le": [5, 4, 0, 3],
        "so_thang_chung": [5, 3, 0, 2],
        "thay_doi_trung_vi_so_voi_goc": [0.0, -1.0, nan, -2.0],
        "trung_vi_chenh_delta_cung_thang": [0.0, 2.0, nan, -3.0],
    })
    
    monkeypatch.setattr(type(bd.pt), "do_nhay", lambda self: bang)
    
    hinh = {}
    def luu_gia(
        self: BieuDo, fig: Figure, thu_muc_ra: str | Path, ten_tep: str
    ) -> Path:
        hinh["fig"] = fig
        return Path(thu_muc_ra) / ten_tep
    
    monkeypatch.setattr(BieuDo, "_luu_hinh", luu_gia)
    tep = bd.ve_do_nhay(tmp_path)
    assert tep.name == "06_do_nhay.png"
    fig = hinh["fig"]
    assert len(fig.axes) == 3
    ax1, ax2, ax3 = fig.axes
    
    # Kiem tra so nhom cot cua tung bieu do
    assert len(ax1.containers) == 1
    assert len(ax2.containers) == 2
    assert len(ax3.containers) == 2
    
    # Kiem tra trung vi delta.
    assert [
        cot.get_height() 
        for cot in ax1.containers[0]
    ] == pytest.approx([14.0, 13.0, nan, 12.0], nan_ok=True)
    
    # Kiem tra so thang hop le.
    assert [
        cot.get_height()
        for cot in ax2.containers[0]
    ] == [5, 4, 0, 3]
    
    # Kiem tra so thang chung.
    assert [
        cot.get_height()
        for cot in ax2.containers[1]
    ] == [5, 3, 0, 2]
    
    # Kiem tra thay doi trung vi toan ky.
    assert [
        cot.get_height()
        for cot in ax3.containers[0]
    ] == pytest.approx([0.0, -1.0, nan, -2.0], nan_ok=True)
    
    # Kiem tra thay doi tren cung tap thang.
    assert [
        cot.get_height()
        for cot in ax3.containers[1]
    ] == pytest.approx([0.0, 2.0, nan, -3.0], nan_ok=True)
    
    # Kiem tra nhan du lieu thieu.
    assert sum(
        text.get_text() == "N/A"
        for text in ax1.texts
    ) == 1
    
    assert sum(
        text.get_text() == "N/A"
        for text in ax3.texts
    ) == 2
