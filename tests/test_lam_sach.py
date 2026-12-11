"""Kiem thu khau lam sach, thong ke bat bien va hop nhat du lieu."""

import hashlib
import subprocess
import sys
from pathlib import Path
import pandas as pd
import pytest
import yaml

THU_MUC_SRC = Path(__file__).resolve().parents[1] / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from pm25.cau_hinh import CauHinh  # noqa: E402
from pm25.lam_sach import (  # noqa: E402
    BoHopNhatDuLieu,
    BoLamSach,
    lam_sach,
    thong_ke_lam_sach,
)
from pm25.lop_co_so import (  # noqa: E402
    CotToanThieuError,
    DuLieuRongError,
    LoiPM25Error,
    ThieuCotError,
)
from pm25.nap import nap_du_lieu  # noqa: E402

THU_MUC_MAU = Path(__file__).parent / "du_lieu_mau"


def test_lam_sach_khong_sua_bang_goc_va_goi_hai_lan_nhu_nhau() -> None:
    """Kiem tra lam_sach khong sua df truyen vao va dam bao tinh bat bien."""
    goc = nap_du_lieu(THU_MUC_MAU / "waqi_mau.csv")
    ban_sao_goc = goc.copy(deep=True)

    lan_1 = lam_sach(goc)
    lan_2 = lam_sach(goc)
    lan_lap = lam_sach(lan_1)

    pd.testing.assert_frame_equal(goc, ban_sao_goc)
    pd.testing.assert_frame_equal(lan_1, lan_2)
    pd.testing.assert_frame_equal(lan_1, lan_lap)
    assert len(lan_1) == 3
    gio = lan_1.loc[lan_1["Specie"] == "wind-speed", "median"].iloc[0]
    assert gio == pytest.approx(2.8)


def test_lam_sach_bang_rong() -> None:
    """Ca bien bat buoc 1: bang rong phai phat ra DuLieuRongError."""
    bang_rong = pd.DataFrame(
        columns=["thoi_gian_utc", "pm25", "don_vi", "co_loi"]
    )
    with pytest.raises(DuLieuRongError):
        lam_sach(bang_rong)


def test_lam_sach_thieu_cot_bat_buoc() -> None:
    """Ca bien bat buoc 2: bang thieu cot bat buoc phat ra ThieuCotError."""
    bang_thieu = pd.DataFrame({"thoi_gian_utc": ["2021-01-01T00:00:00Z"]})
    with pytest.raises(ThieuCotError):
        lam_sach(bang_thieu)


def test_lam_sach_cot_toan_gia_tri_thieu() -> None:
    """Ca bien bat buoc 3: cot pm25 toan NaN phat ra CotToanThieuError."""
    bang_toan_thieu = pd.DataFrame(
        {
            "thoi_gian_utc": [
                "2021-01-01T00:00:00Z",
                "2021-01-01T01:00:00Z",
            ],
            "pm25": [None, float("nan")],
            "don_vi": ["µg/m³", "µg/m³"],
            "co_loi": [False, False],
        }
    )
    with pytest.raises(CotToanThieuError):
        lam_sach(bang_toan_thieu)


def test_thong_ke_lam_sach_bat_bien_waqi_tinh_tay() -> None:
    """Kiem thu bat bien: doi chieu thong_ke_lam_sach voi dap so tinh tay WAQI."""
    truoc = nap_du_lieu(THU_MUC_MAU / "waqi_mau.csv")
    sau = lam_sach(truoc)
    ket_qua = thong_ke_lam_sach(truoc, sau)
    assert ket_qua == {
        "gia_tri_thieu": 1,
        "ban_ghi_trung": 1,
        "kieu_sai": 1,
        "danh_muc_chuan_hoa": 2,
    }


def test_thong_ke_lam_sach_bat_bien_openaq_tinh_tay() -> None:
    """Kiem thu bat bien: doi chieu thong_ke_lam_sach voi dap so tinh tay OpenAQ."""
    truoc = nap_du_lieu(THU_MUC_MAU / "openaq_mau.json")
    sau = lam_sach(truoc)
    ket_qua = thong_ke_lam_sach(truoc, sau)
    assert len(sau) == 2
    assert ket_qua == {
        "gia_tri_thieu": 1,
        "ban_ghi_trung": 1,
        "kieu_sai": 2,
        "danh_muc_chuan_hoa": 1,
    }


def test_thong_ke_lam_sach_bang_rong() -> None:
    """Ca bien cho thong_ke_lam_sach khi bang dau vao rong."""
    rong = pd.DataFrame(
        columns=["thoi_gian_utc", "pm25", "don_vi", "co_loi"]
    )
    with pytest.raises(DuLieuRongError):
        thong_ke_lam_sach(rong, rong)


def test_hop_nhat_du_lieu_phat_hien_khoa_khong_khop() -> None:
    """Kiem tra BoHopNhatDuLieu tao du chuoi ngay va ghi nhan khoa lech."""
    cfg = CauHinh(
        {
            "du_an": {"seed": 20262},
            "duong_dan": {},
            "openaq": {"don_vi_chuan": "µg/m³"},
            "waqi": {},
            "lam_sach": {
                "ngay_bat_dau": "2021-01-01",
                "ngay_ket_thuc": "2021-01-03",
                "bien_khi_tuong": ["wind-speed", "temperature"],
            },
            "phan_tich": {},
            "bieu_do": {},
        }
    )
    oaq_sach = lam_sach(nap_du_lieu(THU_MUC_MAU / "openaq_mau.json"))
    waqi_sach = lam_sach(nap_du_lieu(THU_MUC_MAU / "waqi_mau.csv"))
    waqi_them = pd.DataFrame(
        [
            {
                "Date": "2021-01-03",
                "Country": "VN",
                "City": "Hanoi",
                "Specie": "wind-speed",
                "count": 24.0,
                "min": 1.0,
                "max": 3.0,
                "median": 2.0,
                "variance": 0.5,
            }
        ]
    )
    waqi_gop = pd.concat([waqi_sach, waqi_them], ignore_index=True)
    gio, ngay, lech = BoHopNhatDuLieu(cfg).hop_nhat(oaq_sach, waqi_gop)

    assert len(gio) == 2
    assert len(ngay) == 3
    assert len(lech) == 1
    assert lech["loai_lech"].iloc[0] == "co_gio_thieu_pm25"
    so_gio_ngay_2 = ngay.loc[
        ngay["ngay"] == "2021-01-02", "so_gio_hop_le"
    ].iloc[0]
    assert so_gio_ngay_2 == 0


def test_thong_ke_dem_trung_sau_loc_va_dung_nguong_cau_hinh() -> None:
    truoc = nap_du_lieu(THU_MUC_MAU / "openaq_mau.json").iloc[[0, 1]].copy()
    truoc["pm25"] = [15.0, 46.0]
    cfg = CauHinh.tu_tep(THU_MUC_SRC.parent / "cau_hinh.yaml")
    cfg["lam_sach"]["pm25_toi_thieu"] = 20.0
    bo_lam_sach = BoLamSach(cfg)
    sau = bo_lam_sach.thuc_hien(truoc)

    assert sau["pm25"].tolist() == [46.0]
    assert bo_lam_sach.thong_ke(truoc, sau) == {
        "gia_tri_thieu": 0,
        "ban_ghi_trung": 0,
        "kieu_sai": 1,
        "danh_muc_chuan_hoa": 0,
    }
    with pytest.raises(LoiPM25Error, match="so|dong"):
        bo_lam_sach.thong_ke(truoc, truoc)


def test_lam_sach_openaq_co_dang_chu() -> None:
    truoc = nap_du_lieu(THU_MUC_MAU / "openaq_mau.json").iloc[[0, 3, 5]].copy()
    truoc["co_loi"] = ["False", "True", "khong_ro"]
    sau = lam_sach(truoc)

    assert sau["pm25"].tolist() == [45.0]
    assert sau["co_loi"].tolist() == [False]


def test_hop_nhat_kiem_tra_cot_va_khoa_trung() -> None:
    cfg = CauHinh.tu_tep(THU_MUC_SRC.parent / "cau_hinh.yaml")
    oaq = lam_sach(nap_du_lieu(THU_MUC_MAU / "openaq_mau.json"))
    waqi = lam_sach(nap_du_lieu(THU_MUC_MAU / "waqi_mau.csv"))
    gop = BoHopNhatDuLieu(cfg)

    with pytest.raises(ThieuCotError, match="OpenAQ.*pm25"):
        gop.hop_nhat(oaq.drop(columns="pm25"), waqi)

    gio_hanoi = waqi.loc[waqi["Specie"] == "wind-speed"]
    nhieu_noi = pd.concat([waqi, gio_hanoi.assign(City="Da Nang")], ignore_index=True)
    with pytest.raises(LoiPM25Error, match="WAQI trung khoa.*wind-speed"):
        gop.hop_nhat(oaq, nhieu_noi)


def test_chay_lam_sach_tu_hai_nguon_mau(tmp_path: Path) -> None:
    goc = THU_MUC_SRC.parent
    du_lieu_cfg = yaml.safe_load((goc / "cau_hinh.yaml").read_text(encoding="utf-8"))
    du_lieu_cfg["lam_sach"].update(ngay_bat_dau="2021-01-01", ngay_ket_thuc="2021-01-03")
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    du_lieu_cfg["tai_du_lieu"] = []
    for tep in ("openaq_mau.json", "waqi_mau.csv"):
        noi_dung = (THU_MUC_MAU / tep).read_bytes()
        (raw / tep).write_bytes(noi_dung)
        du_lieu_cfg["tai_du_lieu"].append({
            "ten": tep,
            "link": f"https://drive.google.com/file/d/{Path(tep).stem}/view",
            "kich_thuoc_byte": len(noi_dung),
            "sha256": hashlib.sha256(noi_dung).hexdigest(),
        })
    (raw / "openaq_khong_co_trong_danh_sach.json").write_text("khong phai JSON")
    (tmp_path / "test.yaml").write_text(yaml.safe_dump(du_lieu_cfg), encoding="utf-8")

    lenh = [sys.executable, str(goc / "chay.py"), "--giai-doan", "lam-sach",
            "--cau-hinh", "test.yaml"]
    ket_qua = subprocess.run(lenh, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert ket_qua.returncode == 0, ket_qua.stderr
    assert ket_qua.stdout.strip() == "[xong] lam-sach"
    for khoa in ("tep_openaq_sach", "tep_waqi_sach", "tep_khoa_lech",
                 "tep_gio_hop_nhat", "tep_ngay_sach"):
        assert (tmp_path / du_lieu_cfg["duong_dan"][khoa]).is_file()
    nhat_ky = tmp_path / du_lieu_cfg["duong_dan"]["nhat_ky"]
    assert "Da ghi" in nhat_ky.read_text(encoding="utf-8")

    (raw / "waqi_mau.csv").unlink()
    that_bai = subprocess.run(lenh, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert that_bai.returncode != 0
    assert "waqi_mau.csv (Thieu)" in that_bai.stderr
    assert "Traceback" not in that_bai.stderr
