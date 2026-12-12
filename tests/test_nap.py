"""Kiem thu khau nap du lieu OpenAQ va WAQI ."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import gdown
import pandas as pd
import pytest

THU_MUC_SRC = Path(__file__).resolve().parents[1] / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from pm25.cau_hinh import CauHinh  # noqa: E402
from pm25.lop_co_so import (  # noqa: E402
    LoiNapDuLieuError,
    ThieuCotError,
)
from pm25.nap import (  # noqa: E402
    NapWAQI,
    kiem_tra_du_lieu_tho,
    nap_du_lieu,
    tai_du_lieu_tu_drive,
)

THU_MUC_MAU = Path(__file__).parent / "du_lieu_mau"


def test_nap_du_lieu_openaq_json_hop_le() -> None:
    """Doc tep JSON mau OpenAQ tra ve dung so dong va cac cot chuan."""
    df = nap_du_lieu(THU_MUC_MAU / "openaq_mau.json")
    assert len(df) == 6
    assert {"thoi_gian_utc", "pm25", "don_vi", "co_loi"}.issubset(df.columns)


def test_nap_du_lieu_waqi_csv_hop_le() -> None:
    """Doc tep CSV mau WAQI bo qua dong '#' va lay dung 6 dong."""
    df = nap_du_lieu(THU_MUC_MAU / "waqi_mau.csv")
    assert len(df) == 6
    assert "Specie" in df.columns and "median" in df.columns


def test_nap_du_lieu_duong_dan_khong_ton_tai() -> None:
    """Ca bien: duong dan khong ton tai phai phat ra LoiNapDuLieuError."""
    with pytest.raises(LoiNapDuLieuError):
        nap_du_lieu(THU_MUC_MAU / "khong_ton_tai.json")


def test_nap_du_lieu_csv_thieu_cot_bat_buoc(tmp_path: Path) -> None:
    """Ca bien: tep CSV thieu cot bat buoc phai phat ra ThieuCotError."""
    tep_loi = tmp_path / "thieu_cot.csv"
    tep_loi.write_text(
        "Date,City,median\n2021-01-01,Hanoi,3.2\n", encoding="utf-8"
    )
    with pytest.raises(ThieuCotError):
        nap_du_lieu(tep_loi)


def test_nap_du_lieu_openaq_danh_sach_tu_notebook(tmp_path: Path) -> None:
    """Chap nhan ca JSON chi chua danh sach ban ghi."""
    tep_mau = THU_MUC_MAU / "openaq_mau.json"
    du_lieu = json.loads(tep_mau.read_text(encoding="utf-8"))
    tep = tmp_path / "openaq_hanoi_2021.json"
    tep.write_text(json.dumps(du_lieu["results"]), encoding="utf-8")

    cot_so_sanh = ["thoi_gian_utc", "pm25", "don_vi", "co_loi"]
    pd.testing.assert_frame_equal(
        nap_du_lieu(tep)[cot_so_sanh], nap_du_lieu(tep_mau)[cot_so_sanh]
    )


def test_nap_du_lieu_waqi_loc_qua_nhieu_khoi(tmp_path: Path) -> None:
    """Loc VN va Hanoi ca khi CSV duoc doc qua nhieu khoi."""
    tep_mau = THU_MUC_MAU / "waqi_mau.csv"
    noi_dung = tep_mau.read_text(encoding="utf-8").rstrip()
    tep = tmp_path / "waqi.csv"
    tep.write_text(
        noi_dung + "\n2021-01-03,VN,Danang,temperature,24,20,25,22,1\n",
        encoding="utf-8",
    )
    cfg = CauHinh.tu_tep(THU_MUC_SRC.parent / "cau_hinh.yaml")
    cfg["waqi"]["kich_thuoc_khoi"] = 2

    ket_qua = NapWAQI(tep, cau_hinh=cfg).doc()
    assert len(ket_qua) == 6
    assert ket_qua["Country"].unique().tolist() == ["VN"]
    assert ket_qua["City"].unique().tolist() == ["Hanoi"]


@pytest.fixture
def cau_hinh_tai(tmp_path: Path) -> CauHinh:
    cfg = CauHinh.tu_tep(THU_MUC_SRC.parent / "cau_hinh.yaml")
    cfg["duong_dan"]["thu_muc_raw"] = str(tmp_path / "data" / "raw")
    cfg["tai_du_lieu"][:] = [
        {
            "ten": ten,
            "link": f"https://drive.google.com/file/d/mau-{i}/view",
            "kich_thuoc_byte": len(noi_dung),
            "sha256": hashlib.sha256(noi_dung).hexdigest(),
        }
        for i, (ten, noi_dung) in enumerate(
            [("openaq_mau.json", b"[]"), ("waqi_mau.csv", b"a,b\n1,2\n")]
        )
    ]
    return cfg


def test_tai_drive_tai_dung_tep_thieu_va_dung_lai_tep_hop_le(
    cau_hinh_tai: CauHinh, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tai = Mock(side_effect=lambda *, output, **_: output.write(b"a,b\n1,2\n"))
    monkeypatch.setattr(gdown, "download", tai)
    raw = Path(cau_hinh_tai["duong_dan"]["thu_muc_raw"])
    raw.mkdir(parents=True)
    json_mau = raw / "openaq_mau.json"
    json_mau.write_bytes(b"[]")
    sua_lan_cuoi = json_mau.stat().st_mtime_ns

    ket_qua = tai_du_lieu_tu_drive(cau_hinh_tai)
    assert list(ket_qua.values()) == ["Dat", "Dat"]
    assert tai.call_count == 1
    assert tai.call_args.kwargs["url"].endswith("/mau-1/view")
    assert Path(tai.call_args.kwargs["output"].name) == raw / "waqi_mau.csv"
    assert sorted(tep.name for tep in raw.iterdir()) == ["openaq_mau.json", "waqi_mau.csv"]
    assert json_mau.stat().st_mtime_ns == sua_lan_cuoi

    assert tai_du_lieu_tu_drive(cau_hinh_tai) == ket_qua
    assert tai.call_count == 1


def test_xac_minh_phan_biet_thieu_sai_kich_thuoc_va_sai_sha256(
    cau_hinh_tai: CauHinh,
) -> None:
    raw = Path(cau_hinh_tai["duong_dan"]["thu_muc_raw"])
    assert list(kiem_tra_du_lieu_tho(cau_hinh_tai).values()) == ["Thieu", "Thieu"]
    assert not raw.exists()

    raw.mkdir(parents=True)
    (raw / "openaq_mau.json").write_bytes(b"{}")
    (raw / "waqi_mau.csv").write_bytes(b"a,b")
    assert list(kiem_tra_du_lieu_tho(cau_hinh_tai).values()) == [
        "Sai SHA-256", "Sai kich thuoc (3 byte)",
    ]


def test_tai_gian_doan_bao_loi_va_lan_sau_tai_lai(
    cau_hinh_tai: CauHinh, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = Path(cau_hinh_tai["duong_dan"]["thu_muc_raw"])
    raw.mkdir(parents=True)
    (raw / "openaq_mau.json").write_bytes(b"[]")

    def tai_do(*, output, **_):
        output.write(b"a,b")
        raise gdown.DownloadError("Mat mang.")

    with monkeypatch.context() as patch:
        patch.setattr(gdown, "download", tai_do)
        ket_qua = tai_du_lieu_tu_drive(cau_hinh_tai)
    assert ket_qua[raw / "waqi_mau.csv"] == "Tai that bai: Mat mang."
    assert kiem_tra_du_lieu_tho(cau_hinh_tai)[raw / "waqi_mau.csv"] == "Sai kich thuoc (3 byte)"

    monkeypatch.setattr(gdown, "download", lambda *, output, **_: output.write(b"a,b\n1,2\n"))
    assert list(tai_du_lieu_tu_drive(cau_hinh_tai).values()) == ["Dat", "Dat"]
