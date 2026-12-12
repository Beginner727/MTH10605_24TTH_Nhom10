"""Kiem thu khau nap du lieu OpenAQ va WAQI ."""

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

THU_MUC_SRC = Path(__file__).resolve().parents[1] / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from pm25.cau_hinh import CauHinh  # noqa: E402
from pm25.lop_co_so import (  # noqa: E402
    LoiGoiApiError,
    LoiNapDuLieuError,
    ThieuCotError,
)
from pm25.nap import NapOpenAQ, NapWAQI, nap_du_lieu  # noqa: E402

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


@pytest.fixture
def cau_hinh_tai(tmp_path: Path) -> CauHinh:
    """Tao cau hinh tai mot nam, voi moi trang hai ban ghi."""
    cfg = CauHinh.tu_tep(THU_MUC_SRC.parent / "cau_hinh.yaml")
    cfg["openaq"].update(
        cac_nam=[2021],
        mau_tep_dem=str(tmp_path / "openaq_7441_{nam}.json"),
        limit=2,
        nghi_giua_trang_giay=0,
        so_lan_thu_lai=2,
    )
    return cfg


def test_nap_openaq_tai_api_thieu_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cau_hinh_tai: CauHinh
) -> None:
    """Can API key khi tep bo dem chua ton tai."""
    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    bo_nap = NapOpenAQ(tmp_path, cau_hinh=cau_hinh_tai)
    with pytest.raises(LoiGoiApiError, match="OPENAQ_API_KEY"):
        bo_nap.tai_ve_bo_dem()


def test_nap_openaq_phan_trang_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cau_hinh_tai: CauHinh
) -> None:
    """Giu dung moc UTC va noi ket qua tu hai trang."""
    monkeypatch.setenv("OPENAQ_API_KEY", "khoa_gia_lap")
    trang_da_goi = []

    def gia_lap_get(
        url: str,
        *,
        headers: dict[str, str],
        params: dict[str, Any],
        timeout: int,
    ) -> Mock:
        assert url.endswith("/sensors/21632/measurements")
        assert headers == {"X-API-Key": "khoa_gia_lap"}
        assert timeout == cau_hinh_tai["openaq"]["timeout_giay"]
        assert params["datetime_from"] == "2021-01-01T00:00:00Z"
        assert params["datetime_to"] == "2022-01-01T00:00:00Z"
        assert params["limit"] == 2
        trang = params["page"]
        trang_da_goi.append(trang)
        gia_tri = {1: [10.0, 20.0], 2: [30.0]}[trang]
        ket_qua = {"results": [{"value": v} for v in gia_tri]}
        return Mock(status_code=200, json=Mock(return_value=ket_qua))

    monkeypatch.setattr(requests, "get", gia_lap_get)
    ds_tep = NapOpenAQ(tmp_path, cau_hinh=cau_hinh_tai).tai_ve_bo_dem()
    assert trang_da_goi == [1, 2]
    assert len(ds_tep) == 1
    noi_dung = json.loads(ds_tep[0].read_text(encoding="utf-8"))
    assert len(noi_dung["results"]) == 3
    assert [dong["value"] for dong in noi_dung["results"]] == [10.0, 20.0, 30.0]


def test_nap_openaq_bo_dem_khong_can_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cau_hinh_tai: CauHinh
) -> None:
    """Dung tep co san truoc khi kiem tra API key hay goi mang."""
    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    goi_mang = Mock(side_effect=AssertionError("Khong can goi mang."))
    monkeypatch.setattr(requests, "get", goi_mang)
    tep = tmp_path / "openaq_7441_2021.json"
    tep.write_text("[]", encoding="utf-8")

    assert NapOpenAQ(tmp_path, cau_hinh=cau_hinh_tai).tai_ve_bo_dem() == [tep]
    goi_mang.assert_not_called()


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


def test_nap_openaq_tai_lai_loi_giu_tep_cu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cau_hinh_tai: CauHinh
) -> None:
    """Tai lai that bai sau trang dau thi tep da co van nguyen ven."""
    monkeypatch.setenv("OPENAQ_API_KEY", "khoa_gia_lap")
    monkeypatch.setattr("pm25.nap.time.sleep", lambda _: None)
    trang_dau = Mock(status_code=200, json=Mock(return_value={"results": [{}, {}]}))
    loi_tam_thoi = Mock(status_code=503)
    goi_mang = Mock(side_effect=[trang_dau, loi_tam_thoi, loi_tam_thoi])
    monkeypatch.setattr(requests, "get", goi_mang)
    tep = tmp_path / "openaq_7441_2021.json"
    tep.write_text('{"results": [{"value": 45}]}', encoding="utf-8")
    noi_dung_cu = tep.read_bytes()

    with pytest.raises(LoiGoiApiError, match="503"):
        NapOpenAQ(tmp_path, cau_hinh=cau_hinh_tai).tai_ve_bo_dem(tai_lai=True)

    assert goi_mang.call_count == 3
    assert tep.read_bytes() == noi_dung_cu
