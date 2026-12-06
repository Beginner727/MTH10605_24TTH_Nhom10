"""Kiem thu khau nap du lieu OpenAQ va WAQI (khong can mang, khong dung data/)."""

import json
import sys
from pathlib import Path
from typing import Any
import pytest

THU_MUC_SRC = Path(__file__).resolve().parents[1] / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from pm25.cau_hinh import CauHinh  # noqa: E402
from pm25.lop_co_so import (  # noqa: E402
    LoiGoiApiError,
    LoiNapDuLieuError,
    ThieuCotError,
)
from pm25.nap import NapOpenAQ, nap_du_lieu  # noqa: E402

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


def test_nap_openaq_tai_api_thieu_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ca bien: goi tai API khi chua dat bien moi truong key phai bao loi."""
    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    cfg = CauHinh(
        {
            "du_an": {"seed": 20262},
            "duong_dan": {},
            "openaq": {"bien_moi_truong_key": "OPENAQ_API_KEY"},
            "waqi": {},
            "lam_sach": {},
            "phan_tich": {},
            "bieu_do": {},
        }
    )
    bo_nap = NapOpenAQ(tmp_path, cau_hinh=cfg)
    with pytest.raises(LoiGoiApiError):
        bo_nap.tai_ve_bo_dem()


def test_nap_openaq_phan_trang_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gia lap phan trang REST API 2 trang ma khong can ket noi mang."""
    monkeypatch.setenv("OPENAQ_API_KEY", "khoa_gia_lap")
    mau_tep = (tmp_path / "openaq_7441_{nam}.json").as_posix()
    cfg = CauHinh(
        {
            "du_an": {"seed": 20262},
            "duong_dan": {},
            "openaq": {
                "url_goc": "https://api.openaq.org/v3",
                "bien_moi_truong_key": "OPENAQ_API_KEY",
                "location_id": 7441,
                "tham_so": "pm25",
                "cac_nam": [2021],
                "mau_tep_dem": mau_tep,
                "limit": 2,
                "timeout_giay": 5,
                "nghi_giua_trang_giay": 0.0,
                "so_lan_thu_lai": 1,
            },
            "waqi": {},
            "lam_sach": {},
            "phan_tich": {},
            "bieu_do": {},
        }
    )
    bo_nap = NapOpenAQ(tmp_path, cau_hinh=cfg)

    def gia_lap_get(
        phien: Any,
        url: str,
        tham_so: dict[str, Any] | None,
        timeout: int,
        so_lan_thu: int,
    ) -> dict[str, Any]:
        _ = (phien, timeout, so_lan_thu)
        if url.endswith("/locations/7441"):
            return {
                "results": [
                    {
                        "name": "Hanoi",
                        "timezone": "Asia/Bangkok",
                        "licenses": [],
                        "sensors": [
                            {"id": 21632, "parameter": {"name": "pm25"}}
                        ],
                    }
                ]
            }
        trang = int((tham_so or {}).get("page", 1))
        if trang == 1:
            return {"results": [{"value": 10.0}, {"value": 20.0}]}
        return {"results": [{"value": 30.0}]}

    monkeypatch.setattr(bo_nap, "_goi_get_json", gia_lap_get)
    ds_tep = bo_nap.tai_ve_bo_dem()
    assert len(ds_tep) == 1
    noi_dung = json.loads(ds_tep[0].read_text(encoding="utf-8"))
    assert len(noi_dung["results"]) == 3
