"""Kiem thu loc ngay hop le, Pearson khong ro ri, KB0-KB5 va chi so RMSE/MAPE."""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestRegressor

THU_MUC_SRC = Path(__file__).resolve().parents[1] / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from pm25.cau_hinh import CauHinh  # noqa: E402
from pm25.mo_phong_RF import (  # noqa: E402
    MOC_CO_SO,
    chay_mo_phong_random_forest,
    chia_tap_theo_nam,
    chuan_bi_du_lieu_ngay,
    kiem_chung_chuoi_thoi_gian,
    so_sanh_kich_ban,
    tao_mo_hinh,
    tinh_chi_so_mo_phong,
    tinh_pearson,
)


@pytest.fixture
def bang_ngay_mau() -> pd.DataFrame:
    """Tao bang ngay hop nhat mau gom ca ngay thieu gio, NaN va hai giai doan nam."""
    cac_ngay = [
        "2020-01-01", "2020-06-01", "2021-01-01", "2021-07-01",
        "2022-01-01", "2022-08-01", "2023-01-01", "2023-09-01",
        "2023-10-01", "2023-11-01", "2024-01-01", "2024-06-01",
    ]
    n = len(cac_ngay)
    df = pd.DataFrame({
        "ngay": cac_ngay,
        "pm25_trung_binh": [48.0, 22.0, 52.0, 19.0, 60.0, 25.0, 55.0, 30.0, 35.0, 42.0, 58.0, 24.0],
        "so_gio_hop_le": [24, 24, 24, 24, 24, 24, 24, 24, 17, 24, 24, 24],
        "dew": [8.0, 24.0, 7.0, 25.0, 6.0, 23.0, 9.0, 20.0, 15.0, 12.0, 8.5, 24.5],
        "pressure": [
            1022.0, 1004.0, 1024.0, 1003.0, 1025.0, 1006.0,
            1021.0, 1010.0, 1012.0, 1018.0, 1023.0, 1005.0,
        ],
        "temperature": [16.0, 31.0, 15.0, 32.0, 14.0, 30.0, 17.0, 28.0, 24.0, 21.0, 16.5, 31.5],
        "humidity": [65.0, 78.0, 68.0, 76.0, 62.0, 80.0, 70.0, 74.0, 72.0, 69.0, 67.0, 75.0],
        "wind_speed": [1.5, 3.6, 1.3, 3.8, 1.1, 3.4, 1.6, 2.9, 2.5, 2.1, 1.4, 3.5],
    })
    assert len(df) == n
    df.loc[9, "dew"] = float("nan")
    return df


def test_chuan_bi_du_lieu_loc_du_gio_va_bao_loi(bang_ngay_mau: pd.DataFrame) -> None:
    hop_le = chuan_bi_du_lieu_ngay(bang_ngay_mau, 18)
    assert len(hop_le) == 10
    assert "2023-10-01" not in hop_le.index.strftime("%Y-%m-%d")
    assert "2023-11-01" not in hop_le.index.strftime("%Y-%m-%d")

    with pytest.raises(ValueError, match="thieu cot.*dew"):
        chuan_bi_du_lieu_ngay(bang_ngay_mau.drop(columns="dew"), 18)
    with pytest.raises(ValueError, match="dang rong"):
        chuan_bi_du_lieu_ngay(bang_ngay_mau.iloc[0:0], 18)
    with pytest.raises(ValueError, match="duy nhat"):
        chuan_bi_du_lieu_ngay(pd.concat([bang_ngay_mau, bang_ngay_mau.iloc[[0]]]), 18)


def test_chia_tap_theo_nam_tach_biet_va_bao_loi(bang_ngay_mau: pd.DataFrame) -> None:
    du_lieu = chuan_bi_du_lieu_ngay(bang_ngay_mau, 18)
    hl, kd = chia_tap_theo_nam(du_lieu, 2024)
    assert len(hl) == 8 and (hl.index.year < 2024).all()
    assert len(kd) == 2 and (kd.index.year == 2024).all()
    with pytest.raises(ValueError, match="2025"):
        chia_tap_theo_nam(du_lieu, 2025)


def test_pearson_chi_dung_tap_huan_luyen(bang_ngay_mau: pd.DataFrame) -> None:
    du_lieu = chuan_bi_du_lieu_ngay(bang_ngay_mau, 18)
    hl_goc, _ = chia_tap_theo_nam(du_lieu, 2024)
    r_goc = tinh_pearson(hl_goc)

    sua_kd = bang_ngay_mau.copy()
    sua_kd.loc[sua_kd["ngay"].str.startswith("2024"), "pm25_trung_binh"] = 999.0
    hl_sau, _ = chia_tap_theo_nam(chuan_bi_du_lieu_ngay(sua_kd, 18), 2024)
    pd.testing.assert_series_equal(r_goc, tinh_pearson(hl_sau))


def test_chi_so_mo_phong_khop_tinh_tay() -> None:
    y_that = pd.Series([10.0, 20.0])
    y_doan = pd.Series([12.0, 16.0])
    cs = tinh_chi_so_mo_phong(y_that, y_doan)
    assert cs["rmse"] == pytest.approx(math.sqrt(10.0))
    assert cs["mape"] == pytest.approx(20.0)

    with pytest.raises(ValueError, match="bang 0"):
        tinh_chi_so_mo_phong(pd.Series([0.0, 10.0]), pd.Series([1.0, 10.0]))


THAM_SO = {"n_estimators": 8, "min_samples_leaf": 1, "n_jobs": 1}


def test_pipeline_chon_dung_cot_va_thu_tu() -> None:
    X = pd.DataFrame({
        "wind_speed": [1.0, 2.0, 4.0, 7.0],
        "humidity": [80.0, 71.0, 63.0, 65.0],
        "cot_khac": ["a", "b", "c", "d"],
    })
    y = 2.0 * X["wind_speed"] + 3.0 * X["humidity"]
    mh = tao_mo_hinh(["humidity", "wind_speed"]).fit(X, y)
    assert mh.named_steps["chon_cot"].transform(X)[0].tolist() == [80.0, 1.0]
    du_bao = mh.predict(pd.DataFrame({"wind_speed": [3.0], "humidity": [90.0]}))
    rf = mh.named_steps["hoi_quy"]
    assert isinstance(rf, RandomForestRegressor)
    assert (rf.n_estimators, rf.min_samples_leaf, rf.random_state) == (200, 5, 42)
    assert y.min() <= du_bao[0] <= y.max()
    assert du_bao[0] == pytest.approx(rf.predict([[90.0, 3.0]])[0])


def test_sau_kich_ban_kb0_den_kb5_va_thu_tu_pearson(bang_ngay_mau: pd.DataFrame) -> None:
    du_lieu = chuan_bi_du_lieu_ngay(bang_ngay_mau, 18)
    hl, kd = chia_tap_theo_nam(du_lieu, 2024)
    pearson = tinh_pearson(hl)
    bang, mo_phong_kd = so_sanh_kich_ban(hl, kd, pearson, tham_so_rf=THAM_SO)

    assert bang["kich_ban"].tolist() == ["KB0", "KB1", "KB2", "KB3", "KB4", "KB5"]
    assert bang["bien_vua_them"].tolist() == [MOC_CO_SO, *pearson.index.tolist()]
    assert pd.isna(bang.loc[0, "r_pearson"])
    tb_hl = float(hl["pm25_trung_binh"].mean())
    assert mo_phong_kd["KB0"].tolist() == pytest.approx([tb_hl] * len(kd))
    assert bang["so_ngay_hl"].tolist() == [8] * 6
    assert bang["so_ngay_kd"].tolist() == [2] * 6
    assert list(mo_phong_kd.columns) == [
        "pm25_thuc_te", "KB0", "KB1", "KB2", "KB3", "KB4", "KB5",
    ]


def test_kiem_chung_chuoi_thoi_gian_sau_kich_ban(bang_ngay_mau: pd.DataFrame) -> None:
    du_lieu = chuan_bi_du_lieu_ngay(bang_ngay_mau, 18)
    bang_cv = kiem_chung_chuoi_thoi_gian(du_lieu, so_lat=2, tham_so_rf=THAM_SO)
    assert bang_cv["kich_ban"].tolist() == ["KB0", "KB1", "KB2", "KB3", "KB4", "KB5"]
    assert (bang_cv["rmse_cv"] > 0).all()
    assert (bang_cv["mape_cv"] > 0).all()


def test_chay_mo_phong_ghi_csv(
    bang_ngay_mau: pd.DataFrame, tmp_path: Path
) -> None:
    tep_ngay = tmp_path / "data" / "processed" / "ngay.csv"
    tep_ngay.parent.mkdir(parents=True)
    bang_ngay_mau.to_csv(tep_ngay, index=False, encoding="utf-8")

    cfg = CauHinh({
        "du_an": {"seed": 20262},
        "duong_dan": {
            "tep_ngay_sach": "data/processed/ngay.csv",
            "thu_muc_ket_qua": "ket_qua",
            "thu_muc_mo_phong_rf": "ket_qua/doi_chieu_mo_phong",
        },
        "openaq": {},
        "waqi": {},
        "lam_sach": {},
        "phan_tich": {"so_gio_hop_le_toi_thieu": 18, "nam_kiem_dinh": 2024,
                      "random_forest": {"tham_so": THAM_SO}},
        "bieu_do": {},
    })
    kq = chay_mo_phong_random_forest(cfg, tmp_path)
    assert kq["so_ngay_hl"] == 8 and kq["so_ngay_kd"] == 2
    tep_r = tmp_path / "ket_qua" / "doi_chieu_mo_phong" / "tuong_quan_pearson.csv"
    tep_kb = tmp_path / "ket_qua" / "doi_chieu_mo_phong" / "so_sanh_mo_phong.csv"
    assert tep_r.is_file() and len(pd.read_csv(tep_r)) == 5
    assert tep_kb.is_file() and len(pd.read_csv(tep_kb)) == 6

    assert not (tep_r.parent / "do_quan_trong_bien.csv").is_file()
    assert (tep_r.parent / "kiem_chung_chuoi_thoi_gian.csv").is_file()
    db = pd.read_csv(tep_r.parent / "mo_phong_theo_ngay.csv")
    chon = kq["kich_ban_chon"]
    phan_du = db[chon] - db["pm25_thuc_te"]
    assert db["phan_du"].tolist() == pytest.approx(phan_du.tolist())


def test_doc_yaml_va_tach_nam_kiem_dinh(bang_ngay_mau, tmp_path):
    cfg = {k: {} for k in CauHinh.KHOA_BAT_BUOC}
    cfg["duong_dan"] = {"tep_ngay_sach": "ngay.csv", "thu_muc_ket_qua": "kq",
                         "thu_muc_mo_phong_rf": "rf"}
    cfg["phan_tich"] = {"so_gio_hop_le_toi_thieu": 18,
                         "random_forest": {"tham_so": THAM_SO, "so_lat": 2}}
    (tmp_path / "cau_hinh.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    bang_ngay_mau.to_csv(tmp_path / "ngay.csv", index=False)
    kq = chay_mo_phong_random_forest(thu_muc_goc=tmp_path)
    assert (tmp_path / "rf" / "so_sanh_mo_phong.csv").is_file()
    hl, _ = chia_tap_theo_nam(kq["du_lieu_hop_le"])
    cv = kiem_chung_chuoi_thoi_gian(hl, so_lat=2, tham_so_rf=THAM_SO)
    pd.testing.assert_frame_equal(kq["bang_cv"], cv)
    assert kq["kich_ban_chon"] == cv.loc[cv.rmse_cv.idxmin(), "kich_ban"]
