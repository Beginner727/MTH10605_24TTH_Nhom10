"""Kiểm tra nhãn, cửa sổ đầu vào và dự báo qua ranh giới năm."""
import numpy as np
import pandas as pd
import pytest

from src.pm25.mo_hinh import DATE, MET, PM, Modele, chia_ky, cua_so, du_doan, lich

def bang_mau():
    ngay = pd.date_range("2022-12-01", periods=40)
    b = pd.DataFrame({DATE: ngay})
    for i, cot in enumerate([*MET, PM]):
        b[cot] = np.arange(len(b), dtype=float) + i
    return lich(b)


def test_chia_ky_lay_dung_ba_ngay_tiep_theo():
    ngay = pd.date_range("2024-01-07", periods=4)
    b = pd.DataFrame({PM: [70, 80, 90, 100]}, index=ngay)
    ok = pd.Series(True, index=ngay)
    mau, y = chia_ky(b, ok, "2024-01-08", "2024-01-10")
    assert mau.tolist() == [True, False, False, False]
    assert y[0].tolist() == [80, 90, 100]


@pytest.mark.parametrize("che_do", ["khi_tuong", "co_pm"])
def test_khong_dung_tuong_lai(che_do):
    b = bang_mau()
    sau = b.copy()
    sau.loc[sau.index > b.index[18], [*MET, PM]] = 9000
    x, ok, _ = cua_so(b, che_do, 7)
    x_moi, ok_moi, _ = cua_so(sau, che_do, 7)
    np.testing.assert_allclose(x[:19], x_moi[:19], equal_nan=True)
    assert ok.iloc[18] and ok_moi.iloc[18]


def test_ngay_thieu_khi_tuong():
    b = bang_mau()
    b.loc["2022-12-15", MET] = np.nan
    _, ok, _ = cua_so(b, "khi_tuong", 7)
    assert not ok.loc["2022-12-18"]
    assert ok.loc["2022-12-22"]


def test_ngay_dich_thieu_pm():
    b = bang_mau()
    b.loc["2022-12-15", PM] = np.nan
    _, ok, _ = cua_so(b, "khi_tuong", 7)
    mau, _ = chia_ky(b, ok, "2022-12-01", "2022-12-31")
    assert not mau[b.index.get_loc("2022-12-12")]


def test_du_doan_qua_nam():
    b = bang_mau()
    x, ok, features = cua_so(b, "khi_tuong", 7)
    train, y = chia_ky(b, ok, "2022-12-01", "2022-12-24")
    model = Modele("RF", False, {"seed": 1, "trees": 3}).fit(x[train], y[train])
    goi = dict(model=model, mode="khi_tuong", features=features,
               window=7, train_end="2022-12-24")
    rows = du_doan(goi, b, "2022-12-31")
    assert [r["ngay_dich"] for r in rows] == ["2023-01-01", "2023-01-02", "2023-01-03"]
    assert all(np.isfinite(r["pm25"]) for r in rows)
