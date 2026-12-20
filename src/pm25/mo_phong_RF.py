"""Mo phong nong do PM2.5 cung ngay tu nam bien khi tuong bang Random Forest."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from .cau_hinh import CauHinh

BIEN_KHI_TUONG = ["dew", "pressure", "temperature", "humidity", "wind_speed"]
COT_MUC_TIEU = "pm25_trung_binh"
NHAN_BIEN = {
    "dew": "Điểm sương",
    "wind_speed": "Tốc độ gió",
    "pressure": "Áp suất",
    "temperature": "Nhiệt độ",
    "humidity": "Độ ẩm",
}
MOC_CO_SO = "moc_co_so"


def chuan_bi_du_lieu_ngay(
    bang_ngay: pd.DataFrame, so_gio_toi_thieu: int
) -> pd.DataFrame:
    """Loc ngay du gio PM2.5 hop le va du nam bien khi tuong tren lich UTC.

    Tham so:
        bang_ngay: bang ngay da hop nhat (data/processed/ngay.csv).
        so_gio_toi_thieu: so gio PM2.5 hop le toi thieu trong ngay.

    Tra ve:
        Bang DataFrame co chi so DatetimeIndex 'ngay', khong con NaN.

    Ngoai le:
        ValueError: khi bang rong, thieu cot hoac ngay UTC khong hop le/trung.
    """
    cac_cot = ["ngay", COT_MUC_TIEU, "so_gio_hop_le", *BIEN_KHI_TUONG]
    cot_thieu = [cot for cot in cac_cot if cot not in bang_ngay]
    if cot_thieu:
        raise ValueError("Bang ngay thieu cot: " + ", ".join(cot_thieu))
    if bang_ngay.empty:
        raise ValueError("Bang ngay dang rong.")

    bang = bang_ngay[cac_cot].copy()
    bang["ngay"] = pd.to_datetime(bang["ngay"], format="%Y-%m-%d", errors="raise")
    if bang["ngay"].isna().any() or bang["ngay"].duplicated().any():
        raise ValueError("Khoa ngay UTC phai day du va duy nhat.")

    bang = bang.set_index("ngay").sort_index()
    bang = bang.apply(pd.to_numeric).replace([float("inf"), -float("inf")], float("nan"))
    hop_le = bang[bang["so_gio_hop_le"].ge(so_gio_toi_thieu)]
    hop_le = hop_le[[COT_MUC_TIEU, *BIEN_KHI_TUONG]].dropna()
    if hop_le.empty:
        raise ValueError("Khong co ngay nao du dieu kien hop le de mo phong.")
    return hop_le


def chia_tap_theo_nam(
    du_lieu: pd.DataFrame, nam_kiem_dinh: int = 2024
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tach du lieu huan luyen (< nam_kiem_dinh) va kiem dinh (== nam_kiem_dinh).

    Tham so:
        du_lieu: bang ngay hop le co DatetimeIndex.
        nam_kiem_dinh: nam dung lam tap kiem dinh doc lap.

    Tra ve:
        Cap DataFrame (huan_luyen, kiem_dinh).

    Ngoai le:
        ValueError: khi tap huan luyen hoac tap kiem dinh bi rong.
    """
    huan_luyen = du_lieu.loc[du_lieu.index.year < nam_kiem_dinh]
    kiem_dinh = du_lieu.loc[du_lieu.index.year == nam_kiem_dinh]
    if huan_luyen.empty or kiem_dinh.empty:
        raise ValueError(
            f"Thieu du lieu hop le truoc hoac trong nam {nam_kiem_dinh}."
        )
    return huan_luyen, kiem_dinh


THAM_SO_MAC_DINH = {
    "n_estimators": 200,
    "min_samples_leaf": 5,
    "random_state": 42,
    "n_jobs": -1,
}


def tao_mo_hinh(cot_dau_vao: list[str], tham_so_rf: dict | None = None) -> Pipeline:
    """Tao pipeline mo phong PM2.5 tu cac bien khi tuong"""
    chon_cot = ColumnTransformer([("giu_cot", "passthrough", cot_dau_vao)])
    tham_so = THAM_SO_MAC_DINH.copy()

    if tham_so_rf is not None:
        tham_so.update(tham_so_rf)

    rf = RandomForestRegressor(**tham_so)    
    return Pipeline([("chon_cot", chon_cot), ("hoi_quy", rf)])


def tinh_pearson(huan_luyen: pd.DataFrame) -> pd.Series:
    """Tinh Pearson co dau tren tap huan luyen, sap xep theo |r| giam dan.

    Tham so:
        huan_luyen: bang du lieu huan luyen.

    Tra ve:
        Series he so Pearson co chi so la ten bien da xep theo |r| giam dan.

    Ngoai le:
        Khong phat sinh ngoai le.
    """
    r = huan_luyen[[*BIEN_KHI_TUONG, COT_MUC_TIEU]].corr().loc[
        BIEN_KHI_TUONG, COT_MUC_TIEU
    ]
    thu_tu = r.abs().sort_values(ascending=False, kind="stable").index
    return r.loc[thu_tu]


def tinh_chi_so_mo_phong(
    y_thuc_te: pd.Series, y_du_bao: pd.Series
) -> dict[str, float]:
    """Tinh RMSE (ug/m3) va MAPE (%) dung thu tu (y_that, y_doan).

    Tham so:
        y_thuc_te: chuoi gia tri PM2.5 thuc do.
        y_du_bao: chuoi gia tri PM2.5 mo phong tu mo hinh.

    Tra ve:
        Tu dien gom hai khoa 'rmse' va 'mape'.

    Ngoai le:
        ValueError: khi chuoi rong hoac co gia tri thuc do bang 0.
    """
    if len(y_thuc_te) == 0 or len(y_thuc_te) != len(y_du_bao):
        raise ValueError("Hai chuoi thuc do va du bao phai khac rong va bang do dai.")
    if (y_thuc_te == 0).any():
        raise ValueError("Khong the tinh MAPE khi co gia tri thuc do bang 0.")
    rmse = float(root_mean_squared_error(y_thuc_te, y_du_bao))
    mape = float(mean_absolute_percentage_error(y_thuc_te, y_du_bao) * 100.0)
    return {"rmse": rmse, "mape": mape}



def _mo_phong_kich_ban(hl, kd, pearson, tham_so_rf, *, tinh_ca_hl=False):
    """Mo phong nong do PM2.5 theo cac kich ban KB0-KB5.

    Tham so:
        hl: bang du lieu huan luyen.
        kd: bang du lieu kiem dinh.
        pearson: he so tuong quan Pearson cua cac bien khi tuong.
        tham_so_rf: cac tham so cua mo hinh Random Forest.
        tinh_ca_hl: co tinh du bao tren tap huan luyen hay khong.

    Tra ve:
        Lan luot cung cap ten kich ban, bien vua them, ket qua
        du bao tren tap huan luyen va tap kiem dinh.

    Ngoai le:
        ValueError: khi khong du nam bien khi tuong.
    """
    thu_tu = pearson.index.tolist()
    if sorted(thu_tu) != sorted(BIEN_KHI_TUONG):
        raise ValueError("Can du 5 bien khi tuong de chay KB1–KB5.")

    y_hl = hl[COT_MUC_TIEU]
    trung_binh = y_hl.mean()
    db_hl = pd.Series(trung_binh, index=hl.index) if tinh_ca_hl else None
    yield "KB0", MOC_CO_SO, db_hl, pd.Series(trung_binh, index=kd.index)

    x_hl, x_kd = hl[BIEN_KHI_TUONG], kd[BIEN_KHI_TUONG]
    for k, bien in enumerate(thu_tu, start=1):
        mh = tao_mo_hinh(thu_tu[:k], tham_so_rf)
        mh.fit(x_hl, y_hl)
        db_hl = pd.Series(mh.predict(x_hl), index=hl.index) if tinh_ca_hl else None
        db_kd = pd.Series(mh.predict(x_kd), index=kd.index)
        yield f"KB{k}", bien, db_hl, db_kd


def so_sanh_kich_ban(
    huan_luyen: pd.DataFrame, kiem_dinh: pd.DataFrame, pearson: pd.Series,
    *, tham_so_rf: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tra ve bang chi so va bang du bao theo ngay."""
    y_hl, y_kd = huan_luyen[COT_MUC_TIEU], kiem_dinh[COT_MUC_TIEU]
    db = pd.DataFrame({"pm25_thuc_te": y_kd})
    dong = []
    for kb, bien, db_hl, db_kd in _mo_phong_kich_ban(
        huan_luyen, kiem_dinh, pearson, tham_so_rf, tinh_ca_hl=True
    ):
        db[kb] = db_kd
        hl = tinh_chi_so_mo_phong(y_hl, db_hl)
        kd = tinh_chi_so_mo_phong(y_kd, db[kb])
        dong.append({
            "kich_ban": kb, "bien_vua_them": bien,
            "r_pearson": pearson.get(bien, float("nan")),
            "so_ngay_hl": len(y_hl), "rmse_hl": hl["rmse"], "mape_hl": hl["mape"],
            "so_ngay_kd": len(y_kd), "rmse_kd": kd["rmse"], "mape_kd": kd["mape"],
        })

    return pd.DataFrame(dong), db


def kiem_chung_chuoi_thoi_gian(
    du_lieu: pd.DataFrame, so_lat: int = 4, *, tham_so_rf: dict | None = None,
) -> pd.DataFrame:
    """Kiem chung cheo theo thoi gian cho cac kich ban KB0-KB5.
    Tinh lai he so tuong quan Pearson tren tap huan luyen cua moi lat.

    Tham so:
        du_lieu: bang du lieu ngay da sap xep theo thoi gian.
        so_lat: so lan chia du lieu de kiem chung cheo.
        tham_so_rf: cac tham so cua mo hinh Random Forest.

    Tra ve:
        DataFrame chua RMSE va MAPE (%) trung binh cua tung kich ban
        qua cac lan kiem chung.

    Ngoai le:
        ValueError: khi so_lat khong hop le, du lieu khong du de chia
        hoac gia tri PM2.5 thuc te bang 0 khi tinh MAPE.
    """
    dong = []
    for a, b in TimeSeriesSplit(n_splits=so_lat).split(du_lieu):
        hl, kd = du_lieu.iloc[a], du_lieu.iloc[b]
        for kb, _, _, db in _mo_phong_kich_ban(hl, kd, tinh_pearson(hl), tham_so_rf):
            cs = tinh_chi_so_mo_phong(kd[COT_MUC_TIEU], db)
            dong.append({"kich_ban": kb, "rmse_cv": cs["rmse"], "mape_cv": cs["mape"]})
    bang = pd.DataFrame(dong).groupby("kich_ban", as_index=False).mean()
    bang.insert(1, "so_lat", so_lat)
    return bang


def chay_mo_phong_random_forest(
    cfg: CauHinh | None = None, thu_muc_goc: Path = Path(".")
) -> dict[str, object]:
    """Doc cau_hinh.yaml, ghi lai cac bang ket qua sau khi kiem dinh."""
    if cfg is None:
        cfg = CauHinh.tu_tep(thu_muc_goc / "cau_hinh.yaml")
    duong = cfg["duong_dan"]
    pt = cfg["phan_tich"]
    rf = pt.get("random_forest", {})
    tham_so = rf.get("tham_so", {})
    so_lat = int(rf.get("so_lat", 4))
    nam = int(pt.get("nam_kiem_dinh", 2024))
    tep = thu_muc_goc / duong["tep_ngay_sach"]
    dl = chuan_bi_du_lieu_ngay(pd.read_csv(tep), int(pt["so_gio_hop_le_toi_thieu"]))
    hl, kd = chia_tap_theo_nam(dl, nam)

    # Năm kiểm định không tham gia xếp hạng biến hoặc kiểm chứng chéo.
    cv = kiem_chung_chuoi_thoi_gian(hl, so_lat, tham_so_rf=tham_so)
    chon = cv.loc[cv["rmse_cv"].idxmin(), "kich_ban"]
    r = tinh_pearson(hl)
    pearson = pd.DataFrame({
        "bien": r.index, "ten_bien": [NHAN_BIEN[c] for c in r.index],
        "r_pearson": r.values, "tri_tuyet_doi_r": r.abs().values,
    })
    bang, db = so_sanh_kich_ban(hl, kd, r, tham_so_rf=tham_so)
    mac_dinh = Path(duong["thu_muc_ket_qua"]) / "doi_chieu_mo_phong"
    ra = thu_muc_goc / duong.get("thu_muc_mo_phong_rf", mac_dinh)
    ra.mkdir(parents=True, exist_ok=True)
    ngay = db.assign(
        phan_du=db[chon] - db["pm25_thuc_te"]
    )
    for ten, data in {
        "tuong_quan_pearson": pearson, "so_sanh_mo_phong": bang,
        "kiem_chung_chuoi_thoi_gian": cv,
        "mo_phong_theo_ngay": ngay.reset_index(),
    }.items():
        data.to_csv(ra / f"{ten}.csv", index=False, encoding="utf-8-sig")
    return {
        "bang_pearson": pearson, "bang_ket_qua": bang, "mo_phong_kd": db,
        "bang_cv": cv, "kich_ban_chon": chon,
        "du_lieu_hop_le": dl, "so_ngay_hl": len(hl), "so_ngay_kd": len(kd),
        "nam_kiem_dinh": nam,
    }


chay_mo_phong_RF = chay_mo_phong_random_forest
