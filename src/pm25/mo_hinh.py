"""Chuẩn bị dữ liệu theo ngày và định nghĩa các mô hình dự báo PM2.5 cho 3 ngày tiếp theo."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATE = "ngay"
MET = ["temperature", "humidity", "pressure", "wind_speed"]
PM = "pm25_trung_binh"
DAY = pd.Timedelta(days=1)

def cau_hinh_chinh(tep=None):
    """Đọc cấu hình chung từ tệp YAML."""
    import yaml

    if tep is None:
        tep = ROOT.parent.parent / "cau_hinh.yaml"
    return yaml.safe_load(Path(tep).read_text(encoding="utf-8-sig"))


def config(core_config=None):
    """Lấy các tham số dự báo và seed."""
    if core_config is None:
        core_config = cau_hinh_chinh()
    return {**core_config["du_bao"], "seed": core_config["du_an"]["seed"]}


def doc_du_lieu(tep_ngay, nguong_gio):
    """Đọc bảng ngày và đặt PM2.5 thành NaN ở những ngày không đủ giờ đo."""
    b = lich(pd.read_csv(tep_ngay))

    du_gio = b["so_gio_hop_le"] >= nguong_gio
    b[PM] = b[PM].where(du_gio, other=np.nan)

    return b


def lich(df):
    """Sắp xếp bảng theo ngày và bổ sung các ngày khuyết."""
    b = df.copy()

    if b.empty:
        raise ValueError("Bảng ngày không có dữ liệu.")

    b[DATE] = pd.to_datetime(b[DATE], format="%Y-%m-%d", errors="raise")

    so_ngay_bi_lap = b[DATE].duplicated().sum()
    if so_ngay_bi_lap > 0:
        raise ValueError("Có ngày xuất hiện nhiều lần.")

    b = b.set_index(DATE)  # Dung DATE lam nhan cua moi dong
    b = b.sort_index()    
    b = b.asfreq("D")     # Bo sung ngay thieu

    return b

def dac_trung(b, mode):
    """Tạo các biến đầu vào cho ngày t từ dữ liệu có đến hết ngày đó."""
    x = b[MET].copy()
    for col in MET:
        x[col + "_tb3"] = b[col].rolling(3, min_periods=2).mean()
    radians = 2 * np.pi * (b.index.day_of_year - 1) / 365.25
    x["sin_nam"], x["cos_nam"] = np.sin(radians), np.cos(radians)
    if mode == "co_pm":
        for lag in [0, 1, 2, 3, 7]:
            x[f"pm_t_{lag}"] = b[PM].shift(lag)
    return x

def cua_so(b, mode, days):
    """Gom các ngày liên tiếp thành cửa sổ và trả về mảng đầu vào, dấu chọn mẫu, tên đặc trưng."""
    x = dac_trung(b, mode)
    cac_bang = []

    for i in reversed(range(days)):
        bang_tre = x.shift(i)
        cac_bang.append(bang_tre.to_numpy(float))

    array = np.stack(cac_bang, axis=1)

    active = b[MET].notna().any(axis = 1)
    so_ngay_co_du_lieu = active.rolling(days, min_periods=days).sum()
    ok = so_ngay_co_du_lieu == days
    ok &= b[MET].notna().all(axis=1)
    if mode == "co_pm":
        ok &= b[PM].notna()
    return array, ok, list(x.columns)

def chia_ky(b, ok, start, end):
    """Tao ket qua du bao pm2.5 cho 3 ngay tiep theo, va danh dau những mẫu đủ điều kiện dùng trong kỳ [start, end]"""
    pm_sau_1_ngay = b[PM].shift(-1)
    pm_sau_2_ngay = b[PM].shift(-2)
    pm_sau_3_ngay = b[PM].shift(-3)
    y = np.column_stack([pm_sau_1_ngay, pm_sau_2_ngay, pm_sau_3_ngay])
    within = (b.index + DAY >= pd.Timestamp(start)) & (b.index + 3 * DAY <= pd.Timestamp(end))
    mau_hop_le = np.array(ok & within & np.isfinite(y).all(axis=1))
    return mau_hop_le, y

class CNN:
    """Dùng tích chập một chiều theo thời gian để dự báo PM2.5 cho ba ngày tiếp theo."""

    def __init__(self, seed, epochs):
        """Lưu seed và số lượt huấn luyện (epoch) của CNN."""
        self.seed, self.epochs = seed, epochs

    def fit(self, x, y):
        """Huấn luyện CNN bằng Adam để giảm sai số tuyệt đối trung bình trên ba ngày đích."""
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self.net = nn.Sequential(
            nn.Conv1d(x.shape[2], 16, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * (x.shape[1] - 2), 24),
            nn.ReLU(),
            nn.Linear(24, 3),
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=0.003)
        a = torch.tensor(x.transpose(0, 2, 1), dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.float32)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(a)).split(64):
                loss = nn.functional.l1_loss(self.net(a[idx]), t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self
    def predict(self, x):
        """Dùng CNN đã huấn luyện để trả về ba giá trị dự báo cho mỗi mẫu."""
        import torch

        with torch.no_grad():
            return self.net(torch.tensor(x.transpose(0, 2, 1), dtype=torch.float32)).numpy()

class Modele:
    """Quản lý mô hình dự báo và các bước tiền xử lý được học từ tập huấn luyện."""

    def __init__(self, name, pca, c):
        """Lưu tên mô hình, lựa chọn dùng PCA và các tham số huấn luyện."""
        self.name, self.pca, self.c = name, pca, c

    def matrice(self, x, fit=False):
        """Điền giá trị thiếu, chuẩn hóa và áp dụng PCA nếu bật. Khi fit=True, học các phép biến đổi từ x."""
        cnn = self.name == "CNN"
        shape = x.shape
        mat = x.reshape(-1, shape[-1]) if cnn else x.reshape(len(x), -1)
        if fit:
            self.d0 = mat.shape[1]
            steps = [
                ("thieu", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("chuan", StandardScaler()),
            ]
            if self.pca:
                steps.append(("pca", PCA(n_components=self.c["variance"], svd_solver="full")))
            self.pre = Pipeline(steps)
            self.pre.fit(mat)
        z = self.pre.transform(mat)
        self.d1 = z.shape[1]
        return z.reshape(shape[0], shape[1], -1) if cnn else z

    def fit(self, x, y):
        """Học các bước tiền xử lý từ x rồi huấn luyện mô hình đã chọn với nhãn y."""
        z = self.matrice(x, fit=True)
        seed = self.c["seed"]
        tree = {"n_estimators": self.c["trees"], "random_state": seed}
        if self.name == "GB":
            self.model = MultiOutputRegressor(GradientBoostingRegressor(**tree, max_depth=2))
        elif self.name == "RF":
            self.model = RandomForestRegressor(**tree, min_samples_leaf=5, n_jobs=1)
        elif self.name == "MLP":
            self.model = MLPRegressor(
                hidden_layer_sizes=(40, 20),
                solver="adam",
                random_state=seed,
                learning_rate_init=0.005,
                max_iter=self.c["mlp_iter"],
            )
        elif self.name == "CNN":
            self.model = CNN(seed, self.c["epochs"])
        else:
            raise ValueError(f"Tên mô hình không hợp lệ: {self.name}")
        self.model.fit(z, y)
        return self

    def predict(self, x):
        """Áp dụng lại bước tiền xử lý đã học và trả về các dự báo PM2.5 không âm."""
        return np.maximum(self.model.predict(self.matrice(x)), 0)

def du_doan(bundle, b, date):
    """Dùng mô hình đã huấn luyện để dự báo PM2.5 cho 3 ngày sau ngày được chọn."""
    t = pd.Timestamp(date)
    if t not in b.index:
        raise ValueError("Ngày chọn nằm ngoài lịch quan trắc.")
    if t < pd.Timestamp(bundle["train_end"]):
        raise ValueError("Ngày phát dự báo phải từ ngày kết thúc huấn luyện trở đi.")
    x, ok, names = cua_so(b.loc[:t], bundle["mode"], bundle["window"])
    if not ok.iloc[-1]:
        raise ValueError("Cần đủ bốn biến ở ngày phát và khí tượng mỗi ngày trong cửa sổ lịch sử.")
    if names != bundle["features"]:
        raise ValueError("Thứ tự đặc trưng khác với lúc huấn luyện.")
    m = bundle["model"]
    pred = m.predict(x[-1:])[0]
    return [
        {
            "ngay_dich": str((t + h * DAY).date()),
            "chan_troi": h,
            "pm25": float(v),
        }
        for h, v in enumerate(pred, 1)
    ]
