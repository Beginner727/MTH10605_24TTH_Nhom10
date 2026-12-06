"""Cac lop ngoai le tu dinh nghia va lop truu tuong dung chung."""

from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd

class LoiPM25Error(Exception):
    """Ngoai le goc cho toan bo chuong trinh phan tich PM2.5."""


class LoiCauHinhError(LoiPM25Error):
    """Ngoai le phat ra khi tep cau hinh thieu hoac sai gia tri."""


class LoiGoiApiError(LoiPM25Error):
    """Ngoai le phat ra khi qua trinh goi REST API that bai."""


class LoiNapDuLieuError(LoiPM25Error):
    """Ngoai le phat ra khi khong doc duoc tep du lieu dau vao."""


class ThieuCotError(LoiPM25Error):
    """Ngoai le phat ra khi bang du lieu thieu cot bat buoc."""


class DuLieuRongError(LoiPM25Error):
    """Ngoai le phat ra khi bang du lieu dau vao khong co dong nao."""


class CotToanThieuError(LoiPM25Error):
    """Ngoai le phat ra khi mot cot trong yeu toan gia tri thieu."""


class NguonDuLieu(ABC):
    """Lop co so truu tuong cho moi bo nap du lieu."""

    def __init__(self, duong_dan: str | Path) -> None:
        """Khoi tao nguon du lieu voi duong dan tuong ung.

        Tham so:
            duong_dan: duong dan toi tep hoac thu muc du lieu.

        Tra ve:
            None.

        Ngoai le:
            LoiNapDuLieuError: khi duong_dan rong.
        """
        if not str(duong_dan).strip():
            raise LoiNapDuLieuError("Duong dan nguon du lieu khong duoc rong.")
        self._duong_dan = Path(duong_dan)

    @property
    def duong_dan(self) -> Path:
        """Tra ve doi tuong Path cua nguon du lieu.

        Tham so:
            Khong co.

        Tra ve:
            Duong dan kieu Path.

        Ngoai le:
            Khong phat sinh ngoai le.
        """
        return self._duong_dan

    def __repr__(self) -> str:
        """Bieu dien chuoi mo ta doi tuong nguon du lieu."""
        return f"{self.__class__.__name__}(duong_dan='{self._duong_dan.as_posix()}')"

    @abstractmethod
    def doc(self) -> pd.DataFrame:
        """Doc du lieu tu nguon va tra ve bang pandas DataFrame.

        Tham so:
            Khong co.

        Tra ve:
            Bang du lieu tho dang DataFrame.

        Ngoai le:
            LoiNapDuLieuError: khi tep khong ton tai hoac sai dinh dang.
        """