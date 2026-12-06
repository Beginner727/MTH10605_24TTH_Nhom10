"""Doc va kiem tra hop le cho tep cau_hinh.yaml."""

from pathlib import Path
from typing import Any
import yaml

from .lop_co_so import LoiCauHinhError


class CauHinh:
    """Quan ly toan bo tham so doc tu tep YAML."""

    KHOA_BAT_BUOC = (
        "du_an",
        "duong_dan",
        "openaq",
        "waqi",
        "lam_sach",
        "phan_tich",
        "bieu_do",
    )

    def __init__(self, du_lieu: dict[str, Any], nguon: Path | None = None) -> None:
        """Khoi tao doi tuong cau hinh va kiem tra cac muc bat buoc.

        Tham so:
            du_lieu: tu dien tham so da doc tu YAML.
            nguon: duong dan tep cau hinh neu co.

        Tra ve:
            None.

        Ngoai le:
            LoiCauHinhError: khi du_lieu khong phai dict hoac thieu khoa.
        """
        if not isinstance(du_lieu, dict):
            raise LoiCauHinhError("Noi dung cau hinh phai la mot tu dien YAML.")
        for khoa in self.KHOA_BAT_BUOC:
            if khoa not in du_lieu:
                raise LoiCauHinhError(f"Tep cau hinh thieu muc bat buoc: '{khoa}'.")
        self._du_lieu = du_lieu
        self._nguon = nguon

    @classmethod
    def tu_tep(cls, duong_dan: str | Path = "cau_hinh.yaml") -> "CauHinh":
        """Tao doi tuong CauHinh tu duong dan tep YAML.

        Tham so:
            duong_dan: duong dan tuong doi toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong CauHinh da kiem tra hop le.

        Ngoai le:
            LoiCauHinhError: khi tep khong ton tai hoac loi cu phap YAML.
        """
        tep = Path(duong_dan)
        if not tep.is_file():
            raise LoiCauHinhError(f"Khong tim thay tep cau hinh: '{tep}'.")
        try:
            noi_dung = yaml.safe_load(tep.read_text(encoding="utf-8"))
        except yaml.YAMLError as loi:
            raise LoiCauHinhError(f"Loi cu phap YAML trong '{tep}': {loi}") from loi
        return cls(noi_dung, nguon=tep)

    @property
    def seed(self) -> int:
        """Tra ve gia tri seed co dinh cua du an.

        Tham so:
            Khong co.

        Tra ve:
            So nguyen seed.

        Ngoai le:
            LoiCauHinhError: khi seed khong hop le.
        """
        try:
            return int(self._du_lieu["du_an"]["seed"])
        except (KeyError, TypeError, ValueError) as loi:
            raise LoiCauHinhError("Truong 'du_an.seed' phai la so nguyen.") from loi

    def __getitem__(self, khoa: str) -> Any:
        """Truy cap nhanh mot nhanh cau hinh theo ten khoa."""
        if khoa not in self._du_lieu:
            raise LoiCauHinhError(f"Khong co khoa cau hinh: '{khoa}'.")
        return self._du_lieu[khoa]

    def __repr__(self) -> str:
        """Bieu dien ngan gon doi tuong CauHinh."""
        ten = self._nguon.as_posix() if self._nguon else "bo_nho"
        return f"CauHinh(nguon='{ten}', seed={self.seed})"