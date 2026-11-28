# -*- coding: utf-8 -*-
"""
simulation.py - Lõi ABM + OOP: Cạnh tranh phí giao dịch & thời gian xác nhận trên mạng Bitcoin.

Bám sát đặc tả ODD trong tài liệu (Chương 2):
  * Bước thời gian Δt = 1 phút, T = 1.440 tick; mỗi tick chạy 4 pha:
      Pha 1 - sinh giao dịch (Poisson) và đặt phí ban đầu
      Pha 2 - hành vi tự điều chỉnh (hết hạn + RBF: 3 điều kiện, F_mới = min(B, ceil(γ·F)))
      Pha 3 - tạo khối (P = 1 - e^{-μΔt}) và Miner chọn giao dịch tham lam theo feerate
      Pha 4 - thu thập dữ liệu
  * λ_tx = ρ · λ_b,obs · C / E[v];  C = 1.000.000 vB;  γ = 1,25;  d_i = 2 khối.
  * Tối ưu hóa: Mempool lưu dạng mảng NumPy (struct-of-arrays), Miner dùng chọn top-K
    bằng np.partition (có fallback chính xác), kết quả tổng hợp bằng Pandas.

Các lớp chính: UserAgent, MinerAgent, Mempool, BitcoinSimulator.
Chạy đa nền tảng (Windows/macOS/Linux), không dùng đa tiến trình.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# HẰNG SỐ (theo Bảng 2.4a và mục 2.2.2)
# ----------------------------------------------------------------------------
BLOCK_CAPACITY_VB = 1_000_000
BLOCK_INTERVAL_MIN = 10.0
MU_BLOCK = 1.0 / BLOCK_INTERVAL_MIN                  # 0,1 khối/phút
P_BLOCK_PER_MIN = 1.0 - math.exp(-MU_BLOCK * 1.0)    # ≈ 0,09516
TICKS_PER_RUN = 1440
GAMMA_DEFAULT = 1.25
RBF_THRESHOLD_FRACTION = 0.5                         # d_i / 2
MIN_RELAY_FEERATE = 1.0                              # sat/vB (khi Mempool rỗng)
FULL_BLOCK_THRESHOLD = 0.99                          # tiêu chí "khối đầy"
_EPS = 1e-9                                          # chống sai số dấu phẩy động khi ceil

STATUS_MEMPOOL, STATUS_CONFIRMED, STATUS_EXPIRED, STATUS_PENDING = 0, 1, 2, 3
STATUS_NAMES = ("MEMPOOL", "CONFIRMED", "EXPIRED", "PENDING")
STRATEGY_STATIC, STRATEGY_RBF = 0, 1
STRATEGY_NAMES = ("STATIC", "RBF")
URGENT, MEDIUM, LOW, UNIFORM = 0, 1, 2, 3
URGENCY_NAMES = ("URGENT", "MEDIUM", "LOW", "UNIFORM")

# Mục 2.2.4 - Pha 1: ba nhóm khẩn cấp
URGENCY_SHARES = (0.20, 0.50, 0.30)
URGENCY_DEADLINE_MIN = (20, 60, 240)
URGENCY_CAP_RANGE = ((50.0, 100.0), (20.0, 50.0), (5.0, 20.0))   # sat/vB

POPULATION_MODES = ("experiment", "urgency")


# ----------------------------------------------------------------------------
# CÔNG THỨC THUẦN (dùng chung cho UserAgent và mô phỏng vector hóa)
# ----------------------------------------------------------------------------
def ceil_sat(x):
    """⌈x⌉ có chống sai số dấu phẩy động (vd 1,1×2000 = 2200,0000000000005 -> 2200)."""
    return np.ceil(np.asarray(x, dtype=np.float64) - _EPS)


def initial_total_fee(size, feerate, budget):
    """F_{i,0} = min(B_i, ⌈v_i × f_0⌉)   (mục 2.4.3a). Nhận số vô hướng hoặc mảng."""
    raw = ceil_sat(np.asarray(size, dtype=np.float64) * np.asarray(feerate, dtype=np.float64))
    out = np.minimum(raw, np.asarray(budget, dtype=np.float64)).astype(np.int64)
    return int(out) if out.ndim == 0 else out


def rbf_next_fee(fee, budget, gamma=GAMMA_DEFAULT):
    """F_mới = min(B_i, ⌈γ × F_i⌉)   (mục 2.2.4 - Pha 2 và 2.4.3b)."""
    raw = ceil_sat(np.asarray(fee, dtype=np.float64) * gamma)
    out = np.minimum(raw, np.asarray(budget, dtype=np.float64)).astype(np.int64)
    return int(out) if out.ndim == 0 else out


def block_probability(mu_block: float = MU_BLOCK, dt: float = 1.0) -> float:
    """P(Block_t = 1) = 1 - exp(-μ_block · Δt)   (≈ 0,09516)."""
    return 1.0 - math.exp(-mu_block * dt)


def tx_arrival_rate(rho: float, block_rate_obs: float, capacity_vb: float, mean_size_vb: float) -> float:
    """λ_tx = ρ · λ_b,obs · C / E[v]   (giao dịch/phút, mục 2.4.3a)."""
    return rho * block_rate_obs * capacity_vb / mean_size_vb


def feerate_cap(budget_sat, size_vb):
    """f_cap = B / s   (sat/vB)."""
    return np.asarray(budget_sat, dtype=np.float64) / np.asarray(size_vb, dtype=np.float64)


# ----------------------------------------------------------------------------
# CẤU HÌNH
# ----------------------------------------------------------------------------
@dataclass
class SimConfig:
    """Toàn bộ tham số của một lượt chạy (có thể xuất ra JSON)."""
    seed: int = 42
    ticks: int = TICKS_PER_RUN
    load_rho: float = 1.5
    block_capacity_vb: int = BLOCK_CAPACITY_VB
    mean_block_interval_min: float = BLOCK_INTERVAL_MIN
    gamma: float = GAMMA_DEFAULT
    rbf_threshold_fraction: float = RBF_THRESHOLD_FRACTION
    rbf_ratio: float = 0.0
    population_mode: str = "experiment"          # "experiment" (Bảng 2.4c) | "urgency" (mục 2.2.4)
    initial_feerates: Tuple[float, ...] = (10.0,)
    initial_feerate_shares: Optional[Tuple[float, ...]] = None
    tx_sizes: Tuple[int, ...] = (200,)
    tx_size_shares: Optional[Tuple[float, ...]] = None
    budget_sat: int = 8_000
    deadline_blocks: int = 2
    expire_after_deadline: bool = False          # False: theo 2.4.3d (quá hạn vẫn nằm trong Mempool)
    full_block_threshold: float = FULL_BLOCK_THRESHOLD
    block_schedule: Optional[Tuple[int, ...]] = None   # lịch khối quan sát K_t (None = chế độ Poisson)

    # ---- tiện ích ----
    def validate(self) -> "SimConfig":
        if self.ticks < 1:
            raise ValueError("ticks phải >= 1")
        if self.load_rho <= 0:
            raise ValueError("Tải ρ phải > 0")
        if not 0.0 <= self.rbf_ratio <= 1.0:
            raise ValueError("rbf_ratio phải nằm trong [0, 1]")
        if self.gamma < 1.0:
            raise ValueError("γ phải >= 1")
        if self.population_mode not in POPULATION_MODES:
            raise ValueError(f"population_mode phải thuộc {POPULATION_MODES}")
        if self.deadline_blocks < 1:
            raise ValueError("deadline_blocks phải >= 1")
        if self.budget_sat < 1:
            raise ValueError("budget_sat phải >= 1")
        if len(self.tx_sizes) == 0 or min(self.tx_sizes) <= 0:
            raise ValueError("tx_sizes phải dương")
        if self.block_capacity_vb < max(self.tx_sizes):
            raise ValueError("Dung lượng khối phải >= kích thước giao dịch lớn nhất")
        for name in ("initial_feerate_shares", "tx_size_shares"):
            sh = getattr(self, name)
            base = self.initial_feerates if name == "initial_feerate_shares" else self.tx_sizes
            if sh is not None and len(sh) != len(base):
                raise ValueError(f"{name} phải cùng độ dài với danh sách nhóm tương ứng")
        if self.block_schedule is not None:
            if len(self.block_schedule) != self.ticks:
                raise ValueError("block_schedule phải có độ dài bằng ticks")
            if sum(self.block_schedule) < 1:
                raise ValueError("Cửa sổ lịch khối phải có ít nhất một khối")
        return self

    @staticmethod
    def _norm(shares: Optional[Sequence[float]], k: int) -> np.ndarray:
        if shares is None:
            return np.full(k, 1.0 / k)
        a = np.asarray(shares, dtype=np.float64)
        if (a < 0).any() or a.sum() <= 0:
            raise ValueError("Tỷ trọng nhóm phải không âm và có tổng > 0")
        return a / a.sum()

    def fee_shares(self) -> np.ndarray:
        return self._norm(self.initial_feerate_shares, len(self.initial_feerates))

    def size_shares(self) -> np.ndarray:
        return self._norm(self.tx_size_shares, len(self.tx_sizes))

    def mean_size(self) -> float:
        """E[v] - kích thước ảo kỳ vọng của giao dịch đến."""
        return float(np.dot(self.size_shares(), np.asarray(self.tx_sizes, dtype=np.float64)))

    def observed_block_rate(self) -> float:
        """λ_b,obs: N_b/T khi có lịch khối; ngược lại 1/(khoảng cách khối trung bình) = 0,1."""
        if self.block_schedule is not None:
            return float(sum(self.block_schedule)) / self.ticks
        return 1.0 / self.mean_block_interval_min

    def lambda_tx(self) -> float:
        return tx_arrival_rate(self.load_rho, self.observed_block_rate(),
                               self.block_capacity_vb, self.mean_size())

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kw)

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {}
        for k, v in d.items():
            if k in names:
                kw[k] = tuple(v) if isinstance(v, list) else v
        return cls(**kw)


# ----------------------------------------------------------------------------
# USER AGENT - bản tham chiếu vô hướng của hành vi người dùng
# ----------------------------------------------------------------------------
@dataclass
class UserAgent:
    """Một yêu cầu gửi giao dịch (mục 2.2.2a). Quy tắc dùng chung công thức thuần ở trên
    nên khớp tuyệt đối với bản vector hóa trong Mempool/BitcoinSimulator."""
    id: int
    tx_size: int
    budget: int
    fee_total: int
    deadline_blocks: int = 2
    strategy: str = "STATIC"
    urgency_level: str = "UNIFORM"
    creation_time: int = 0
    submit_blocks: int = 0
    gamma: float = GAMMA_DEFAULT
    status: str = "PENDING"
    confirmation_time: Optional[int] = None
    confirm_blocks: Optional[int] = None
    rbf_count: int = 0
    initial_fee: int = field(default=0)

    def __post_init__(self):
        if not self.initial_fee:
            self.initial_fee = int(self.fee_total)

    @classmethod
    def create(cls, id: int, tx_size: int, initial_feerate: float, budget: int, **kw) -> "UserAgent":
        """Tạo agent với F_0 = min(B, ⌈v·f0⌉)."""
        f0 = initial_total_fee(tx_size, initial_feerate, budget)
        return cls(id=id, tx_size=tx_size, budget=budget, fee_total=f0, **kw)

    # --- biến dẫn xuất ---
    @property
    def fee_rate(self) -> float:
        """f_i = F_i / s_i (sat/vB)."""
        return self.fee_total / self.tx_size

    @property
    def fee_cap(self) -> float:
        """f_cap,i = B_i / s_i (sat/vB)."""
        return self.budget / self.tx_size

    # --- hành vi ---
    def submit(self, minute: int, blocks_total: int) -> None:
        self.status = "MEMPOOL"
        self.creation_time = minute
        self.submit_blocks = blocks_total

    def blocks_waited(self, blocks_total: int) -> int:
        return blocks_total - self.submit_blocks

    def is_expired(self, blocks_total: int) -> bool:
        """N_blocks_waited > d_i."""
        return self.status == "MEMPOOL" and self.blocks_waited(blocks_total) > self.deadline_blocks

    def rbf_eligible(self, blocks_total: int, in_predicted_set: bool,
                     threshold_fraction: float = RBF_THRESHOLD_FRACTION) -> bool:
        """Ba điều kiện RBF: (1) đã chờ >= d/2 khối, (2) không thuộc tập dự kiến vào khối,
        (3) F < B. Chỉ tác nhân chiến lược RBF đang ở MEMPOOL."""
        return (self.strategy == "RBF" and self.status == "MEMPOOL"
                and self.blocks_waited(blocks_total) >= self.deadline_blocks * threshold_fraction
                and (not in_predicted_set)
                and self.fee_total < self.budget)

    def next_fee(self) -> int:
        return rbf_next_fee(self.fee_total, self.budget, self.gamma)

    def try_bump(self, blocks_total: int, in_predicted_set: bool,
                 threshold_fraction: float = RBF_THRESHOLD_FRACTION) -> bool:
        """Tăng phí nếu đủ điều kiện và F_mới > F. Trả về True nếu đã tăng."""
        if not self.rbf_eligible(blocks_total, in_predicted_set, threshold_fraction):
            return False
        new_fee = self.next_fee()
        if new_fee > self.fee_total:
            self.fee_total = new_fee
            self.rbf_count += 1
            return True
        return False

    def confirm(self, minute_end: int, blocks_total_after: int) -> None:
        self.status = "CONFIRMED"
        self.confirmation_time = minute_end
        self.confirm_blocks = blocks_total_after - self.submit_blocks

    def confirmed_on_time(self) -> bool:
        """N_blocks,i(c_i) <= d_i."""
        return self.status == "CONFIRMED" and self.confirm_blocks is not None \
            and self.confirm_blocks <= self.deadline_blocks


# ----------------------------------------------------------------------------
# THUẬT TOÁN THAM LAM CỦA MINER
# ----------------------------------------------------------------------------
def _first_fit(s: np.ndarray, start: int, remaining: int, chunk: int = 4096) -> int:
    n = s.shape[0]
    while start < n:
        end = min(n, start + chunk)
        m = s[start:end] <= remaining
        if m.any():
            return start + int(m.argmax())
        start = end
    return -1


def _greedy_fill(order: np.ndarray, s: np.ndarray, capacity: int, min_size: int):
    """Duyệt theo thứ tự ưu tiên; chọn nếu vừa chỗ, nếu thiếu chỗ thì bỏ qua và xét tiếp."""
    n = s.shape[0]
    cum = np.cumsum(s, dtype=np.int64)
    k = int(np.searchsorted(cum, capacity, side="right"))
    remaining = int(capacity - (int(cum[k - 1]) if k > 0 else 0))
    picked = [order[:k]]
    if k < n:
        start = k + 1                       # s[k] không vừa chỗ -> bỏ qua
        extra = []
        while remaining >= min_size and start < n:
            j = _first_fit(s, start, remaining)
            if j < 0:
                break
            extra.append(order[j])
            remaining -= int(s[j])
            start = j + 1
        if extra:
            picked.append(np.asarray(extra, dtype=order.dtype))
    return np.concatenate(picked), remaining


def _top_positions(fee_rate: np.ndarray, k: int) -> np.ndarray:
    """k vị trí có feerate cao nhất, xếp theo (feerate giảm dần, vị trí tăng dần)."""
    n = fee_rate.shape[0]
    kth = np.partition(fee_rate, n - k)[n - k]
    gt = np.flatnonzero(fee_rate > kth)
    eq = np.flatnonzero(fee_rate == kth)[: k - gt.size]
    cand = np.sort(np.concatenate([gt, eq]))
    return cand[np.argsort(-fee_rate[cand], kind="stable")]


def greedy_select(fee_rate: np.ndarray, size: np.ndarray, capacity: int,
                  submit_min: Optional[np.ndarray] = None,
                  ids: Optional[np.ndarray] = None) -> np.ndarray:
    """Chọn giao dịch vào khối (mục 2.4.3c): xếp theo feerate giảm dần; hòa phí -> mốc gửi
    đầu sớm hơn -> mã tăng dần; chọn nếu vừa dung lượng còn lại, nếu không thì bỏ qua.

    Trả về mảng vị trí (chỉ số vào các mảng đầu vào) theo thứ tự ưu tiên.
    Khi submit_min và ids đều None, hàm giả định mảng đã xếp theo (mốc gửi, mã) tăng dần
    (đúng với Mempool) nên dùng sắp xếp ổn định / chọn top-K nhanh; kết quả vẫn chính xác.
    """
    n = fee_rate.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    size = np.asarray(size)
    general = submit_min is not None or ids is not None

    def full_order() -> np.ndarray:
        if general:
            sm = np.zeros(n) if submit_min is None else np.asarray(submit_min)
            ii = np.arange(n) if ids is None else np.asarray(ids)
            return np.lexsort((ii, sm, -fee_rate))
        return np.argsort(-fee_rate, kind="stable")

    min_size = int(size.min())
    if int(size.sum(dtype=np.int64)) <= capacity:        # tất cả đều vừa
        return full_order()
    k = -(-capacity // min_size) + 1
    if general or n <= k:
        order = full_order()
        sel, _ = _greedy_fill(order, size[order], capacity, min_size)
        return sel
    cand = _top_positions(fee_rate, k)
    sel, remaining = _greedy_fill(cand, size[cand], capacity, min_size)
    if remaining >= min_size:                            # có thể còn giao dịch nhỏ hơn ở xa hơn
        order = full_order()
        sel, _ = _greedy_fill(order, size[order], capacity, min_size)
    return sel


# ----------------------------------------------------------------------------
# MEMPOOL
# ----------------------------------------------------------------------------
class Mempool:
    """Hàng đợi giao dịch chưa xác nhận, lưu dạng mảng NumPy theo thứ tự (mốc gửi, mã) tăng dần.
    Mỗi yêu cầu chỉ có MỘT phiên bản đang chờ; RBF thay thế phiên bản cũ tại chỗ."""

    COLUMNS: Tuple[Tuple[str, type], ...] = (
        ("id", np.int64), ("urgency", np.int8), ("size_group", np.int8), ("fee_group", np.int8),
        ("strategy", np.int8), ("size", np.int32), ("budget", np.int64), ("deadline", np.int32),
        ("submit_min", np.int32), ("submit_blocks", np.int32), ("initial_fee", np.int64),
        ("fee", np.int64), ("fee_rate", np.float64), ("rbf_count", np.int32),
    )
    EXTRA: Tuple[Tuple[str, type], ...] = (
        ("status", np.int8), ("confirm_min", np.int32), ("confirm_blocks", np.int32),
        ("confirm_height", np.int32),
    )

    def __init__(self, capacity_hint: int = 4096):
        self._cap = max(16, int(capacity_hint))
        self._n = 0
        self._vb = 0
        self._cols: Dict[str, np.ndarray] = {nm: np.empty(self._cap, dtype=dt) for nm, dt in self.COLUMNS}
        self._archive: List[Dict[str, np.ndarray]] = []

    # --- truy cập ---
    def __len__(self) -> int:
        return self._n

    @property
    def total_vb(self) -> int:
        """M_size(t): tổng vB các giao dịch đang chờ."""
        return self._vb

    def col(self, name: str) -> np.ndarray:
        return self._cols[name][: self._n]

    def percentiles(self, qs: Sequence[float]) -> Optional[np.ndarray]:
        if self._n == 0:
            return None
        return np.percentile(self.col("fee_rate"), qs)

    # --- thêm / sửa ---
    def _ensure(self, extra: int) -> None:
        need = self._n + extra
        if need <= self._cap:
            return
        newcap = max(self._cap * 2, need)
        for nm, dt in self.COLUMNS:
            arr = np.empty(newcap, dtype=dt)
            arr[: self._n] = self._cols[nm][: self._n]
            self._cols[nm] = arr
        self._cap = newcap

    def add(self, batch: Dict[str, np.ndarray]) -> None:
        """Thêm lô giao dịch mới (phải có mã lớn hơn mọi mã hiện có)."""
        m = int(len(batch["id"]))
        if m == 0:
            return
        self._ensure(m)
        sl = slice(self._n, self._n + m)
        for nm, _ in self.COLUMNS:
            if nm == "fee_rate":
                continue
            self._cols[nm][sl] = batch[nm]
        self._cols["fee_rate"][sl] = self._cols["fee"][sl] / self._cols["size"][sl]
        self._n += m
        self._vb += int(np.asarray(batch["size"], dtype=np.int64).sum())

    def rbf_candidates(self, blocks_now: int, threshold_fraction: float = RBF_THRESHOLD_FRACTION) -> np.ndarray:
        """Ứng viên RBF: chiến lược RBF, đã chờ >= d/2 khối (ĐK1) và F < B (ĐK3)."""
        if self._n == 0:
            return np.empty(0, dtype=np.int64)
        m = (self.col("strategy") == STRATEGY_RBF) & (self.col("fee") < self.col("budget"))
        if not m.any():
            return np.empty(0, dtype=np.int64)
        waited = blocks_now - self.col("submit_blocks")
        m &= waited >= self.col("deadline") * threshold_fraction
        return np.flatnonzero(m)

    def bump(self, positions: np.ndarray, new_fee: np.ndarray) -> None:
        """Áp dụng đồng thời các đề xuất RBF (thay thế phiên bản đang chờ)."""
        if len(positions) == 0:
            return
        self._cols["fee"][positions] = new_fee
        self._cols["fee_rate"][positions] = new_fee / self._cols["size"][positions]
        self._cols["rbf_count"][positions] += 1

    # --- rời khỏi Mempool ---
    def _remove(self, positions: np.ndarray, status: int, minute_end: int,
                blocks_after: int, height: int) -> None:
        positions = np.asarray(positions, dtype=np.int64)
        if positions.size == 0:
            return
        rec = {nm: self._cols[nm][: self._n][positions].copy() for nm, _ in self.COLUMNS}
        k = positions.size
        rec["status"] = np.full(k, status, dtype=np.int8)
        rec["confirm_min"] = np.full(k, minute_end if status == STATUS_CONFIRMED else -1, dtype=np.int32)
        rec["confirm_blocks"] = (np.int32(blocks_after) - rec["submit_blocks"]).astype(np.int32) \
            if status == STATUS_CONFIRMED else np.full(k, -1, dtype=np.int32)
        rec["confirm_height"] = np.full(k, height if status == STATUS_CONFIRMED else -1, dtype=np.int32)
        self._archive.append(rec)
        keep = np.ones(self._n, dtype=bool)
        keep[positions] = False
        m = int(keep.sum())
        self._vb -= int(rec["size"].astype(np.int64).sum())
        for nm, _ in self.COLUMNS:
            arr = self._cols[nm]
            arr[:m] = arr[: self._n][keep]
        self._n = m

    def confirm(self, positions: np.ndarray, minute_end: int, blocks_after: int, height: int) -> None:
        self._remove(positions, STATUS_CONFIRMED, minute_end, blocks_after, height)

    def expire(self, positions: np.ndarray, minute_end: int, blocks_now: int) -> None:
        self._remove(positions, STATUS_EXPIRED, minute_end, blocks_now, -1)

    # --- xuất ---
    def finalize(self) -> Dict[str, np.ndarray]:
        """Gộp bản ghi đã rời Mempool và phần còn lại (MEMPOOL), sắp theo mã."""
        n = self._n
        rest = {nm: self._cols[nm][:n].copy() for nm, _ in self.COLUMNS}
        rest["status"] = np.full(n, STATUS_MEMPOOL, dtype=np.int8)
        rest["confirm_min"] = np.full(n, -1, dtype=np.int32)
        rest["confirm_blocks"] = np.full(n, -1, dtype=np.int32)
        rest["confirm_height"] = np.full(n, -1, dtype=np.int32)
        parts = self._archive + [rest]
        names = [nm for nm, _ in self.COLUMNS] + [nm for nm, _ in self.EXTRA]
        out = {nm: np.concatenate([p[nm] for p in parts]) for nm in names}
        order = np.argsort(out["id"], kind="stable")
        return {nm: a[order] for nm, a in out.items()}

    def to_agents(self, limit: int = 100) -> List[UserAgent]:
        """Chuyển tối đa `limit` giao dịch đang chờ thành UserAgent (phục vụ kiểm tra/gỡ lỗi)."""
        out = []
        for i in range(min(limit, self._n)):
            out.append(UserAgent(
                id=int(self._cols["id"][i]), tx_size=int(self._cols["size"][i]),
                budget=int(self._cols["budget"][i]), fee_total=int(self._cols["fee"][i]),
                deadline_blocks=int(self._cols["deadline"][i]),
                strategy=STRATEGY_NAMES[int(self._cols["strategy"][i])],
                urgency_level=URGENCY_NAMES[int(self._cols["urgency"][i])],
                creation_time=int(self._cols["submit_min"][i]),
                submit_blocks=int(self._cols["submit_blocks"][i]), status="MEMPOOL",
                rbf_count=int(self._cols["rbf_count"][i]),
                initial_fee=int(self._cols["initial_fee"][i])))
        return out


# ----------------------------------------------------------------------------
# MINER AGENT
# ----------------------------------------------------------------------------
@dataclass
class BlockRecord:
    height: int
    minute: int
    n_tx: int
    used_vb: int
    fill_ratio: float
    cutoff: float            # f_cutoff (NaN nếu khối rỗng)
    revenue_sat: int         # Rev_k = Σ f_i·s_i
    is_full: bool
    n_on_time: int
    mempool_vb_after: int
    mempool_n_after: int


class MinerAgent:
    """Thợ đào đại diện: tối đa hóa doanh thu phí bằng thuật toán tham lam theo feerate."""

    def __init__(self, capacity_vb: int = BLOCK_CAPACITY_VB,
                 full_threshold: float = FULL_BLOCK_THRESHOLD):
        self.capacity = int(capacity_vb)
        self.full_threshold = float(full_threshold)

    def select(self, mempool: Mempool) -> np.ndarray:
        """Vị trí các giao dịch được chọn vào một khối (cũng dùng làm 'khối giả định' cho RBF)."""
        return greedy_select(mempool.col("fee_rate"), mempool.col("size"), self.capacity)

    def mine_block(self, mempool: Mempool, minute: int, height: int, blocks_total_after: int) -> BlockRecord:
        pos = self.select(mempool)
        if pos.size:
            sizes = mempool.col("size")[pos].astype(np.int64)
            fees = mempool.col("fee")[pos]
            used = int(sizes.sum())
            revenue = int(fees.sum())
            cutoff = float(mempool.col("fee_rate")[pos].min())
            waited = blocks_total_after - mempool.col("submit_blocks")[pos]
            on_time = int((waited <= mempool.col("deadline")[pos]).sum())
        else:
            used, revenue, cutoff, on_time = 0, 0, float("nan"), 0
        mempool.confirm(pos, minute + 1, blocks_total_after, height)
        fill = used / self.capacity
        return BlockRecord(height=height, minute=minute, n_tx=int(pos.size), used_vb=used,
                           fill_ratio=fill, cutoff=cutoff, revenue_sat=revenue,
                           is_full=fill >= self.full_threshold, n_on_time=on_time,
                           mempool_vb_after=mempool.total_vb, mempool_n_after=len(mempool))


# ----------------------------------------------------------------------------
# KẾT QUẢ
# ----------------------------------------------------------------------------
@dataclass
class SimResult:
    config: SimConfig
    tx: Dict[str, np.ndarray]
    ticks: pd.DataFrame
    blocks: pd.DataFrame
    blocks_total: int
    lambda_tx: float
    runtime_sec: float

    def transactions_frame(self, max_rows: Optional[int] = None, seed: int = 0) -> pd.DataFrame:
        """DataFrame chi tiết theo giao dịch (tùy chọn lấy mẫu ngẫu nhiên max_rows dòng)."""
        t = self.tx
        n = len(t["id"])
        idx = np.arange(n)
        if max_rows is not None and n > max_rows:
            idx = np.sort(np.random.default_rng(seed).choice(n, size=max_rows, replace=False))
        conf = t["status"][idx] == STATUS_CONFIRMED
        df = pd.DataFrame({
            "id": t["id"][idx],
            "urgency_level": np.array(URGENCY_NAMES)[t["urgency"][idx]],
            "strategy": np.array(STRATEGY_NAMES)[t["strategy"][idx]],
            "tx_size_vb": t["size"][idx],
            "budget_sat": t["budget"][idx],
            "fee_cap_sat_per_vb": t["budget"][idx] / t["size"][idx],
            "deadline_blocks": t["deadline"][idx],
            "creation_time_min": t["submit_min"][idx],
            "initial_fee_sat": t["initial_fee"][idx],
            "initial_feerate_sat_per_vb": t["initial_fee"][idx] / t["size"][idx],
            "final_fee_sat": t["fee"][idx],
            "final_feerate_sat_per_vb": t["fee"][idx] / t["size"][idx],
            "rbf_count": t["rbf_count"][idx],
            "status": np.array(STATUS_NAMES)[t["status"][idx]],
            "confirmation_time_min": np.where(conf, t["confirm_min"][idx], np.nan),
            "wait_min": np.where(conf, t["confirm_min"][idx] - t["submit_min"][idx], np.nan),
            "confirm_blocks": np.where(conf, t["confirm_blocks"][idx], np.nan),
        })
        df["on_time"] = conf & (t["confirm_blocks"][idx] <= t["deadline"][idx])
        return df


# ----------------------------------------------------------------------------
# BITCOIN SIMULATOR (Environment)
# ----------------------------------------------------------------------------
class BitcoinSimulator:
    """Environment: điều phối 4 pha mỗi tick (Δt = 1 phút)."""

    def __init__(self, config: SimConfig):
        self.cfg = config.validate()
        ss = np.random.SeedSequence(self.cfg.seed)
        s_arr, s_blk, s_asg = ss.spawn(3)         # 3 dòng ngẫu nhiên độc lập -> CRN giữa các kịch bản
        self.rng_arrivals = np.random.default_rng(s_arr)
        self.rng_blocks = np.random.default_rng(s_blk)
        self.rng_assign = np.random.default_rng(s_asg)
        T = self.cfg.ticks
        self.lambda_tx = self.cfg.lambda_tx()
        self.arrival_counts = self.rng_arrivals.poisson(self.lambda_tx, size=T)
        if self.cfg.block_schedule is not None:
            self.block_schedule = np.asarray(self.cfg.block_schedule, dtype=np.int64)
        else:
            p = block_probability(1.0 / self.cfg.mean_block_interval_min, 1.0)
            self.block_schedule = (self.rng_blocks.random(T) < p).astype(np.int64)
        self.mempool = Mempool(capacity_hint=max(4096, int(self.lambda_tx * 40)))
        self.miner = MinerAgent(self.cfg.block_capacity_vb, self.cfg.full_block_threshold)
        self.blocks_total = 0
        self._next_id = 0
        self._block_records: List[BlockRecord] = []
        z = lambda dt: np.zeros(T, dtype=dt)
        self.rec = dict(arrivals=z(np.int64), mempool_vb=z(np.int64), mempool_n=z(np.int64),
                        blocks=z(np.int64), cutoff=np.full(T, np.nan), revenue=z(np.int64),
                        on_time=z(np.int64), expired=z(np.int64), bumps=z(np.int64))
        self._fee_cdf = np.cumsum(self.cfg.fee_shares())
        self._size_cdf = np.cumsum(self.cfg.size_shares())
        self._urg_cdf = np.cumsum(np.asarray(URGENCY_SHARES))
        self._fees_arr = np.asarray(self.cfg.initial_feerates, dtype=np.float64)
        self._sizes_arr = np.asarray(self.cfg.tx_sizes, dtype=np.int64)

    # ---------------- Pha 1 ----------------
    def _spawn(self, t: int) -> int:
        n = int(self.arrival_counts[t])
        if n == 0:
            return 0
        cfg, rng = self.cfg, self.rng_assign
        u_strat, u_size, u_fee, u_urg, u_cap = (rng.random(n) for _ in range(5))   # luôn rút đủ 5 dòng (CRN)
        strategy = (u_strat < cfg.rbf_ratio).astype(np.int8)
        size_group = np.minimum(np.searchsorted(self._size_cdf, u_size, side="right"),
                                len(self._sizes_arr) - 1).astype(np.int8)
        size = self._sizes_arr[size_group]
        if cfg.population_mode == "experiment":
            fee_group = np.minimum(np.searchsorted(self._fee_cdf, u_fee, side="right"),
                                   len(self._fees_arr) - 1).astype(np.int8)
            f0 = self._fees_arr[fee_group]
            budget = np.full(n, cfg.budget_sat, dtype=np.int64)
            deadline = np.full(n, cfg.deadline_blocks, dtype=np.int32)
            urgency = np.full(n, UNIFORM, dtype=np.int8)
        else:  # "urgency": mục 2.2.4 - URGENT 20% / MEDIUM 50% / LOW 30%
            urgency = np.minimum(np.searchsorted(self._urg_cdf, u_urg, side="right"), 2).astype(np.int8)
            fee_group = np.zeros(n, dtype=np.int8)
            lo = np.array([r[0] for r in URGENCY_CAP_RANGE])[urgency]
            hi = np.array([r[1] for r in URGENCY_CAP_RANGE])[urgency]
            cap = lo + (hi - lo) * u_cap
            budget = ceil_sat(cap * size).astype(np.int64)
            dmin = np.array(URGENCY_DEADLINE_MIN)[urgency]
            deadline = np.maximum(1, np.rint(dmin / cfg.mean_block_interval_min)).astype(np.int32)
            pc = self.mempool.percentiles([50, 90])
            p50, p90 = (MIN_RELAY_FEERATE, MIN_RELAY_FEERATE) if pc is None else (float(pc[0]), float(pc[1]))
            f0 = np.where(urgency == URGENT, p90 + 1.0,
                          np.where(urgency == MEDIUM, max(p50, MIN_RELAY_FEERATE), 1.0))
        fee0 = initial_total_fee(size, f0, budget)
        ids = np.arange(self._next_id, self._next_id + n, dtype=np.int64)
        self._next_id += n
        self.mempool.add(dict(
            id=ids, urgency=urgency, size_group=size_group, fee_group=fee_group, strategy=strategy,
            size=size.astype(np.int32), budget=budget, deadline=deadline,
            submit_min=np.full(n, t, dtype=np.int32),
            submit_blocks=np.full(n, self.blocks_total, dtype=np.int32),
            initial_fee=fee0, fee=fee0, rbf_count=np.zeros(n, dtype=np.int32)))
        return n

    # ---------------- Pha 2 ----------------
    def _adapt(self, t: int) -> Tuple[int, int]:
        mp, cfg = self.mempool, self.cfg
        n_exp = n_bump = 0
        if len(mp) == 0:
            return 0, 0
        if cfg.expire_after_deadline:
            exp = np.flatnonzero((self.blocks_total - mp.col("submit_blocks")) > mp.col("deadline"))
            if exp.size:
                mp.expire(exp, t + 1, self.blocks_total)
                n_exp = int(exp.size)
        if cfg.rbf_ratio <= 0 or len(mp) == 0:
            return n_exp, 0
        cand = mp.rbf_candidates(self.blocks_total, cfg.rbf_threshold_fraction)
        if cand.size == 0:
            return n_exp, 0
        predicted = self.miner.select(mp)               # ĐK2: khối giả định trên bản chụp Mempool
        in_set = np.zeros(len(mp), dtype=bool)
        in_set[predicted] = True
        cand = cand[~in_set[cand]]
        if cand.size == 0:
            return n_exp, 0
        old = mp.col("fee")[cand]
        new = rbf_next_fee(old, mp.col("budget")[cand], cfg.gamma)
        ok = new > old
        if ok.any():
            mp.bump(cand[ok], new[ok])                  # áp dụng đồng thời
            n_bump = int(ok.sum())
        return n_exp, n_bump

    # ---------------- Pha 3 ----------------
    def _mine(self, t: int) -> Optional[BlockRecord]:
        last = None
        for _ in range(int(self.block_schedule[t])):
            self.blocks_total += 1
            last = self.miner.mine_block(self.mempool, t, self.blocks_total, self.blocks_total)
            self._block_records.append(last)
            self.rec["revenue"][t] += last.revenue_sat
            self.rec["on_time"][t] += last.n_on_time
        return last

    # ---------------- vòng lặp ----------------
    def run(self, progress: Optional[Callable[[float], None]] = None) -> SimResult:
        t0 = time.perf_counter()
        T = self.cfg.ticks
        step = max(1, T // 50)
        for t in range(T):
            self.rec["arrivals"][t] = self._spawn(t)                          # Pha 1
            self.rec["expired"][t], self.rec["bumps"][t] = self._adapt(t)     # Pha 2
            last = self._mine(t)                                              # Pha 3
            self.rec["blocks"][t] = self.block_schedule[t]                    # Pha 4
            self.rec["mempool_vb"][t] = self.mempool.total_vb
            self.rec["mempool_n"][t] = len(self.mempool)
            if last is not None:
                self.rec["cutoff"][t] = last.cutoff
            if progress is not None and (t % step == 0 or t == T - 1):
                progress((t + 1) / T)
        return self._finish(time.perf_counter() - t0)

    def _finish(self, runtime: float) -> SimResult:
        ticks = pd.DataFrame({"minute": np.arange(self.cfg.ticks), **self.rec})
        ticks = ticks.rename(columns={
            "arrivals": "new_tx", "mempool_vb": "mempool_size_vb", "mempool_n": "mempool_tx_count",
            "blocks": "blocks_in_tick", "cutoff": "cutoff_feerate", "revenue": "block_fee_total_sat",
            "on_time": "confirmed_on_time", "expired": "expired_tx", "bumps": "rbf_bumps"})
        blocks = pd.DataFrame([dataclasses.asdict(b) for b in self._block_records],
                              columns=[f.name for f in dataclasses.fields(BlockRecord)])
        if len(blocks):
            dt = blocks["minute"].diff()
            dv = blocks["cutoff"].diff()
            vel = dv / dt.where(dt > 0)
            blocks["cutoff_velocity"] = vel                       # v_f, (sat/vB)/phút
        else:
            blocks["cutoff_velocity"] = pd.Series(dtype=float)
        return SimResult(config=self.cfg, tx=self.mempool.finalize(), ticks=ticks, blocks=blocks,
                         blocks_total=self.blocks_total, lambda_tx=self.lambda_tx, runtime_sec=runtime)


def run_simulation(cfg: SimConfig, progress: Optional[Callable[[float], None]] = None) -> SimResult:
    return BitcoinSimulator(cfg).run(progress)


# ----------------------------------------------------------------------------
# CHỈ TIÊU ĐO LƯỜNG (mục 2.5)
# ----------------------------------------------------------------------------
def _mean(a: np.ndarray) -> float:
    return float(a.mean()) if a.size else float("nan")


def _metrics_for_mask(tx: Dict[str, np.ndarray], mask: np.ndarray, T: int, blocks_end: int) -> dict:
    st = tx["status"][mask]
    n = int(mask.sum())
    conf = st == STATUS_CONFIRMED
    a = tx["submit_min"][mask].astype(np.float64)
    c = tx["confirm_min"][mask].astype(np.float64)
    wait = (c - a)[conf]
    wait_cens = np.where(conf, c, float(T)) - a
    d = tx["deadline"][mask]
    cb = tx["confirm_blocks"][mask]
    eligible = (blocks_end - tx["submit_blocks"][mask]) >= d
    on_time = conf & (cb <= d) & eligible
    n_elig = int(eligible.sum())
    dsr = 100.0 * int(on_time.sum()) / n_elig if n_elig else float("nan")
    size = tx["size"][mask].astype(np.float64)
    f0 = tx["initial_fee"][mask] / size
    ff = tx["fee"][mask] / size
    rb = tx["strategy"][mask] == STRATEGY_RBF
    n_rbf = int(rb.sum())
    exhausted = rb & (~conf) & (tx["fee"][mask] >= tx["budget"][mask])
    return dict(
        n_total=n, n_confirmed=int(conf.sum()), n_in_mempool_end=int((st == STATUS_MEMPOOL).sum()),
        n_expired=int((st == STATUS_EXPIRED).sum()),
        confirm_rate=100.0 * conf.sum() / n if n else float("nan"),
        mean_conf_min=_mean(wait), median_conf_min=float(np.median(wait)) if wait.size else float("nan"),
        mean_conf_blocks=_mean(cb[conf].astype(np.float64)),
        mean_wait_censored_min=_mean(wait_cens),
        n_eligible=n_elig, dsr=dsr, unconfirmed_at_deadline=(100.0 - dsr) if n_elig else float("nan"),
        ur_end=100.0 * int((st == STATUS_MEMPOOL).sum()) / n if n else float("nan"),
        mean_initial_feerate=_mean(f0), mean_final_feerate=_mean(ff),
        aef=(_mean(ff[rb]) / _mean(f0[rb])) if n_rbf else float("nan"),
        ber=100.0 * int(exhausted.sum()) / n_rbf if n_rbf else float("nan"),
        mean_fee_paid_sat=_mean(tx["fee"][mask][conf].astype(np.float64)),
        mean_rbf_count=_mean(tx["rbf_count"][mask][rb].astype(np.float64)) if n_rbf else float("nan"),
        bumped_share=100.0 * float((tx["rbf_count"][mask][rb] > 0).mean()) if n_rbf else float("nan"),
    )


def group_labels(cfg: SimConfig, group_by: str) -> List[Tuple[int, str]]:
    if group_by == "strategy":
        return list(enumerate(STRATEGY_NAMES))
    if group_by == "fee_group":
        return [(i, f"{f:g}") for i, f in enumerate(cfg.initial_feerates)]
    if group_by == "size_group":
        return [(i, f"{s} vB") for i, s in enumerate(cfg.tx_sizes)]
    if group_by == "urgency":
        return list(enumerate(URGENCY_NAMES[:3]))
    return [(-1, "Tất cả")]


def group_metrics(result: SimResult, group_by: str = "all") -> pd.DataFrame:
    """Chỉ tiêu theo nhóm: 'all' | 'strategy' | 'fee_group' | 'size_group' | 'urgency'."""
    tx, T = result.tx, result.config.ticks
    key = {"strategy": "strategy", "fee_group": "fee_group", "size_group": "size_group",
           "urgency": "urgency"}.get(group_by)
    rows = []
    for code, label in group_labels(result.config, group_by):
        mask = np.ones(len(tx["id"]), dtype=bool) if key is None else tx[key] == code
        if not mask.any():
            continue
        m = _metrics_for_mask(tx, mask, T, result.blocks_total)
        m["group"] = label
        rows.append(m)
    return pd.DataFrame(rows)


def run_metrics(result: SimResult) -> dict:
    """Chỉ tiêu cấp lượt chạy: phí biên, vận tốc phí biên, mức lấp đầy, tồn đọng Mempool."""
    b = result.blocks
    full = b[b["is_full"]] if len(b) else b
    cut = full["cutoff"].dropna()
    vel = full["cutoff_velocity"].dropna() if len(b) else pd.Series(dtype=float)
    tk = result.ticks
    return dict(
        lambda_tx=result.lambda_tx, n_tx=int(len(result.tx["id"])), n_blocks=int(result.blocks_total),
        n_full_blocks=int(len(full)), mean_fill=float(b["fill_ratio"].mean()) if len(b) else float("nan"),
        cutoff_mean=float(cut.mean()) if len(cut) else float("nan"),
        cutoff_median=float(cut.median()) if len(cut) else float("nan"),
        cutoff_max=float(cut.max()) if len(cut) else float("nan"),
        cutoff_all_blocks_mean=float(b["cutoff"].mean()) if len(b) else float("nan"),
        velocity_mean=float(vel.mean()) if len(vel) else float("nan"),
        velocity_abs_mean=float(vel.abs().mean()) if len(vel) else float("nan"),
        revenue_mean_sat=float(b["revenue_sat"].mean()) if len(b) else float("nan"),
        mempool_vb_end=int(tk["mempool_size_vb"].iloc[-1]), mempool_vb_max=int(tk["mempool_size_vb"].max()),
        total_rbf_bumps=int(tk["rbf_bumps"].sum()), runtime_sec=result.runtime_sec)


# ----------------------------------------------------------------------------
# THỐNG KÊ (mục 2.7.2)
# ----------------------------------------------------------------------------
def t_critical_95(df_: int) -> float:
    """Giá trị tới hạn t hai phía 95%."""
    try:
        from scipy import stats  # type: ignore
        return float(stats.t.ppf(0.975, df_))
    except Exception:
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
                 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}
        if df_ >= 30:
            return 1.96 if df_ > 120 else 2.042 - (df_ - 30) * 0.0009
        ks = sorted(table)
        return table[max(k for k in ks if k <= df_)] if df_ >= 1 else float("nan")


def ci95_halfwidth(x: Sequence[float]) -> float:
    a = np.asarray(pd.Series(x).dropna(), dtype=np.float64)
    if a.size < 2:
        return float("nan")
    return t_critical_95(a.size - 1) * float(a.std(ddof=1)) / math.sqrt(a.size)


def aggregate_runs(df: pd.DataFrame, by: Sequence[str], cols: Sequence[str]) -> pd.DataFrame:
    """Trung bình, độ lệch chuẩn, nửa độ rộng khoảng tin cậy 95% và số lần chạy theo nhóm."""
    rows = []
    for key, g in df.groupby(list(by), sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for c in cols:
            v = g[c].dropna()
            row[f"{c}_mean"] = float(v.mean()) if len(v) else float("nan")
            row[f"{c}_std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            row[f"{c}_ci95"] = ci95_halfwidth(v)
        row["n_runs"] = int(len(g))
        rows.append(row)
    return pd.DataFrame(rows)


def mts(w_low: float, w_high: float, f_low: float, f_high: float) -> float:
    """MTS = [W̄(f_low) − W̄(f_high)] / (f_high − f_low)   (phút trên mỗi sat/vB)."""
    return (w_low - w_high) / (f_high - f_low)


def paired_delta(df: pd.DataFrame, keys: Sequence[str], metric: str,
                 a: str = "RBF", b: str = "STATIC", group_col: str = "group") -> pd.DataFrame:
    """Hiệu cặp theo seed: metric(a) − metric(b), kèm trung bình và CI95 (tương đương t-test ghép cặp)."""
    piv = df.pivot_table(index=list(keys) + ["seed"], columns=group_col, values=metric)
    if a not in piv.columns or b not in piv.columns:
        return pd.DataFrame()
    d = (piv[a] - piv[b]).rename("delta").reset_index()
    out = []
    for key, g in d.groupby(list(keys), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        v = g["delta"].dropna()
        hw = ci95_halfwidth(v)
        mean = float(v.mean()) if len(v) else float("nan")
        out.append({**dict(zip(keys, key)), "delta_mean": mean, "delta_ci95": hw, "n_runs": int(len(v)),
                    "significant": bool(np.isfinite(hw) and abs(mean) > hw)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# THÍ NGHIỆM H1, H2, H3 (mục 2.6, Bảng 2.4c)
# ----------------------------------------------------------------------------
@dataclass
class ExperimentResult:
    name: str
    group_df: pd.DataFrame
    run_df: pd.DataFrame
    blocks_df: pd.DataFrame
    configs: List[dict]
    meta: dict = field(default_factory=dict)


def _run_family(name: str, cfgs: List[Tuple[SimConfig, dict]], group_by: str,
                progress: Optional[Callable[[float, str], None]], meta: dict) -> ExperimentResult:
    g_rows, r_rows, b_frames, conf_list = [], [], [], []
    total = len(cfgs)
    for i, (cfg, tag) in enumerate(cfgs):
        label = ", ".join(f"{k}={v}" for k, v in tag.items())
        res = run_simulation(cfg, progress=(lambda f, i=i, label=label:
                                            progress((i + f) / total, f"Lượt {i + 1}/{total}: {label}"))
                             if progress else None)
        gm = group_metrics(res, group_by)
        for k, v in tag.items():
            gm[k] = v
        g_rows.append(gm)
        rm = run_metrics(res)
        rm.update(tag)
        r_rows.append(rm)
        b = res.blocks.copy()
        for k, v in tag.items():
            b[k] = v
        b_frames.append(b)
        conf_list.append({**tag, **cfg.to_dict()})
        del res
    if progress:
        progress(1.0, "Hoàn tất")
    return ExperimentResult(
        name=name, group_df=pd.concat(g_rows, ignore_index=True), run_df=pd.DataFrame(r_rows),
        blocks_df=pd.concat(b_frames, ignore_index=True), configs=conf_list, meta=meta)


def run_h1(base: SimConfig, loads: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
           fee_levels: Sequence[float] = (2.0, 10.0, 30.0), n_seeds: int = 5,
           progress=None) -> ExperimentResult:
    """H1: STATIC, 200 vB, ngân sách đủ lớn, RBF tắt; các mức phí đầu là các nhóm cùng cạnh tranh
    trong một thị trường (mỗi giao dịch được gán ngẫu nhiên một mức phí), thay đổi tải ρ."""
    cfgs = []
    for rho in loads:
        for k in range(n_seeds):
            cfg = dataclasses.replace(base, load_rho=float(rho), rbf_ratio=0.0, population_mode="experiment",
                                      initial_feerates=tuple(float(f) for f in fee_levels),
                                      initial_feerate_shares=None, seed=base.seed + k)
            cfgs.append((cfg, {"load_rho": float(rho), "seed": base.seed + k}))
    return _run_family("H1", cfgs, "fee_group", progress,
                       {"loads": list(loads), "fee_levels": list(fee_levels)})


def run_h2(base: SimConfig, budgets: Sequence[int] = (3_000, 8_000, 20_000), n_seeds: int = 5,
           design: str = "mixed", rbf_share: float = 0.5, progress=None) -> ExperimentResult:
    """H2: STATIC vs RBF cùng phí đầu/kích thước/Deadline, đổi ngân sách.
    design='mixed': một thị trường có rbf_share tác tử RBF, so sánh hai nhóm trong cùng lượt chạy.
    design='separate': hai thị trường riêng (0% và 100% RBF), ghép cặp theo seed (CRN)."""
    if design not in ("mixed", "separate"):
        raise ValueError("design phải là 'mixed' hoặc 'separate'")
    cfgs = []
    for B in budgets:
        for k in range(n_seeds):
            ratios = [float(rbf_share)] if design == "mixed" else [0.0, 1.0]
            for r in ratios:
                cfg = dataclasses.replace(base, budget_sat=int(B), rbf_ratio=r, population_mode="experiment",
                                          seed=base.seed + k)
                cfgs.append((cfg, {"budget_sat": int(B), "seed": base.seed + k, "market_rbf_ratio": r}))
    return _run_family("H2", cfgs, "strategy", progress, {"budgets": list(budgets), "design": design})


def run_h3a(base: SimConfig, ratios: Sequence[float] = (0.0, 0.3, 0.7), n_seeds: int = 5,
            progress=None) -> ExperimentResult:
    """H3 - thí nghiệm 3A: đổi tỷ lệ RBF, theo dõi phí biên và vận tốc phí biên."""
    cfgs = []
    for r in ratios:
        for k in range(n_seeds):
            cfg = dataclasses.replace(base, rbf_ratio=float(r), population_mode="experiment",
                                      seed=base.seed + k)
            cfgs.append((cfg, {"rbf_ratio": float(r), "seed": base.seed + k}))
    return _run_family("H3A", cfgs, "strategy", progress, {"ratios": list(ratios)})


def run_h3b(base: SimConfig, sizes: Sequence[int] = (150, 400), budget_sat: int = 6_000,
            rbf_ratio: float = 0.7, n_seeds: int = 5, progress=None) -> ExperimentResult:
    """H3 - thí nghiệm 3B: hai nhóm kích thước cùng ngân sách tuyệt đối (mặc định 6.000 sat)."""
    cfgs = []
    for k in range(n_seeds):
        cfg = dataclasses.replace(base, tx_sizes=tuple(int(s) for s in sizes), tx_size_shares=None,
                                  budget_sat=int(budget_sat), rbf_ratio=float(rbf_ratio),
                                  population_mode="experiment", seed=base.seed + k)
        cfgs.append((cfg, {"seed": base.seed + k}))
    return _run_family("H3B", cfgs, "size_group", progress,
                       {"sizes": list(sizes), "budget_sat": budget_sat, "rbf_ratio": rbf_ratio})


# ----------------------------------------------------------------------------
# PRESET THEO TÀI LIỆU (Bảng 2.4c)
# ----------------------------------------------------------------------------
PRESETS: Dict[str, dict] = {
    "H1": dict(load_rho=1.5, initial_feerates=(2.0, 10.0, 30.0), budget_sat=20_000, rbf_ratio=0.0,
               tx_sizes=(200,), deadline_blocks=2, loads=(0.5, 1.0, 1.5, 2.0)),
    "H2": dict(load_rho=1.5, initial_feerates=(10.0,), budget_sat=8_000, rbf_ratio=0.5,
               tx_sizes=(200,), deadline_blocks=2, budgets=(3_000, 8_000, 20_000)),
    "H3": dict(load_rho=1.5, initial_feerates=(10.0,), budget_sat=8_000, rbf_ratio=0.7,
               tx_sizes=(200,), deadline_blocks=2, ratios=(0.0, 0.3, 0.7),
               sizes=(150, 400), budget_3b=6_000),
}


# ----------------------------------------------------------------------------
# KẾT LUẬN TỰ ĐỘNG (dùng cho dashboard)
# ----------------------------------------------------------------------------
def verdict_h1(group_df: pd.DataFrame, metric: str = "mean_wait_censored_min") -> dict:
    g = group_df.copy()
    g["f"] = g["group"].astype(float)
    m = g.groupby(["load_rho", "f"])[metric].mean().reset_index()
    loads = sorted(m["load_rho"].unique())
    f_lo, f_hi = m["f"].min(), m["f"].max()

    def gap(rho):
        s = m[m["load_rho"] == rho].set_index("f")[metric]
        return float(s[f_lo] - s[f_hi])
    lo, hi = loads[0], loads[-1]
    g_lo, g_hi = gap(lo), gap(hi)
    ok = bool(np.isfinite(g_lo) and np.isfinite(g_hi) and g_hi > 0 and g_hi > g_lo)
    txt = (f"Chênh lệch thời gian chờ giữa phí {f_lo:g} và {f_hi:g} sat/vB: {g_lo:.1f} phút ở tải {lo:g}× "
           f"và {g_hi:.1f} phút ở tải {hi:g}×. " +
           ("→ Kết quả ỦNG HỘ H1: phí cao hơn chỉ đáng giá khi mạng tắc nghẽn."
            if ok else "→ Kết quả CHƯA ủng hộ H1 với tham số hiện tại."))
    return dict(supported=ok, text=txt, gap_low_load=g_lo, gap_high_load=g_hi)


def verdict_h2(group_df: pd.DataFrame) -> dict:
    d = paired_delta(group_df, ["budget_sat"], "dsr")
    if d.empty:
        return dict(supported=False, text="Thiếu dữ liệu để so sánh STATIC và RBF.", delta=d)
    d = d.sort_values("budget_sat")
    pos = bool((d["delta_mean"] > 0).all())
    shrink = bool(d["delta_mean"].iloc[0] < d["delta_mean"].iloc[-1] - 1.0)   # chênh > 1 điểm %
    parts = "; ".join(f"B={int(r.budget_sat):,} sat: ΔDSR={r.delta_mean:+.1f} ± {r.delta_ci95:.1f} điểm %"
                      for r in d.itertuples())
    txt = (f"{parts}. " + ("→ ỦNG HỘ H2 (RBF vượt STATIC ở mọi mức ngân sách" if pos else
                           "→ CHƯA ủng hộ H2 hoàn toàn (không phải mức ngân sách nào RBF cũng vượt STATIC")
           + (", hiệu quả nhỏ hơn khi ngân sách thấp)." if shrink else ", hiệu quả không giảm khi ngân sách thấp)."))
    return dict(supported=pos and shrink, text=txt, delta=d)


def verdict_h3(h3a: Optional[ExperimentResult], h3b: Optional[ExperimentResult]) -> dict:
    out = {}
    if h3a is not None:
        m = h3a.run_df.groupby("rbf_ratio")["cutoff_mean"].mean().sort_index()
        ok = bool(len(m) > 1 and m.iloc[-1] > m.iloc[0])
        out["3A"] = dict(supported=ok, text="Phí biên TB (khối đầy): " + ", ".join(
            f"RBF {r:.0%} → {v:.2f}" for r, v in m.items()) + " sat/vB. " +
            ("→ Phí biên tăng theo tỷ lệ RBF (ủng hộ H3 phần ngoại tác)." if ok else
             "→ Chưa thấy phí biên tăng theo tỷ lệ RBF."))
    if h3b is not None:
        g = h3b.group_df.groupby("group")[["ur_end", "unconfirmed_at_deadline", "mean_wait_censored_min"]].mean()
        order = sorted(g.index, key=lambda s: int(str(s).split()[0]))
        s, l = g.loc[order[0]], g.loc[order[-1]]
        ok = bool(l["unconfirmed_at_deadline"] > s["unconfirmed_at_deadline"] and
                  l["mean_wait_censored_min"] > s["mean_wait_censored_min"])
        out["3B"] = dict(supported=ok, text=(
            f"Nhóm {order[-1]}: chưa xác nhận tại Deadline {l['unconfirmed_at_deadline']:.1f}%, chờ {l['mean_wait_censored_min']:.1f} phút; "
            f"nhóm {order[0]}: {s['unconfirmed_at_deadline']:.1f}%, {s['mean_wait_censored_min']:.1f} phút. " +
            ("→ Giao dịch lớn tồn đọng và chờ lâu hơn (ủng hộ H3 phần kích thước)." if ok else
             "→ Chưa thấy giao dịch lớn bất lợi hơn.")))
    return out


if __name__ == "__main__":
    r = run_simulation(SimConfig(ticks=240, block_capacity_vb=100_000))
    print(group_metrics(r).T)
    print(run_metrics(r))
