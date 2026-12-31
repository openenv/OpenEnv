"""Seeded synthetic forecasting tasks with a known data-generating process.

Each series is built from a level, a linear trend, one or two seasonal
components, random level shifts, Student-t noise, clipping at zero and, for
some series, intermittent zeros.

Every random draw is keyed by a server-side secret as well as the seed, so the
seed (or the public generator code) is not enough to regenerate the hidden
future. The task id is an opaque hash of the same inputs.

``oracle_quantiles`` gives the quantiles of the future under the true process,
conditioned on the generator's latent level and parameters at the end of the
history. That is privileged information an agent never has, so the oracle is
an upper benchmark rather than the best forecast available from the history.
It is computed by Monte Carlo (``ORACLE_DRAWS`` simulated futures), not in
closed form, and is used only by the evaluation script and the tests.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

try:
    from ..models import DEFAULT_QUANTILE_LEVELS
except ImportError:
    from models import DEFAULT_QUANTILE_LEVELS

ORACLE_DRAWS = 20_000

# frequency, seasonal periods (primary first), context lengths, horizons
FREQUENCIES: tuple[
    tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...
] = (
    ("hourly", (24, 168), (504, 720), (24, 48)),
    ("daily", (7,), (180, 365), (14, 28)),
    ("weekly", (52,), (156, 260), (13, 26)),
    ("monthly", (12,), (96, 144), (12, 18)),
)

SPLITS = {"train": 0, "test": 1}


@dataclass(frozen=True)
class Task:
    task_id: str
    frequency: str
    seasonal_periods: list[int]
    history: np.ndarray
    future: np.ndarray


@dataclass(frozen=True)
class _Process:
    slope: float
    seasonal: tuple[np.ndarray, ...]  # one profile per period
    shift_rate: float
    shift_scale: float
    noise_scale: float
    noise_df: float  # inf means Gaussian
    zero_prob: float

    def mean(self, t: np.ndarray, level: float) -> np.ndarray:
        m = level + self.slope * t
        for profile in self.seasonal:
            m = m + profile[t % len(profile)]
        return m

    def noise(self, rng: np.random.Generator, size) -> np.ndarray:
        if np.isinf(self.noise_df):
            z = rng.standard_normal(size)
        else:
            # unit variance Student-t
            z = rng.standard_t(self.noise_df, size) * np.sqrt(
                (self.noise_df - 2.0) / self.noise_df
            )
        return self.noise_scale * z

    def simulate(
        self, rng: np.random.Generator, t: np.ndarray, level: float, n: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate ``n`` paths over times ``t``; return values and end levels."""
        shifts = rng.random((n, len(t))) < self.shift_rate
        jumps = np.where(shifts, rng.normal(0.0, self.shift_scale, (n, len(t))), 0.0)
        levels = level + np.cumsum(jumps, axis=1)
        y = self.mean(t, 0.0)[None, :] + levels + self.noise(rng, (n, len(t)))
        y = np.maximum(y, 0.0)
        if self.zero_prob > 0.0:
            y = np.where(rng.random((n, len(t))) < self.zero_prob, 0.0, y)
        return np.round(y, 3), levels[:, -1]


def _seasonal_profile(rng: np.random.Generator, period: int, amplitude: float):
    phase = np.arange(period) / period
    profile = np.zeros(period)
    for harmonic, weight in ((1, 1.0), (2, rng.uniform(0.0, 0.5))):
        profile += weight * np.sin(
            2 * np.pi * harmonic * phase + rng.uniform(0, 2 * np.pi)
        )
    return amplitude * profile / max(np.max(np.abs(profile)), 1e-9)


def _key(seed: int, split: str, secret: str, salt: str) -> bytes:
    # Hash the secret to the 64-byte BLAKE2b key size so that no part of it is dropped.
    key = hashlib.blake2b(secret.encode(), digest_size=64).digest()
    msg = f"{salt}|{split}|{int(seed)}".encode()
    return hashlib.blake2b(msg, key=key, digest_size=32).digest()


def _build(seed: int, split: str, secret: str):
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; use one of {sorted(SPLITS)}")
    if not secret:
        raise ValueError("secret must be a non-empty string")
    rng = np.random.default_rng(
        np.frombuffer(_key(seed, split, secret, "series"), dtype=np.uint32)
    )
    frequency, periods, contexts, horizons = FREQUENCIES[rng.integers(len(FREQUENCIES))]
    n_hist = int(rng.choice(contexts))
    horizon = int(rng.choice(horizons))
    used = periods[: int(rng.integers(1, len(periods) + 1))]

    level = float(rng.uniform(20.0, 500.0))
    process = _Process(
        slope=level * float(rng.uniform(-0.3, 0.3)) / n_hist,
        seasonal=tuple(
            _seasonal_profile(rng, p, level * float(rng.uniform(0.0, 0.4)) / (i + 1))
            for i, p in enumerate(used)
        ),
        shift_rate=float(rng.uniform(0.0, 2.0)) / n_hist,
        shift_scale=0.2 * level,
        noise_scale=level * float(rng.uniform(0.03, 0.15)),
        noise_df=float(rng.choice([3.0, 5.0, 10.0, np.inf])),
        zero_prob=float(rng.uniform(0.05, 0.3)) if rng.random() < 0.25 else 0.0,
    )

    t_hist = np.arange(n_hist)
    t_future = np.arange(n_hist, n_hist + horizon)
    history, end_level = process.simulate(rng, t_hist, level, 1)
    future, _ = process.simulate(rng, t_future, float(end_level[0]), 1)
    task = Task(
        task_id=_key(seed, split, secret, "task-id").hex()[:16],
        frequency=frequency,
        seasonal_periods=list(used),
        history=history[0],
        future=future[0],
    )
    return task, process, t_future, float(end_level[0])


def make_task(seed: int, split: str, secret: str) -> Task:
    """Build the task for ``seed``; train and test use disjoint random streams."""
    return _build(seed, split, secret)[0]


def oracle_quantiles(
    seed: int, split: str, secret: str, draws: int = ORACLE_DRAWS
) -> np.ndarray:
    """H x Q quantiles of the future under the true process (privileged)."""
    _, process, t_future, end_level = _build(seed, split, secret)
    rng = np.random.default_rng(
        np.frombuffer(_key(seed, split, secret, "oracle"), dtype=np.uint32)
    )
    paths, _ = process.simulate(rng, t_future, end_level, draws)
    return np.quantile(paths, DEFAULT_QUANTILE_LEVELS, axis=0).T
