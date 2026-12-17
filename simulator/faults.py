"""
simulator/faults.py -- what a real band and a real BLE link do to the signal
(Phase 2, robustness study). Written 17 Dec 2026.

Every fault is applied to a built Scenario BEFORE it is cut into windows, so
the streams, fusion and alerts see exactly what they would see from a faulty
band. Fusion and alerts stay on the frozen v3 settings. Nothing here is used
for tuning.

Faults (all SIMULATED):
  packet_loss   The band sends IMU and PPG in packets of 0.2 s (10 IMU
                samples, 20 PPG samples). Each packet is lost with
                probability p. The laptop knows a packet is missing from its
                sequence number and fills the gap by straight-line
                interpolation between the samples either side.
  dropout       The BLE link is down for d seconds starting 1 s before the
                fall impact (worst case). Same gap filling. Falls only.
  imu_noise     Extra white noise on the accelerometer (sigma in g) and the
                gyroscope (sigma in deg/s): a cheaper or worse-mounted IMU.
  ppg_noise     Extra white noise on the PPG, as a fraction of its own
                standard deviation: poor skin contact.
  rotation      The band has slid round the wrist: accelerometer and
                gyroscope rotated about the forearm axis (x, the axis that
                carries gravity when the arm hangs) by a fixed angle.
  clock_drift   The band's clock runs fast or slow by a fraction: the laptop
                treats the samples as 50 Hz / 100 Hz when they were not.
"""

from __future__ import annotations

import copy

import numpy as np

from data.loader import TARGET_FS

PKT_S = 0.2                      # seconds of data per BLE packet


def _fill(x, lost):
    """Straight-line fill over lost samples (bool mask), per column."""
    x = np.array(x, float, copy=True)
    if not lost.any():
        return x
    keep = np.flatnonzero(~lost)
    if len(keep) == 0:
        return np.zeros_like(x)
    gone = np.flatnonzero(lost)
    if x.ndim == 1:
        x[gone] = np.interp(gone, keep, x[keep])
    else:
        for c in range(x.shape[1]):
            x[gone, c] = np.interp(gone, keep, x[keep, c])
    return x


def _packet_mask(n, fs, p, rng):
    per = int(round(PKT_S * fs))
    k = int(np.ceil(n / per))
    lost_pkt = rng.random(k) < p
    return np.repeat(lost_pkt, per)[:n]


def packet_loss(sc, p, seed=0):
    rng = np.random.default_rng(seed)
    s = copy.copy(sc)
    m = _packet_mask(len(sc.acc), TARGET_FS, p, rng)
    s.acc, s.gyro = _fill(sc.acc, m), _fill(sc.gyro, m)
    if sc.ppg is not None:
        s.ppg = _fill(sc.ppg, _packet_mask(len(sc.ppg), sc.ppg_fs, p, rng))
    return s


def dropout(sc, seconds, before=1.0):
    if not sc.events:
        return None                                   # falls only
    s = copy.copy(sc)
    t0 = max(sc.events[0]["t"] - before, 0.0)
    m = np.zeros(len(sc.acc), bool)
    m[int(t0 * TARGET_FS):int((t0 + seconds) * TARGET_FS)] = True
    s.acc, s.gyro = _fill(sc.acc, m), _fill(sc.gyro, m)
    if sc.ppg is not None:
        mp = np.zeros(len(sc.ppg), bool)
        mp[int(t0 * sc.ppg_fs):int((t0 + seconds) * sc.ppg_fs)] = True
        s.ppg = _fill(sc.ppg, mp)
    return s


def imu_noise(sc, acc_g, gyro_dps, seed=0):
    rng = np.random.default_rng(seed)
    s = copy.copy(sc)
    s.acc = sc.acc + rng.normal(0, acc_g, sc.acc.shape)
    s.gyro = sc.gyro + rng.normal(0, gyro_dps, sc.gyro.shape)
    return s


def ppg_noise(sc, frac, seed=0):
    if sc.ppg is None:
        return sc
    rng = np.random.default_rng(seed)
    s = copy.copy(sc)
    s.ppg = sc.ppg + rng.normal(0, frac * float(np.std(sc.ppg)), sc.ppg.shape)
    return s


def rotation(sc, deg):
    a = np.radians(deg)
    R = np.array([[1, 0, 0],
                  [0, np.cos(a), -np.sin(a)],
                  [0, np.sin(a), np.cos(a)]])
    s = copy.copy(sc)
    s.acc, s.gyro = sc.acc @ R.T, sc.gyro @ R.T
    return s


def _stretch(x, k):
    """Resample so that len becomes len/k (k > 1: band clock fast, fewer
    samples per real second than the laptop assumes)."""
    n = len(x)
    m = int(round(n / k))
    src = np.linspace(0, n - 1, m)
    if x.ndim == 1:
        return np.interp(src, np.arange(n), x)
    return np.column_stack([np.interp(src, np.arange(n), x[:, c]) for c in range(x.shape[1])])


def clock_drift(sc, frac):
    """frac = +0.02: the band's clock runs 2% fast, so each 'second' of
    samples really covers 1.02 s. Events in the truth are moved to match."""
    k = 1.0 + frac
    s = copy.copy(sc)
    s.acc, s.gyro = _stretch(sc.acc, k), _stretch(sc.gyro, k)
    s.hr, s.temp = _stretch(sc.hr, k), _stretch(sc.temp, k)
    if sc.ppg is not None:
        s.ppg = _stretch(sc.ppg, k)
    s.events = [dict(e, t=round(e["t"] / k, 2)) for e in sc.events]
    return s


# the conditions the study runs: name -> (function, kwargs, seeds)
CONDITIONS = {
    "clean":            (None, {}, [0]),
    "loss 5%":          (packet_loss, dict(p=0.05), [1, 2, 3]),
    "loss 10%":         (packet_loss, dict(p=0.10), [1, 2, 3]),
    "loss 20%":         (packet_loss, dict(p=0.20), [1, 2, 3]),
    "loss 30%":         (packet_loss, dict(p=0.30), [1, 2, 3]),
    "dropout 1 s":      (dropout, dict(seconds=1.0), [0]),
    "dropout 3 s":      (dropout, dict(seconds=3.0), [0]),
    "dropout 5 s":      (dropout, dict(seconds=5.0), [0]),
    "IMU noise low":    (imu_noise, dict(acc_g=0.02, gyro_dps=1.0), [1]),
    "IMU noise mid":    (imu_noise, dict(acc_g=0.05, gyro_dps=3.0), [1]),
    "IMU noise high":   (imu_noise, dict(acc_g=0.10, gyro_dps=6.0), [1]),
    "PPG noise 0.5":    (ppg_noise, dict(frac=0.5), [1]),
    "PPG noise 1.0":    (ppg_noise, dict(frac=1.0), [1]),
    "rotated 20 deg":   (rotation, dict(deg=20), [0]),
    "rotated 45 deg":   (rotation, dict(deg=45), [0]),
    "rotated 90 deg":   (rotation, dict(deg=90), [0]),
    "clock -2%":        (clock_drift, dict(frac=-0.02), [0]),
    "clock +2%":        (clock_drift, dict(frac=0.02), [0]),
    "clock +5%":        (clock_drift, dict(frac=0.05), [0]),
}


def apply(sc, cond, seed):
    f, kw, _ = CONDITIONS[cond]
    if f is None:
        return sc
    if f in (packet_loss, imu_noise, ppg_noise):
        return f(sc, seed=seed, **kw)
    return f(sc, **kw)
