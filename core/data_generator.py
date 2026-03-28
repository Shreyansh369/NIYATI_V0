"""
NIYATI V0 — Data Generator
Generates synthetic bearing vibration signals with physics-accurate fault signatures.
Also provides loader interface compatible with CWRU dataset format.

Governing physics: damped harmonic oscillator with periodic fault impulses
  m*x'' + c*x' + k*x = F(t)
  F(t) = sum of impulses at fault characteristic frequencies
"""

import numpy as np
from scipy.signal import butter, filtfilt


# ── Bearing geometry constants (CWRU Drive End 6205-2RS JEM SKF) ──────────────
BEARING = {
    "pitch_diameter_mm": 38.5,
    "ball_diameter_mm":  7.94,
    "n_balls":           9,
    "contact_angle_deg": 0.0,
}

def fault_frequencies(rpm: float) -> dict:
    """Return BPFO, BPFI, BSF, FTF for given shaft RPM."""
    fr   = rpm / 60.0
    d    = BEARING["ball_diameter_mm"]
    D    = BEARING["pitch_diameter_mm"]
    n    = BEARING["n_balls"]
    beta = np.radians(BEARING["contact_angle_deg"])
    ratio = (d / D) * np.cos(beta)
    return {
        "shaft":  fr,
        "BPFO":   (n / 2) * fr * (1 - ratio),          # outer race
        "BPFI":   (n / 2) * fr * (1 + ratio),          # inner race
        "BSF":    (D / (2 * d)) * fr * (1 - ratio**2), # ball spin
        "FTF":    (fr / 2) * (1 - ratio),              # cage
    }


def generate_signal(
    fault_type: str = "healthy",
    rpm: float = 1797.0,
    fs: float = 12000.0,
    duration: float = 1.0,
    snr_db: float = 15.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate bearing vibration signal.

    Parameters
    ----------
    fault_type : 'healthy' | 'inner' | 'outer' | 'ball'
    rpm        : shaft speed
    fs         : sampling frequency (Hz)
    duration   : signal length (seconds)
    snr_db     : signal-to-noise ratio in dB
    seed       : RNG seed for reproducibility

    Returns
    -------
    t  : time vector
    x  : acceleration signal (g)
    """
    rng  = np.random.default_rng(seed)
    t    = np.arange(0, duration, 1.0 / fs)
    N    = len(t)
    freqs = fault_frequencies(rpm)

    # ── Structural resonance (bearing housing natural frequency ~3 kHz) ───────
    fn   = 3000.0
    zeta = 0.05
    wd   = fn * np.sqrt(1 - zeta**2)

    # ── Base signal: rotor unbalance harmonics ────────────────────────────────
    x = (
        0.3 * np.sin(2 * np.pi * freqs["shaft"] * t) +
        0.15 * np.sin(2 * np.pi * 2 * freqs["shaft"] * t) +
        0.08 * np.sin(2 * np.pi * 3 * freqs["shaft"] * t)
    )

    # ── Fault impulse train ───────────────────────────────────────────────────
    fault_map = {
        "inner": ("BPFI", 1.0),
        "outer": ("BPFO", 1.2),
        "ball":  ("BSF",  0.7),
    }

    if fault_type in fault_map:
        key, amplitude = fault_map[fault_type]
        f_fault = freqs[key]
        T_fault = 1.0 / f_fault          # period between impacts

        # Generate impulse times with slight jitter (realistic)
        impact_times = np.arange(0, duration, T_fault)
        jitter       = rng.normal(0, T_fault * 0.01, len(impact_times))
        impact_times = impact_times + jitter

        impulse_train = np.zeros(N)
        for ti in impact_times:
            idx = int(ti * fs)
            if 0 <= idx < N:
                impulse_train[idx] = amplitude * rng.uniform(0.8, 1.2)

        # Convolve with structural impulse response (damped sinusoid)
        t_ir  = np.arange(0, 0.01, 1.0 / fs)
        ir    = np.exp(-zeta * 2 * np.pi * fn * t_ir) * np.sin(2 * np.pi * wd * t_ir)
        fault_response = np.convolve(impulse_train, ir, mode="same")
        x += fault_response

    # ── Additive white Gaussian noise ─────────────────────────────────────────
    signal_power = np.mean(x**2)
    noise_power  = signal_power / (10 ** (snr_db / 10))
    noise        = rng.normal(0, np.sqrt(noise_power), N)
    x += noise

    # ── Bandpass filter (500 Hz – 5500 Hz) ───────────────────────────────────
    b, a = butter(4, [500 / (fs / 2), 5500 / (fs / 2)], btype="band")
    x    = filtfilt(b, a, x)

    return t, x.astype(np.float32)


def generate_dataset(
    n_samples: int = 200,
    fs: float = 12000.0,
    window_size: int = 1024,
    rpm: float = 1797.0,
    snr_db: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Generate balanced dataset of windowed vibration segments.

    Returns
    -------
    X      : (n_samples * 4, window_size) — raw time-domain windows
    y      : (n_samples * 4,) — integer labels
    labels : list of class names
    """
    fault_types = ["healthy", "inner", "outer", "ball"]
    X_list, y_list = [], []

    for label_idx, fault_type in enumerate(fault_types):
        for i in range(n_samples):
            _, sig = generate_signal(
                fault_type=fault_type,
                rpm=rpm,
                fs=fs,
                duration=2.0,
                snr_db=snr_db,
                seed=label_idx * 1000 + i,
            )
            # Random window
            rng   = np.random.default_rng(label_idx * 1000 + i)
            start = rng.integers(0, len(sig) - window_size)
            X_list.append(sig[start : start + window_size])
            y_list.append(label_idx)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int32)

    # Shuffle
    rng  = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], fault_types


if __name__ == "__main__":
    X, y, labels = generate_dataset(n_samples=50)
    print(f"Dataset: {X.shape}, Classes: {labels}")
    print(f"Label distribution: { {l: int((y==i).sum()) for i,l in enumerate(labels)} }")
