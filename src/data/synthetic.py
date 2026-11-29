"""Generate fake flows in the CIC-IDS2017 file format, for tests and smoke runs only.

The zip contains a marker file that the pipeline turns into `synthetic: true`. Plots and the
dashboard use it to label their output, so fake results can't pass for real ones.

    python -m src.data.synthetic
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import resolve
from src.data.clean import SYNTHETIC_MARKER

# label: (rows, log packet count, log packet size, log gap, port)
PROFILES = {
    "BENIGN": (3000, 2.2, 5.2, 9.0, None),
    "DoS Hulk": (700, 2.0, 5.9, 10.5, 80),
    "DDoS": (700, 1.7, 5.6, 11.0, 80),
    "PortScan": (700, 0.7, 1.5, 4.5, None),
    "FTP-Patator": (400, 2.3, 3.2, 11.5, 21),
    "SSH-Patator": (300, 2.9, 4.6, 11.0, 22),
    "Web Attack \x96 XSS": (300, 2.5, 4.4, 12.0, 80),
    "Bot": (250, 1.6, 4.8, 7.5, 8080),
    "Infiltration": (24, 3.4, 5.4, 12.0, 444),
    "Heartbleed": (11, 5.0, 7.0, 10.0, 444),
}


def _stats(rng: np.random.Generator, mean: np.ndarray, spread: float = 0.6) -> dict[str, np.ndarray]:
    low = mean * rng.uniform(1 - spread, 1, len(mean))
    high = mean * (1 + rng.exponential(spread, len(mean)))
    return {"Min": low, "Mean": mean, "Max": high, "Std": (high - low) / 4}


def _flows(rng: np.random.Generator, label: str) -> pd.DataFrame:
    n, log_count, log_size, log_gap, port = PROFILES[label]
    fwd_n = np.ceil(rng.lognormal(log_count, 0.5, n))
    bwd_n = np.ceil(fwd_n * rng.uniform(0.3, 1.5, n))
    fwd, bwd = (_stats(rng, rng.lognormal(log_size + s, 0.5, n)) for s in (0, 0.4))
    gaps = {d: _stats(rng, rng.lognormal(log_gap, 0.8, n)) for d in ("Flow", "Fwd", "Bwd")}
    total = fwd_n + bwd_n
    duration = gaps["Flow"]["Mean"] * total
    fwd_bytes, bwd_bytes = fwd_n * fwd["Mean"], bwd_n * bwd["Mean"]
    size_min = np.minimum(fwd["Min"], bwd["Min"])
    size_max = np.maximum(fwd["Max"], bwd["Max"])
    size_mean = (fwd_bytes + bwd_bytes) / total
    size_std = (size_max - size_min) / 4
    seconds = duration / 1e6

    cols: dict[str, np.ndarray] = {
        " Destination Port": rng.integers(1, 65535, n) if port is None else np.full(n, port),
        " Flow Duration": duration,
        " Total Fwd Packets": fwd_n,
        " Total Backward Packets": bwd_n,
        "Total Length of Fwd Packets": fwd_bytes,
        " Total Length of Bwd Packets": bwd_bytes,
    }
    for d, s in (("Fwd", fwd), ("Bwd", bwd)):
        cols |= {f" {d} Packet Length {k}": v for k, v in s.items()}
    cols |= {"Flow Bytes/s": (fwd_bytes + bwd_bytes) / seconds, " Flow Packets/s": total / seconds}
    for d, s in gaps.items():
        cols |= {f" {d} IAT {k}": v for k, v in s.items()}
        if d != "Flow":
            cols[f"{d} IAT Total"] = s["Mean"] * (fwd_n if d == "Fwd" else bwd_n)
    cols |= {"Fwd PSH Flags": rng.integers(0, 2, n), " Bwd PSH Flags": np.zeros(n)}
    cols |= {f" {d} URG Flags": np.zeros(n) for d in ("Fwd", "Bwd")}
    cols |= {" Fwd Header Length": fwd_n * 20, " Bwd Header Length": bwd_n * 20}
    cols |= {"Fwd Packets/s": fwd_n / seconds, " Bwd Packets/s": bwd_n / seconds}
    cols |= {
        " Min Packet Length": size_min,
        " Max Packet Length": size_max,
        " Packet Length Mean": size_mean,
        " Packet Length Std": size_std,
        " Packet Length Variance": size_std**2,
    }
    for flag in ("FIN", " SYN", " RST", " PSH", " ACK", " URG", " CWE", " ECE"):
        cols[f"{flag} Flag Count"] = rng.binomial(1, 0.3, n)
    cols |= {
        " Down/Up Ratio": np.floor(bwd_n / fwd_n),
        " Average Packet Size": size_mean,
        " Avg Fwd Segment Size": fwd["Mean"],
        " Avg Bwd Segment Size": bwd["Mean"],
        " Fwd Header Length.1": fwd_n * 20,
    }
    for d in ("Fwd", " Bwd"):
        for k in ("Avg Bytes/Bulk", "Avg Packets/Bulk", "Avg Bulk Rate"):
            cols[f"{d} {k}"] = np.zeros(n)
    cols |= {
        "Subflow Fwd Packets": fwd_n,
        " Subflow Fwd Bytes": fwd_bytes,
        " Subflow Bwd Packets": bwd_n,
        " Subflow Bwd Bytes": bwd_bytes,
        "Init_Win_bytes_forward": rng.choice([8192, 29200, 65535], n),
        " Init_Win_bytes_backward": rng.choice([-1, 235, 28960], n),
        " act_data_pkt_fwd": np.floor(fwd_n * 0.6),
        " min_seg_size_forward": rng.choice([20, 32], n),
    }
    for d in ("Active", "Idle"):
        cols |= {f" {d} {k}": v for k, v in _stats(rng, rng.lognormal(10, 1, n)).items()}
    cols[" Label"] = np.full(n, label)
    return pd.DataFrame(cols)


def write_synthetic_zip(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    flows = pd.concat([_flows(rng, label) for label in PROFILES], ignore_index=True)
    flows = flows.sample(frac=1, random_state=seed).reset_index(drop=True)
    # Include the flaws of the real files: infinite and missing values, and exact duplicates.
    flows.loc[:4, "Flow Bytes/s"] = np.inf
    flows.loc[5:9, "Flow Bytes/s"] = np.nan
    flows = pd.concat([flows, flows.iloc[100:150]], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    half = len(flows) // 2
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(SYNTHETIC_MARKER, "Generated by src/data/synthetic.py. Not real traffic.\n")
        for name, part in (("day1.csv", flows[:half]), ("day2.csv", flows[half:])):
            buffer = io.StringIO()
            part.to_csv(buffer, index=False)
            archive.writestr(f"MachineLearningCVE/{name}", buffer.getvalue().encode("latin-1"))
    return path


if __name__ == "__main__":
    print(f"wrote {write_synthetic_zip(resolve('data/raw/synthetic.zip'))}")
