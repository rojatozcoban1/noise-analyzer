import numpy as np

EPS = 1e-9

def rms_dbfs(x: np.ndarray) -> float:
    x = x.astype(np.float32)
    rms = np.sqrt(np.mean(x * x) + EPS)
    return float(20 * np.log10(rms + EPS))

def peak_dbfs(x: np.ndarray) -> float:
    x = x.astype(np.float32)
    peak = np.max(np.abs(x)) + EPS
    return float(20 * np.log10(peak))
