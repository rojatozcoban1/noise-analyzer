import csv
from datetime import datetime

def default_csv_name(prefix="noise_log"):
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

def write_csv_header(fp):
    w = csv.writer(fp)
    w.writerow(["t_sec", "rms_dbfs", "peak_dbfs", "max_abs", "overflow"])

def append_csv_rows(fp, rows):
    w = csv.writer(fp)
    w.writerows(rows)

def read_csv(path):
    t, rms, peak = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            t.append(float(row["t_sec"]))
            rms.append(float(row["rms_dbfs"]))
            peak.append(float(row["peak_dbfs"]))
    return t, rms, peak
