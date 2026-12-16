import os
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd

# Default dataset path (prioritize env DATASET_PATH -> local algoritma baru/dataset -> workspace dataset)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
_LOCAL_DATASET = os.path.join(BASE_DIR, "dataset", "DEPARO_MASTER_DATA.xlsx")
_ROOT_DATASET = os.path.join(PROJECT_ROOT, "dataset", "DEPARO_MASTER_DATA.xlsx")
DEFAULT_DATASET_PATH = os.getenv("DATASET_PATH") or (_LOCAL_DATASET if os.path.exists(_LOCAL_DATASET) else _ROOT_DATASET)

EXCLUDED_UNITS = {"", "X", "HEAD OFFICE", "KANTOR", "#N/A", "NAN", "NONE"}
EXCLUDED_STATES = {"NO", "REVISI PO", "CANCEL", "CANCELLED"}

# Authentic branch metadata mapping (PO prefix & Legal PT Customer Name)
BRANCH_METADATA: Dict[str, Dict[str, Any]] = {
    "AGORA":               {"id": 1,  "prefix": "PO-8301", "pt": "PT AGORA GENERAL HOSPITAL",             "default_lt": 5.0},
    "AMBON":               {"id": 2,  "prefix": "PO-4005", "pt": "PT AMBON BANGUN NUSA",                  "default_lt": 14.0},
    "BANGKA BELITUNG":     {"id": 3,  "prefix": "PO-1004", "pt": "PT MEGA BUANA BHAKTI",                  "default_lt": 8.5},
    "BANJARMASIN":         {"id": 4,  "prefix": "PO-3004", "pt": "PT SEMBILAN RAKSA DINAMIKA",            "default_lt": 6.5},
    "BAU-BAU":             {"id": 5,  "prefix": "PO-4003", "pt": "PT BINA BAHTERA SEJATI",                "default_lt": 13.0},
    "BOGOR":               {"id": 6,  "prefix": "PO-16",   "pt": "PT TATAKA BUMI KARYA",                  "default_lt": 5.0},
    "CIKARANG":            {"id": 7,  "prefix": "PO-03",   "pt": "PT EAST JAKARTA MEDIKA",                "default_lt": 5.5},
    "KEBON JERUK":         {"id": 8,  "prefix": "PO-02",   "pt": "PT SILOAM INTERNATIONAL HOSPITALS TBK", "default_lt": 2.8},
    "KELAPA DUA":          {"id": 9,  "prefix": "PO-19",   "pt": "PT ARYAMEDIKA TEGUH TUNGGAL",           "default_lt": 4.5},
    "KUPANG":              {"id": 10, "prefix": "PO-5004", "pt": "PT KRISOLIS JAYA MANDIRI CAB. KUPANG",  "default_lt": 12.5},
    "LABUAN BAJO":         {"id": 11, "prefix": "PO-5005", "pt": "PT LINTAS BUANA JAYA",                  "default_lt": 11.0},
    "LIPPO VILLAGE":       {"id": 12, "prefix": "PO-01",   "pt": "PT SILOAM INTERNATIONAL HOSPITALS TBK", "default_lt": 5.0},
    "LIPPO VILLAGE (RSU)": {"id": 13, "prefix": "PO-07",   "pt": "PT SILOAM INTERNATIONAL HOSPITALS TBK", "default_lt": 4.0},
    "LUBUK LINGGAU":       {"id": 14, "prefix": "PO-1005", "pt": "PT LINTANG LAKSANA UTAMA",              "default_lt": 6.8},
    "MAMPANG":             {"id": 15, "prefix": "PO-22",   "pt": "PT SENTRA SEJAHTERA UTAMA",             "default_lt": 4.8},
    "MANADO":              {"id": 16, "prefix": "PO-4001", "pt": "PT SILOAM INTERNATIONAL HOSPITALS TBK", "default_lt": 9.0},
    "MEDAN":               {"id": 17, "prefix": "PO-1003", "pt": "PT GRAMARI PRIMA NUSA",                 "default_lt": 5.5},
    "PAAL DUA":            {"id": 18, "prefix": "PO-4004", "pt": "PT SENTRA SEHAT SEJAHTERA",             "default_lt": 9.8},
    "PALANGKARAYA":        {"id": 19, "prefix": "PO-3003", "pt": "PT SARITAMA MANDIRI ZAMRUD",            "default_lt": 9.5},
    "SOE":                 {"id": 20, "prefix": "PO-5008", "pt": "PT EMEDICAL CENTER INDONESIA",          "default_lt": 13.5},
    "SURABAYA":            {"id": 21, "prefix": "PO-04",   "pt": "PT SILOAM INTERNATIONAL HOSPITALS TBK", "default_lt": 9.0},
    "YOGYAKARTA":          {"id": 22, "prefix": "PO-15",   "pt": "PT TARUNA PERKASA MEGAH",               "default_lt": 7.5},
}

ID_MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "mei": "05", "may": "05", "jun": "06", "jul": "07",
    "agu": "08", "ags": "08", "aug": "08", "sep": "09",
    "okt": "10", "oct": "10", "nov": "11", "des": "12", "dec": "12"
}


def parse_flexible_date(val: Any, no_po: str = "") -> Optional[pd.Timestamp]:
    """
    Mengonversi berbagai format tanggal (Excel Serial Date, Typo 37521, Teks Bahasa Indonesia '01-Des-25' / '12Des-25',
    atau ISO string 'YYYY-MM-DD') menjadi pd.Timestamp.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (datetime, pd.Timestamp)):
        if val.year == 2002 and "2509" in str(no_po):
            return pd.Timestamp("2025-09-22")
        return pd.Timestamp(val).normalize()

    s = str(val).strip()
    if not s or s.upper() in {"#N/A", "DOUBLE", "NAN", "NONE", "NAT"}:
        return None

    # Check if numeric Excel serial date
    try:
        num = float(s)
        if int(round(num)) == 37521:
            return pd.Timestamp("2025-09-22")
        if 40000 <= num <= 55000:
            base = datetime(1899, 12, 30)
            dt = base + timedelta(days=int(round(num)))
            return pd.Timestamp(dt).normalize()
    except ValueError:
        pass

    # Check Indonesian date pattern e.g. '01-Des-25' or '12Des-25'
    m = re.match(r"^(\d{1,2})[-\s/]?([A-Za-z]{3})[-\s/]?(\d{2,4})$", s)
    if m:
        day_str, mon_str, yr_str = m.group(1), m.group(2).lower(), m.group(3)
        if mon_str in ID_MONTH_MAP:
            yr = int(yr_str)
            if yr < 100:
                yr += 2000
            return pd.Timestamp(f"{yr:04d}-{ID_MONTH_MAP[mon_str]}-{int(day_str):02d}")

    # Fallback standard pandas parser
    try:
        dt = pd.to_datetime(s, dayfirst=False, errors="coerce")
        if pd.notna(dt):
            return pd.Timestamp(dt).normalize()
    except Exception:
        pass
    return None


def load_raw_excel(excel_path: str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """
    Membaca sheet 'MASTER DATA PO SILOAM' secara otomatis, mendeteksi posisi baris header
    (baik di Baris 1 seperti DEPARO_MASTER_DATA.xlsx maupun di Baris 5 seperti file lama).
    """
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Dataset file tidak ditemukan di: {excel_path}")

    wb = openpyxl.load_workbook(excel_path, data_only=True, read_only=True)
    sheet_name = "MASTER DATA PO SILOAM" if "MASTER DATA PO SILOAM" in wb.sheetnames else wb.sheetnames[0]
    ws = wb[sheet_name]

    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    if not rows:
        raise ValueError("Sheet Excel kosong.")

    # Auto-detect header row containing 'PO DATE' or 'UNIT'
    header_idx = 0
    for idx, row in enumerate(rows[:10]):
        row_strs = [str(c).strip().upper().replace("\n", " ") if c is not None else "" for c in row]
        if "UNIT" in row_strs and ("PO DATE" in row_strs or "QTY" in row_strs):
            header_idx = idx
            break

    raw_headers = [
        str(c).strip().upper().replace("\n", " ") if c is not None else f"COL_{i}"
        for i, c in enumerate(rows[header_idx])
    ]
    data_rows = rows[header_idx + 1:]
    df = pd.DataFrame(data_rows, columns=raw_headers)
    return df


def clean_po_dataframe(
    raw_df: pd.DataFrame,
    sku_filter: str = "ALL"
) -> pd.DataFrame:
    """
    Membersihkan DataFrame PO sesuai aturan PRD Section 3:
    1. Standarisasi kolom
    2. Filter UNIT (buang 'X', 'HEAD OFFICE', 'KANTOR') & STATE (buang 'No', 'REVISI PO')
    3. Normalisasi PO DATE & DELIVERY DATE
    4. Filter SKU ('ALL', 'HP 107A', 'HP 110A')
    5. Hitung Lead Time aktual (hari)
    """
    df = raw_df.copy()

    # Map alternative column names if passed via JSON
    col_map = {}
    for c in df.columns:
        cu = str(c).strip().upper()
        if cu in {"PO DATE", "PO_DATE", "TANGGAL_PO", "TANGGAL"}:
            col_map[c] = "PO_DATE"
        elif cu in {"NO PO", "NO_PO", "NOMOR_PO"}:
            col_map[c] = "NO_PO"
        elif cu in {"UNIT", "NAMA_CABANG", "CABANG"}:
            col_map[c] = "UNIT"
        elif cu in {"QTY", "QUANTITY", "JUMLAH"}:
            col_map[c] = "QTY"
        elif cu in {"STATE", "STATUS"}:
            col_map[c] = "STATE"
        elif cu in {"DELIVERY DATE", "DELIVERY_DATE", "TANGGAL_KIRIM"}:
            col_map[c] = "DELIVERY_DATE"
        elif cu in {"KETERANGAN", "SKU", "PRODUK"}:
            col_map[c] = "KETERANGAN"

    df = df.rename(columns=col_map)
    for req_col in ["PO_DATE", "UNIT", "QTY"]:
        if req_col not in df.columns:
            raise ValueError(f"Kolom wajib '{req_col}' tidak ditemukan pada data.")

    if "NO_PO" not in df.columns:
        df["NO_PO"] = ""
    if "STATE" not in df.columns:
        df["STATE"] = "Invoice"
    if "DELIVERY_DATE" not in df.columns:
        df["DELIVERY_DATE"] = None
    if "KETERANGAN" not in df.columns:
        df["KETERANGAN"] = "HP 107A Black Original Laser Toner (W1107A)"

    # Clean UNIT & STATE
    df["UNIT"] = df["UNIT"].astype(str).str.strip().str.upper()
    df["UNIT"] = df["UNIT"].replace({"CLINIC SOE": "SOE"})
    df["STATE"] = df["STATE"].fillna("Invoice").astype(str).str.strip()

    df = df[~df["UNIT"].isin(EXCLUDED_UNITS)].copy()
    df = df[~df["STATE"].str.upper().isin(EXCLUDED_STATES)].copy()

    # Clean numeric QTY
    df["QTY"] = pd.to_numeric(df["QTY"], errors="coerce")
    df = df[df["QTY"].notna() & (df["QTY"] > 0)].copy()
    df["QTY"] = df["QTY"].astype(int)

    # Parse dates
    df["PO_DATE_DT"] = [
        parse_flexible_date(d, p) for d, p in zip(df["PO_DATE"], df["NO_PO"])
    ]
    df = df[df["PO_DATE_DT"].notna()].copy()

    df["DELIVERY_DATE_DT"] = [
        parse_flexible_date(d, p) for d, p in zip(df["DELIVERY_DATE"], df["NO_PO"])
    ]

    # Classify SKU ('HP 107A' vs 'HP 110A')
    df["KETERANGAN"] = df["KETERANGAN"].fillna("HP 107A Black Original Laser Toner (W1107A)").astype(str).str.strip()
    df["SKU_CODE"] = np.where(df["KETERANGAN"].str.upper().str.contains("110A"), "HP 110A", "HP 107A")

    sku_f = sku_filter.strip().upper()
    if sku_f in {"HP 107A", "107A"}:
        df = df[df["SKU_CODE"] == "HP 107A"].copy()
    elif sku_f in {"HP 110A", "110A"}:
        df = df[df["SKU_CODE"] == "HP 110A"].copy()

    # Compute empirical Lead Time (in days)
    raw_lt = (df["DELIVERY_DATE_DT"] - df["PO_DATE_DT"]).dt.days
    df["LEAD_TIME_DAYS"] = np.where((raw_lt >= 0) & (raw_lt <= 45), raw_lt, np.nan)

    df["YEAR_MONTH"] = df["PO_DATE_DT"].dt.strftime("%Y-%m")
    df["MONTH_START"] = pd.to_datetime(df["YEAR_MONTH"] + "-01")

    df = df.sort_values(["PO_DATE_DT", "UNIT"]).reset_index(drop=True)
    return df


def build_hierarchical_matrices(
    clean_df: pd.DataFrame,
    force_include_last_month: bool = True
) -> Dict[str, Any]:
    """
    Memisahkan Completed Months vs bulan kalender aktif (kecuali force_include_last_month=True), lalu membentuk:
    - national_monthly_df: Deret waktu bulanan Nasional (Top-Level)
    - branch_monthly_matrix: Matriks [Bulan x 22 Cabang] dengan imputasi 0 untuk bulan tanpa PO
    - branch_stats: Statistik historis & rata-rata Lead Time tiap cabang
    - ongoing_month_info: Ringkasan realisasi bulan berjalan (jika ada)
    """
    if clean_df.empty:
        raise ValueError("Data bersih kosong setelah proses filtering.")

    max_date: pd.Timestamp = clean_df["PO_DATE_DT"].max()
    last_ym = max_date.strftime("%Y-%m")
    current_ym = datetime.utcnow().strftime("%Y-%m")

    # A calendar month still in progress is excluded from training, regardless of day-of-month.
    is_last_month_complete = force_include_last_month or last_ym < current_ym

    ongoing_df = pd.DataFrame()
    if not is_last_month_complete:
        ongoing_df = clean_df[clean_df["YEAR_MONTH"] == last_ym].copy()
        train_df = clean_df[clean_df["YEAR_MONTH"] < last_ym].copy()
    else:
        train_df = clean_df.copy()

    min_month = train_df["MONTH_START"].min()
    max_month = train_df["MONTH_START"].max()
    full_month_index = pd.date_range(start=min_month, end=max_month, freq="MS")
    full_ym_list = [d.strftime("%Y-%m") for d in full_month_index]

    # Ensure all 22 canonical branches exist in the matrix
    all_branches = sorted(list(set(BRANCH_METADATA.keys()) | set(clean_df["UNIT"].unique())))

    pivot = (
        train_df.groupby(["YEAR_MONTH", "UNIT"])["QTY"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=full_ym_list, columns=all_branches, fill_value=0)
        .astype(float)
    )

    national_series = pivot.sum(axis=1)
    national_po_counts = (
        train_df.groupby("YEAR_MONTH")["QTY"]
        .count()
        .reindex(full_ym_list, fill_value=0)
        .astype(int)
    )
    active_branch_counts = (pivot > 0).sum(axis=1).astype(int)

    national_monthly_df = pd.DataFrame({
        "year_month": full_ym_list,
        "month_start": full_month_index,
        "total_qty": national_series.values,
        "po_count": national_po_counts.values,
        "active_branches": active_branch_counts.values
    })

    # Compute branch-level statistics (PO count, total qty, zero months, std demand, avg lead time)
    branch_po_counts = train_df.groupby("UNIT")["QTY"].count().to_dict()
    branch_lt_series = clean_df.groupby("UNIT")["LEAD_TIME_DAYS"].mean().to_dict()
    total_months_count = len(full_ym_list)

    branch_stats: Dict[str, Dict[str, Any]] = {}
    for idx, b in enumerate(all_branches, start=1):
        meta = BRANCH_METADATA.get(b, {
            "id": idx,
            "prefix": "PO-00",
            "pt": "PT SILOAM INTERNATIONAL HOSPITALS TBK",
            "default_lt": 7.0
        })
        b_series = pivot[b]
        zero_months = int((b_series == 0).sum())
        avg_lt = float(branch_lt_series.get(b, np.nan))
        if np.isnan(avg_lt) or avg_lt <= 0:
            avg_lt = float(meta["default_lt"])

        branch_stats[b] = {
            "branch_id": int(meta["id"]),
            "branch_name": b,
            "po_prefix": meta["prefix"],
            "customer_pt": meta["pt"],
            "historical_po_count": int(branch_po_counts.get(b, 0)),
            "historical_total_qty": int(round(float(b_series.sum()))),
            "zero_demand_months": zero_months,
            "total_completed_months": total_months_count,
            "intermittency_pct": round((zero_months / max(total_months_count, 1)) * 100.0, 2),
            "monthly_mean_demand": round(float(b_series.mean()), 2),
            "monthly_std_demand": round(float(b_series.std(ddof=0)), 2),
            "avg_lead_time_days": round(avg_lt, 2),
        }

    ongoing_info = None
    if not ongoing_df.empty:
        ongoing_info = {
            "year_month": last_ym,
            "last_transaction_date": max_date.strftime("%Y-%m-%d"),
            "po_count_so_far": int(len(ongoing_df)),
            "realized_qty_so_far": int(ongoing_df["QTY"].sum()),
            "active_branches_so_far": int(ongoing_df["UNIT"].nunique())
        }

    return {
        "clean_df": clean_df,
        "train_df": train_df,
        "national_monthly_df": national_monthly_df,
        "branch_monthly_matrix": pivot,
        "branch_stats": branch_stats,
        "all_branches": all_branches,
        "completed_months_list": full_ym_list,
        "min_po_date": clean_df["PO_DATE_DT"].min().strftime("%Y-%m-%d"),
        "max_po_date": max_date.strftime("%Y-%m-%d"),
        "ongoing_month_info": ongoing_info
    }


def append_po_to_excel(record: Dict[str, Any], excel_path: str = DEFAULT_DATASET_PATH) -> Dict[str, Any]:
    """
    Menambahkan 1 transaksi PO baru dari form Website langsung ke file Excel master (DEPARO_MASTER_DATA.xlsx)
    agar data tersimpan permanen untuk re-training berikutnya.
    """
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"File dataset tidak ditemukan: {excel_path}")

    po_dt = parse_flexible_date(record.get("po_date"))
    if po_dt is None:
        raise ValueError(f"Format po_date tidak valid: {record.get('po_date')}")

    unit = str(record.get("unit", "")).strip().upper()
    if unit in EXCLUDED_UNITS:
        raise ValueError(f"Nama unit '{unit}' tidak valid atau dikecualikan.")

    meta = BRANCH_METADATA.get(unit, {"prefix": "PO-01", "pt": "PT SILOAM INTERNATIONAL HOSPITALS TBK", "default_lt": 5.0})
    del_dt = parse_flexible_date(record.get("delivery_date"))
    if del_dt is None:
        del_dt = po_dt + timedelta(days=int(round(meta["default_lt"])))

    qty = int(record.get("qty", 0))
    if qty <= 0:
        raise ValueError("Qty harus lebih besar dari 0.")

    state = str(record.get("state", "On Proses")).strip()
    keterangan = str(record.get("keterangan", "HP 107A Black Original Laser Toner (W1107A)")).strip()
    no_po = str(record.get("no_po", "")).strip()

    wb = openpyxl.load_workbook(excel_path)
    ws1 = wb["MASTER DATA PO SILOAM"] if "MASTER DATA PO SILOAM" in wb.sheetnames else wb.active

    next_no = ws1.max_row
    base_excel = datetime(1899, 12, 30)
    po_serial = (po_dt.to_pydatetime() - base_excel).days
    del_serial = (del_dt.to_pydatetime() - base_excel).days

    ws1.append([next_no, po_serial, no_po, unit, qty, state, del_serial, keterangan])

    if state.upper() == "INVOICE" and "DATA INVOICE" in wb.sheetnames:
        ws2 = wb["DATA INVOICE"]
        inv_seq = ws2.max_row + 310
        no_inv = f"BSS-{del_dt.strftime('%y%m')}.{inv_seq % 9999:04d}.{43974000 + inv_seq}"
        lunas_val = float(qty) * 321900.0
        ws2.append([no_po, no_inv, meta["pt"], unit, del_serial, qty, lunas_val])

    wb.save(excel_path)
    wb.close()

    return {
        "no": next_no,
        "po_date": po_dt.strftime("%Y-%m-%d"),
        "no_po": no_po,
        "unit": unit,
        "qty": qty,
        "state": state,
        "delivery_date": del_dt.strftime("%Y-%m-%d"),
        "keterangan": keterangan
    }
