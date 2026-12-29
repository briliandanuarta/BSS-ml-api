"""Jalur sinkronisasi web Next.js + Supabase untuk `POST /api/v1/sync-predict`.

- Forecast mingguan    -> hasil bulanan TopDownForecastingEngine (model.py) yang dibagi per minggu
- Pemilihan model      -> model dengan WAPE uji terendah untuk setiap produk (lihat chosen_model)
- Pareto, SS, dan ROP  -> compute_pareto_and_inventory_plan (inventory.py), rumus yang sama dengan
                          /api/v1/predict dan /api/v1/dashboard
- Lead time per cabang -> selisih tanggal PO dan tanggal kirim/terima pada database
- Format hasil         -> lib/ml/railway-client.ts (validateSnapshot) + migration 020

Produk yang riwayat bulanannya belum cukup untuk model ML memakai moving average 8 minggu.
Wilayah cabang hanya dipakai untuk pengelompokan laporan, bukan untuk menentukan kelas Pareto.
"""
from __future__ import annotations

import calendar
import math
import os
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .data_processor import BRANCH_METADATA, EXCLUDED_UNITS, build_hierarchical_matrices, clean_po_dataframe
from .inventory import classify_abc, compute_pareto_and_inventory_plan
from .model import TopDownForecastingEngine
from .supabase_source import _all, _request

# --- Konstanta yang sama dengan web -------------------------------------------------
OPERATIONAL = "USAGE"
RESEARCH = "RETURNED"
DEMAND_SOURCES = ("USAGE", "RETURNED", "PURCHASE_ORDER_HISTORY", "TONER_BALIKAN")
EXCLUDED_PO_STATES = {"NO", "REVISI PO", "CANCEL", "CANCELLED"}
DEFAULT_ABC_THRESHOLDS = {"A": 80.0, "B": 95.0}
DEFAULT_SERVICE_LEVELS = {"A": 0.95, "B": 0.90, "C": 0.85}
MAX_LEAD_TIME_DAYS = 45  # sama dengan clean_po_dataframe
STATUSES = ("AMAN", "PERLU DIPANTAU", "SEGERA ORDER", "STOCKOUT RISK", "OVERSTOCK")
ML_MODELS = ("hybrid_xgboost", "pure_xgboost", "random_forest", "ridge_regression")
ML_MIN_COMPLETED_MONTHS = 18  # Hybrid ML butuh lag 3 bulan + jendela walk-forward 12 bulan.

BRANCH_REGIONS = [
    {"key": "JABODETABEK", "label": "Jabodetabek"},
    {"key": "JAVA_OUTSIDE_JABODETABEK", "label": "Pulau Jawa di luar Jabodetabek"},
    {"key": "OUTSIDE_JAVA", "label": "Di luar Pulau Jawa"},
]
JABODETABEK_TERMS = [
    "JABODETABEK", "JAKARTA", "DKI", "BOGOR", "DEPOK", "TANGERANG", "TANGSEL", "TANGERANG SELATAN",
    "BEKASI", "CIKARANG", "CIBITUNG", "CIBUBUR", "SERPONG", "BSD", "KARAWACI", "KELAPA DUA", "KEBON JERUK",
    "LIPPO VILLAGE", "MAMPANG", "AGORA", "KANTOR", "OFFICE", "HEAD OFFICE", "KANTOR PUSAT", "HQ",
]
JAVA_TERMS = [
    "BANTEN", "SERANG", "CILEGON", "PANDEGLANG", "LEBAK", "BANDUNG", "CIMAHI", "CIREBON", "SUKABUMI",
    "TASIKMALAYA", "GARUT", "CIANJUR", "SUMEDANG", "PURWAKARTA", "KARAWANG", "SUBANG", "INDRAMAYU",
    "MAJALENGKA", "KUNINGAN", "BANJAR", "SEMARANG", "SOLO", "SURAKARTA", "YOGYAKARTA", "JOGJA",
    "MAGELANG", "PEKALONGAN", "TEGAL", "PURWOKERTO", "CILACAP", "KEBUMEN", "KUDUS", "JEPARA", "PATI",
    "KLATEN", "BOYOLALI", "SALATIGA", "WONOGIRI", "SURABAYA", "MALANG", "SIDOARJO", "GRESIK", "KEDIRI",
    "BLITAR", "JEMBER", "BANYUWANGI", "MADIUN", "MOJOKERTO", "PASURUAN", "PROBOLINGGO", "TUBAN",
    "LAMONGAN", "BOJONEGORO", "PONOROGO", "PACITAN", "BONDOWOSO", "SITUBONDO", "LUMAJANG", "TRENGGALEK",
    "TULUNGAGUNG", "NGANJUK", "MAGETAN", "NGAWI", "JAWA BARAT", "JAWA TENGAH", "JAWA TIMUR", "JABAR", "JATENG", "JATIM",
]


# --- Utilitas yang meniru perilaku JavaScript --------------------------------------
def js_round2(value: float) -> float:
    """Math.round(value * 100) / 100 (pembulatan setengah ke atas, bukan banker's rounding)."""
    return math.floor(float(value) * 100 + 0.5) / 100


def today_utc() -> date:
    return datetime.now(timezone.utc).date()


def week_start(value: date) -> date:
    return value - timedelta(days=value.weekday())


def to_date(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def is_demand_proxy(product: Optional[Dict[str, Any]]) -> bool:
    if not product:
        return False
    sku = str(product.get("sku") or "").upper()
    desc = str(product.get("source_description") or "").lower()
    return sku.startswith("RETURNED-PROXY-") or "proxy kategori" in desc


def canonical_branch(name: Any) -> str:
    """Nama cabang yang dipakai model (sama dengan clean_po_dataframe)."""
    text = str(name or "").strip().upper()
    return "SOE" if text == "CLINIC SOE" else text


def _normalize_region_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", value)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).upper()
    return re.sub(r"[^A-Z0-9]+", " ", text).strip()


def classify_branch_region(branch_name: str) -> Dict[str, str]:
    name = f" {_normalize_region_text(branch_name)} "
    if any(f" {_normalize_region_text(term)} " in name for term in JABODETABEK_TERMS):
        return BRANCH_REGIONS[0]
    if any(f" {_normalize_region_text(term)} " in name for term in JAVA_TERMS):
        return BRANCH_REGIONS[1]
    return BRANCH_REGIONS[2]


# --- Pembacaan data (hanya baca) ----------------------------------------------------
def _usage_rows(transaction_type: str) -> List[Dict[str, Any]]:
    return _all("usage_transactions", "id,product_id,branch_id,transaction_date,quantity,transaction_type,source_category", {
        "transaction_type": f"eq.{transaction_type}", "reversed_at": "is.null",
    })


PO_MASTER_SHEET = "MASTER DATA PO SILOAM"


def latest_po_dataset() -> Optional[Dict[str, Any]]:
    """Impor master data PO terbaru yang benar-benar dipromosikan (imported_rows > 0)."""
    batches = [b for b in _all("dataset_import_batches", "id,file_name,status,imported_rows,completed_at,metadata")
               if b.get("status") == "IMPORTED" and int(b.get("imported_rows") or 0) > 0
               and PO_MASTER_SHEET in ((b.get("metadata") or {}).get("sheets") or [])]
    return max(batches, key=lambda b: str(b.get("completed_at") or "")) if batches else None


def _valid_po_rows() -> List[Dict[str, Any]]:
    """Riwayat PO hanya dari dataset master PO terbaru, agar model tidak bercampur dengan dataset lama."""
    rows = _all("purchase_orders", "id,product_id,branch_id,po_date,delivery_date,quantity,state,source_row_id", {"po_date": "not.is.null"})
    dataset = latest_po_dataset()
    allowed: Optional[set] = None
    if dataset:
        allowed = {r["id"] for r in _all("dataset_staging_rows", "id", {"batch_id": f"eq.{dataset['id']}", "source_sheet": f"eq.{PO_MASTER_SHEET}"})}
    valid = []
    for row in rows:
        if allowed is not None and row.get("source_row_id") and row["source_row_id"] not in allowed:
            continue
        try:
            quantity = float(row.get("quantity") or 0)
        except (TypeError, ValueError):
            continue
        state = str(row.get("state") or "").strip().upper()
        if row.get("po_date") and row.get("product_id") and row.get("branch_id") and quantity > 0 and state not in EXCLUDED_PO_STATES:
            valid.append({"id": row["id"], "product_id": row["product_id"], "branch_id": row["branch_id"],
                          "transaction_date": row["po_date"], "delivery_date": row.get("delivery_date"), "quantity": quantity, "transaction_type": "PURCHASE_ORDER_HISTORY",
                          "state": row.get("state")})
    return valid


def _has_forecastable(rows: List[Dict[str, Any]]) -> bool:
    return any(r.get("product_id") and r.get("branch_id") and r.get("transaction_date") and float(r.get("quantity") or 0) > 0 for r in rows)


def _ml_ready(rows: List[Dict[str, Any]]) -> bool:
    """Ada minimal satu produk dengan riwayat bulanan lengkap yang cukup untuk Hybrid XGBoost."""
    today = today_utc()
    mapped = _mapped_rows(rows, week_start(today))
    by_product: Dict[str, List[Dict[str, Any]]] = {}
    for row in mapped:
        by_product.setdefault(str(row["product_id"]), []).append(row)
    return any(_completed_months(items, today) >= ML_MIN_COMPLETED_MONTHS for items in by_product.values())


def select_demand_source(override: Optional[str] = None) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Pemilihan sumber demand:
    1. USAGE bila riwayatnya sudah cukup untuk Hybrid XGBoost.
    2. Riwayat PO (dataset master terbaru) bila USAGE belum cukup -> forecast memakai XGBoost.
    3. USAGE dengan moving average bila PO kosong, lalu toner balikan.
    Nama metode tetap diawali sumbernya sehingga web mendeteksi sumber yang benar.
    """
    if override == "PURCHASE_ORDER_HISTORY":
        return "PURCHASE_ORDER_HISTORY", _valid_po_rows()
    if override in ("TONER_BALIKAN", "RETURNED"):
        return override, _usage_rows(RESEARCH)
    if override == "USAGE":
        return "USAGE", _usage_rows(OPERATIONAL)

    usage = _usage_rows(OPERATIONAL)
    if _has_forecastable(usage) and _ml_ready(usage):
        return "USAGE", usage
    po_rows = _valid_po_rows()
    if po_rows:
        return "PURCHASE_ORDER_HISTORY", po_rows
    if _has_forecastable(usage):
        return "USAGE", usage
    returned = _usage_rows(RESEARCH)
    if returned:
        return "TONER_BALIKAN", returned
    return "USAGE", []


def _mapped_rows(rows: List[Dict[str, Any]], current_week: date) -> List[Dict[str, Any]]:
    mapped = []
    for row in rows:
        day = to_date(row.get("transaction_date"))
        if row.get("product_id") is None or row.get("branch_id") is None or day is None:
            continue
        if week_start(day) >= current_week:
            continue
        mapped.append({**row, "_date": day, "quantity": float(row.get("quantity") or 0)})
    return mapped


# --- Forecast ------------------------------------------------------------------------
def moving_average_points(mapped: List[Dict[str, Any]], source: str, horizon_weeks: int, lookback_weeks: int) -> Tuple[List[Dict[str, Any]], date]:
    """Port langsung forecast moving average web (tanpa baris rekonsiliasi PRODUCT)."""
    latest = max(row["_date"] for row in mapped)
    last_week = week_start(latest)
    first_week = last_week - timedelta(weeks=lookback_weeks - 1)
    grouped: Dict[Tuple[str, str], List[float]] = {}
    for row in mapped:
        week = week_start(row["_date"])
        if week < first_week or week > last_week:
            continue
        index = (week - first_week).days // 7
        key = (str(row["product_id"]), str(row["branch_id"]))
        grouped.setdefault(key, [0.0] * lookback_weeks)[index] += row["quantity"]
    method = f"{source}_MOVING_AVERAGE_{lookback_weeks}W"
    points = []
    for (product_id, branch_id), values in grouped.items():
        average = sum(values) / len(values)
        for step in range(1, horizon_weeks + 1):
            points.append({
                "product_id": product_id, "branch_id": branch_id,
                "forecast_date": (last_week + timedelta(weeks=step)).isoformat(),
                "forecast_quantity": js_round2(average), "forecast_method": method,
                "hierarchy_level": "PRODUCT_BRANCH", "horizon_days": step * 7,
            })
    return points, last_week


def reconcile_product_level(points: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Satu baris PRODUCT per produk & tanggal = jumlah semua baris PRODUCT_BRANCH (sama seperti web).
    Bila sebagian cabang memakai model ML dan sisanya moving average, metode PRODUCT mengikuti model ML.
    """
    totals: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    for point in points:
        if point["branch_id"] is None:
            continue
        key = (point["product_id"], point["forecast_date"], point["horizon_days"])
        item = totals.setdefault(key, {"quantity": 0.0, "methods": set()})
        item["quantity"] += point["forecast_quantity"]
        item["methods"].add(point["forecast_method"])
    result = [p for p in points if p["branch_id"] is not None]
    for (product_id, forecast_date, horizon), item in totals.items():
        methods = sorted(item["methods"])
        method = next((m for m in methods if "MOVING_AVERAGE" not in m), methods[0])
        result.append({"product_id": product_id, "branch_id": None, "forecast_date": forecast_date,
                       "forecast_quantity": js_round2(item["quantity"]), "forecast_method": method,
                       "hierarchy_level": "PRODUCT", "horizon_days": horizon})
    return result


def _completed_months(rows: List[Dict[str, Any]], today: date) -> int:
    current_month = today.strftime("%Y-%m")
    months = sorted({row["_date"].strftime("%Y-%m") for row in rows if row["_date"].strftime("%Y-%m") < current_month})
    if not months:
        return 0
    first, last = date.fromisoformat(months[0] + "-01"), date.fromisoformat(months[-1] + "-01")
    return (last.year - first.year) * 12 + last.month - first.month + 1


def chosen_model(best_model_key: str) -> str:
    """Model terbaik hasil evaluasi, kecuali FORECAST_MODEL diisi salah satu nama pada ML_MODELS."""
    configured = os.getenv("FORECAST_MODEL", "auto").strip().lower()
    if configured in ML_MODELS:
        return configured
    if configured not in ("", "auto"):
        raise RuntimeError(f"FORECAST_MODEL tidak dikenal: {configured}. Pilihan: auto, {', '.join(ML_MODELS)}.")
    return best_model_key


def product_matrices(rows: List[Dict[str, Any]], branch_names: Dict[str, str]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Matriks bulanan nasional dan per cabang untuk satu produk, beserta peta nama cabang ke id Supabase."""
    name_to_branch: Dict[str, str] = {}
    records = []
    for row in rows:
        name = canonical_branch(branch_names.get(str(row["branch_id"])))
        if not name or name in EXCLUDED_UNITS:
            continue
        name_to_branch[name] = str(row["branch_id"])
        records.append({"PO_DATE": row["_date"].isoformat(), "UNIT": name, "QTY": row["quantity"], "STATE": "Invoice",
                        "NO_PO": str(row.get("id") or ""), "DELIVERY_DATE": row["_date"].isoformat()})  # lead time dihitung di branch_lead_times
    clean = clean_po_dataframe(pd.DataFrame(records), sku_filter="ALL")
    current_month = today_utc().strftime("%Y-%m")
    only_current_month = bool((clean["YEAR_MONTH"] >= current_month).all())
    return build_hierarchical_matrices(clean, force_include_last_month=only_current_month), name_to_branch


def ml_points_for_product(product_id: str, matrices: Dict[str, Any], name_to_branch: Dict[str, str], source: str,
                          forecast_dates: List[date]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set, Dict[str, Any]]:
    """
    Forecast ML (top-down bulanan -> cabang) yang diubah ke baris mingguan format web.
    Nilai terakhir adalah prediksi bulanan pada bulan forecast pertama, dipakai untuk SS dan ROP.
    """
    engine = TopDownForecastingEngine()
    summary = engine.train_and_evaluate(national_monthly_df=matrices["national_monthly_df"],
                                        branch_monthly_matrix=matrices["branch_monthly_matrix"],
                                        test_months=4, weight_window_months=6)
    model_key = chosen_model(summary["best_model_key"])
    months_needed = len({d.strftime("%Y-%m") for d in forecast_dates}) + 2
    prediction = engine.predict_future(horizon=months_needed, model_type=model_key, weight_window_months=6)
    by_month = {item["target_month"]: item for item in prediction["forecasts"]}
    ordered = [by_month[key] for key in sorted(by_month)]

    method = f"{source}_{model_key.upper()}"
    points = []
    covered: set = set()
    for step, forecast_date in enumerate(forecast_dates, start=1):
        month = forecast_date.strftime("%Y-%m")
        plan = by_month.get(month) or (ordered[0] if month < ordered[0]["target_month"] else ordered[-1])
        days_in_month = calendar.monthrange(forecast_date.year, forecast_date.month)[1]
        for name, monthly_qty in plan["branch_predictions"].items():
            branch_id = name_to_branch.get(str(name).upper())
            if not branch_id:
                continue  # cabang kanonik dataset Excel yang tidak ada di Supabase
            covered.add(branch_id)
            points.append({"product_id": product_id, "branch_id": branch_id, "forecast_date": forecast_date.isoformat(),
                           "forecast_quantity": js_round2(float(monthly_qty) * 7 / days_in_month), "forecast_method": method,
                           "hierarchy_level": "PRODUCT_BRANCH", "horizon_days": step * 7})

    first_month = forecast_dates[0].strftime("%Y-%m")
    first_plan = by_month.get(first_month) or (ordered[0] if first_month < ordered[0]["target_month"] else ordered[-1])

    accuracy = []
    for item in summary["model_comparison"]:
        tests = item["test_predictions"]
        if not tests:
            continue
        test_from, last_month = tests[0]["year_month"], tests[-1]["year_month"]
        last_day = calendar.monthrange(int(last_month[:4]), int(last_month[5:7]))[1]
        metrics, audit = item["national_metrics"], item.get("overfit_audit", {})
        actual_series = [float(t["actual_qty"]) for t in tests]
        forecast_series = [float(t["predicted_qty"]) for t in tests]
        scored = error_metrics(actual_series, forecast_series)  # rumus metrics.ts web, per bulan uji
        accuracy.append({
            "product_id": product_id, "branch_id": None,
            "period_start": f"{test_from}-01", "period_end": f"{last_month}-{last_day:02d}",
            "actual_quantity": round(sum(actual_series), 2),
            "forecast_quantity": round(sum(forecast_series), 2),
            "mae": scored["mae"], "rmse": scored["rmse"], "mape": scored["mape"],
            "actual": actual_series, "forecast": forecast_series,
            "forecast_method": f"{source}_{str(item['model_key']).upper()}",
            "wape_pct": metrics.get("wape_pct"), "r2_score": metrics.get("r2_score"),
            "mase": audit.get("walk_forward_mase"), "overfit_ratio": audit.get("rmse_overfit_ratio"), "overfit_status": audit.get("status"),
        })
    return points, accuracy, covered, first_plan


# --- Pareto, safety stock, dan reorder point (inventory.py) ----------------------------
def _region_of(branch_name: str, configured: Optional[str]) -> Dict[str, str]:
    return next((r for r in BRANCH_REGIONS if r["key"] == configured), None) or classify_branch_region(branch_name)


def demand_pareto(rows: List[Dict[str, Any]], branches: List[Dict[str, Any]], abc_thresholds: Optional[Dict[str, float]] = None,
                  service_levels: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
    """Kelas Pareto ABC cabang dari volume permintaan semua produk (kumulatif 80/15/5)."""
    thresholds = abc_thresholds or DEFAULT_ABC_THRESHOLDS
    levels = service_levels or DEFAULT_SERVICE_LEVELS
    totals: Dict[str, List[float]] = {}
    for row in rows:
        item = totals.setdefault(str(row["branch_id"]), [0.0, 0])
        item[0] += float(row["quantity"])
        item[1] += 1
    ranked = []
    for branch in branches:
        name = str(branch.get("branch_name") or "")
        if canonical_branch(name) in EXCLUDED_UNITS:
            continue
        quantity, count = totals.get(str(branch["id"]), (0.0, 0))
        ranked.append((quantity, count, name, branch))
    ranked.sort(key=lambda r: (-r[0], -r[1], r[2].casefold()))
    grand_total = sum(r[0] for r in ranked)
    result = []
    cumulative = 0.0
    for rank, (quantity, count, name, branch) in enumerate(ranked, start=1):
        previous = cumulative
        share = quantity / grand_total * 100 if grand_total else 0.0
        cumulative += share
        pareto_class = classify_abc(cumulative, previous, thresholds["A"], thresholds["B"]) if quantity > 0 else "C"
        region = _region_of(name, branch.get("pareto_region"))
        result.append({
            "pareto_rank": rank, "branch_id": str(branch["id"]), "branch_name": name,
            "historical_po_count": count, "historical_total_qty": quantity,
            "pareto_share_pct": js_round2(share), "pareto_cumulative_pct": js_round2(min(cumulative, 100.0)),
            "pareto_class": pareto_class, "service_level_pct": round(levels[pareto_class] * 100, 1),
            "region": region["key"], "region_label": region["label"],
        })
    return result


def completed_month_rows(rows: List[Dict[str, Any]], today: date) -> List[Dict[str, Any]]:
    """Baris pada bulan yang sudah selesai; bila belum ada, semua baris dipakai."""
    current_month = today.strftime("%Y-%m")
    return [r for r in rows if r["_date"].strftime("%Y-%m") < current_month] or rows


def branch_lead_times(po_rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Rata-rata lead time (hari) per cabang: riwayat PO impor dan PO operasional yang sudah diterima."""
    days_by_branch: Dict[str, List[int]] = {}

    def add(branch_id: Any, ordered: Any, received: Any) -> None:
        start, end = to_date(ordered), to_date(received)
        if branch_id is None or start is None or end is None:
            return
        days = (end - start).days
        if 0 <= days <= MAX_LEAD_TIME_DAYS:
            days_by_branch.setdefault(str(branch_id), []).append(days)

    for row in po_rows:
        add(row.get("branch_id"), row.get("transaction_date"), row.get("delivery_date"))
    for order in _all("operational_purchase_orders", "id,branch_id,ordered_at,received_at", {"status": "eq.RECEIVED", "received_at": "not.is.null"}):
        add(order.get("branch_id"), order.get("ordered_at"), order.get("received_at"))
    averages = {branch_id: sum(values) / len(values) for branch_id, values in days_by_branch.items()}
    return {branch_id: value for branch_id, value in averages.items() if value > 0}


def resolve_lead_time(branch_id: str, branch_name: str, lead_times: Dict[str, float], product: Optional[Dict[str, Any]],
                      default_days: int) -> Tuple[float, str]:
    if branch_id in lead_times:
        return lead_times[branch_id], "BRANCH_HISTORY"
    configured = (product or {}).get("lead_time_days")
    if configured is not None and float(configured) > 0:
        return float(configured), "PRODUCT"
    metadata = BRANCH_METADATA.get(canonical_branch(branch_name))
    if metadata:
        return float(metadata["default_lt"]), "BRANCH_DEFAULT"
    return float(default_days), "DEFAULT"


def reorder_status(stock: float, reorder_point: float, target_stock: float, predicted_monthly: float) -> str:
    if reorder_point <= 0 and predicted_monthly <= 0:
        return "AMAN"  # tidak ada kebutuhan pada cabang ini
    if stock <= 0:
        return "STOCKOUT RISK"
    if stock < reorder_point:
        return "SEGERA ORDER"
    if stock < reorder_point * 1.25:
        return "PERLU DIPANTAU"
    if predicted_monthly > 0 and stock > target_stock * 2:
        return "OVERSTOCK"
    return "AMAN"


def product_inventory_plan(matrices: Dict[str, Any], name_to_branch: Dict[str, str],
                           predictions: Dict[str, float], weights: Dict[str, float], national_qty: int,
                           lead_times: Dict[str, Tuple[float, str]], pareto_classes: Dict[str, str],
                           service_levels: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
    """SS dan ROP satu produk per cabang, dihitung oleh compute_pareto_and_inventory_plan."""
    stats = {}
    for name, item in matrices["branch_stats"].items():
        branch_id = name_to_branch.get(name)
        if branch_id:
            stats[name] = {**item, "avg_lead_time_days": round(lead_times[branch_id][0], 2)}
    plan = compute_pareto_and_inventory_plan(
        branch_stats=stats, branch_predictions=predictions, branch_weights=weights, national_predicted_qty=national_qty,
        national_monthly_df=matrices["national_monthly_df"], service_levels=service_levels,
        pareto_classes={name: pareto_classes[branch_id] for name, branch_id in name_to_branch.items() if branch_id in pareto_classes},
    )
    return {name_to_branch[item["branch_name"]]: item for item in plan["branch_allocations"]}


def calculate_reorder_points(plans: Dict[str, Dict[str, Dict[str, Any]]], source: str, products: Dict[str, Dict[str, Any]],
                             branch_names: Dict[str, str], lead_times: Dict[str, float], pareto: List[Dict[str, Any]],
                             product_methods: Dict[str, str], forecast_month: str, data_through: str,
                             default_lead_time_days: int = 7) -> List[Dict[str, Any]]:
    """Satu baris reorder_points per posisi stok. Posisi tanpa riwayat permintaan bernilai 0."""
    calc_date = today_utc().isoformat()
    pareto_by_branch = {row["branch_id"]: row for row in pareto}
    results = []
    for row in _all("inventory", "product_id,branch_id,stock,ready_stock"):
        product_id, branch_id = str(row.get("product_id")), str(row.get("branch_id") or "")
        product = products.get(product_id)
        if is_demand_proxy(product):
            continue
        raw_stock = row.get("ready_stock") if row.get("ready_stock") is not None else row.get("stock")
        stock = max(0, int(raw_stock or 0))
        item = plans.get(product_id, {}).get(branch_id, {})
        lead_time, lead_time_source = resolve_lead_time(branch_id, branch_names.get(branch_id, ""), lead_times, product, default_lead_time_days)
        monthly = int(item.get("predicted_monthly_qty", 0))
        safety = int(item.get("safety_stock_qty", 0))
        rop = int(item.get("reorder_point_qty", 0))
        target = monthly + safety
        service_level_pct = item.get("service_level_pct") or pareto_by_branch.get(branch_id, {}).get("service_level_pct")
        results.append({
            "product_id": row["product_id"], "branch_id": row.get("branch_id"), "calculation_date": calc_date,
            "current_stock": stock, "demand_forecast": int(item.get("lead_time_demand_qty", 0)), "lead_time": round(lead_time, 2),
            "demand_variability": float(item.get("monthly_demand_std", 0.0)),
            "service_level": round(service_level_pct / 100, 3) if service_level_pct else None,
            "safety_stock": safety, "reorder_point": rop, "recommended_order_quantity": max(0, target - stock),
            "status": reorder_status(stock, rop, target, monthly),
            "calculation_parameters": {
                "calculation_source": "PYTHON_ML_API", "formula": "PARETO_SS_ROP_MONTHLY",
                "model": product_methods.get(product_id), "demandSource": source,
                "paretoClass": item.get("pareto_class") or pareto_by_branch.get(branch_id, {}).get("pareto_class"),
                "serviceLevel": round(service_level_pct / 100, 3) if service_level_pct else None, "z": item.get("z_score"),
                "predictedMonthlyQty": monthly, "monthlyDemandStd": item.get("monthly_demand_std", 0.0),
                "leadTimeSource": lead_time_source, "forecastMonth": forecast_month, "dataThrough": data_through,
            },
        })
    return results


# --- Orkestrasi ----------------------------------------------------------------------
def build_web_snapshot(demand_source: Optional[str] = None, horizon_weeks: int = 4, lookback_weeks: int = 8,
                       service_levels: Optional[Dict[str, float]] = None, abc_thresholds: Optional[Dict[str, float]] = None,
                       default_lead_time_days: int = 7) -> Tuple[Dict[str, Any], str, str, Dict[str, int]]:
    """Hitung seluruh hasil untuk web. Mengembalikan (hasil, model, sumber demand, jumlah sumber)."""
    horizon_weeks = max(1, min(horizon_weeks, 52))
    lookback_weeks = max(2, min(lookback_weeks, 104))
    service_levels = service_levels or DEFAULT_SERVICE_LEVELS
    abc_thresholds = abc_thresholds or DEFAULT_ABC_THRESHOLDS
    source, raw_rows = select_demand_source(demand_source)
    today = today_utc()
    current_week = week_start(today)
    branches = _all("branches", "id,branch_name,pareto_region")
    branch_names = {str(b["id"]): str(b.get("branch_name") or "") for b in branches}
    # Kantor pusat bukan cabang rumah sakit, sehingga tidak masuk permintaan (sama dengan clean_po_dataframe).
    raw_rows = [r for r in raw_rows if canonical_branch(branch_names.get(str(r.get("branch_id")))) not in EXCLUDED_UNITS or r.get("branch_id") is None]
    mapped = _mapped_rows(raw_rows, current_week)
    unmapped = sum(1 for r in raw_rows if r.get("product_id") is None or r.get("branch_id") is None)
    if not mapped:
        raise RuntimeError(f"Belum ada transaksi {source} yang dapat diforecast.")

    products = {str(p["id"]): p for p in _all("products", "id,brand,model,sku,source_description,lead_time_days,active")}
    lead_times = branch_lead_times(raw_rows if source == "PURCHASE_ORDER_HISTORY" else _valid_po_rows())
    pareto = demand_pareto([r for r in completed_month_rows(mapped, today) if not is_demand_proxy(products.get(str(r["product_id"])))],
                           branches, abc_thresholds, service_levels)
    pareto_classes = {row["branch_id"]: row["pareto_class"] for row in pareto}

    ma_points, last_week = moving_average_points(mapped, source, horizon_weeks, lookback_weeks)
    forecast_dates = [last_week + timedelta(weeks=step) for step in range(1, horizon_weeks + 1)]

    by_product: Dict[str, List[Dict[str, Any]]] = {}
    for row in mapped:
        by_product.setdefault(str(row["product_id"]), []).append(row)

    points: List[Dict[str, Any]] = []
    accuracy: List[Dict[str, Any]] = []
    product_methods: Dict[str, str] = {}
    plans: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for product_id, rows in by_product.items():
        ml_covered: set = set()
        reason = "MOVING_AVERAGE"
        matrices, name_to_branch = product_matrices(rows, branch_names)
        predictions: Dict[str, float] = {}
        weights: Dict[str, float] = {}
        national_qty = 0
        if not is_demand_proxy(products.get(product_id)) and _completed_months(rows, today) >= ML_MIN_COMPLETED_MONTHS:
            try:
                ml_rows, ml_accuracy, ml_covered, first_plan = ml_points_for_product(product_id, matrices, name_to_branch, source, forecast_dates)
                predictions, weights = dict(first_plan["branch_predictions"]), first_plan["branch_weights"]
                national_qty = int(first_plan["national_predicted_qty"])
                points.extend(ml_rows)
                accuracy.extend(ml_accuracy)
                reason = ml_rows[0]["forecast_method"].removeprefix(f"{source}_")
            except Exception as exc:  # data tidak cukup/tidak stabil untuk ML -> ikuti web
                reason = f"MOVING_AVERAGE (ML gagal: {str(exc)[:120]})"
                ml_covered = set()
        # Cabang yang tidak tercakup ML (atau semua cabang bila ML tidak dipakai) memakai moving average web.
        ma_product = [p for p in ma_points if p["product_id"] == product_id and p["branch_id"] not in ml_covered]
        points.extend(ma_product)
        product_methods[product_id] = reason
        branch_to_name = {branch_id: name for name, branch_id in name_to_branch.items()}
        for point in ma_product:
            if point["horizon_days"] == 7 and point["branch_id"] in branch_to_name:
                predictions[branch_to_name[point["branch_id"]]] = round(point["forecast_quantity"] * 30 / 7)
        product_lead_times = {branch_id: resolve_lead_time(branch_id, branch_names.get(branch_id, ""), lead_times, products.get(product_id), default_lead_time_days)
                              for branch_id in name_to_branch.values()}
        plans[product_id] = product_inventory_plan(matrices, name_to_branch, predictions, weights, national_qty,
                                                   product_lead_times, pareto_classes, service_levels)

    forecasts = reconcile_product_level(points)
    used_ml = sorted({m for m in product_methods.values() if m.lower() in ML_MODELS})
    used_ma = any(m.lower() not in ML_MODELS for m in product_methods.values())
    model = "+".join(used_ml + ([f"MOVING_AVERAGE_{lookback_weeks}W"] if used_ma else []))

    data_through = max(row["_date"] for row in mapped).isoformat()
    forecast_month = forecast_dates[0].strftime("%Y-%m")
    reorder_points = calculate_reorder_points(plans, source, products, branch_names, lead_times, pareto, product_methods,
                                              forecast_month, data_through, default_lead_time_days)
    for row in pareto:
        items = [plan[row["branch_id"]] for plan in plans.values() if row["branch_id"] in plan]
        row["predicted_monthly_qty"] = sum(int(i["predicted_monthly_qty"]) for i in items)
        row["avg_lead_time_days"] = max((float(i["avg_lead_time_days"]) for i in items), default=0)
        row["safety_stock_qty"] = sum(int(i["safety_stock_qty"]) for i in items)
        row["reorder_point_qty"] = sum(int(i["reorder_point_qty"]) for i in items)
    po_dataset = latest_po_dataset() if source == "PURCHASE_ORDER_HISTORY" else None
    source_counts = {"history_rows": len(mapped), "unmapped_rows_skipped": unmapped, "products": len(by_product),
                     "ml_products": sum(1 for m in product_methods.values() if m.lower() in ML_MODELS),
                     "inventory_rows": len(reorder_points)}
    results = {
        "model": model, "model_used": model, "demand_source": source, "demand_source_detail": source,
        "data_source_mode": f"SUPABASE_{source}", "forecast_methods_by_product": product_methods,
        "po_dataset": {"batch_id": po_dataset["id"], "file_name": po_dataset.get("file_name"), "completed_at": po_dataset.get("completed_at")} if po_dataset else None,
        "parameters": {"horizonWeeks": horizon_weeks, "lookbackWeeks": lookback_weeks, "serviceLevels": service_levels, "abcThresholds": abc_thresholds,
                       "forecastMonth": forecast_month, "dataThrough": data_through,
                       "defaultLeadTimeDays": default_lead_time_days, "mlMinCompletedMonths": ML_MIN_COMPLETED_MONTHS},
        "supabase_forecasts": forecasts, "supabase_forecast_accuracy": accuracy,
        "supabase_reorder_points": reorder_points, "pareto_abc": pareto,
    }
    return results, model, source, source_counts


# --- Akurasi forecast (port lib/forecasting/accuracy.ts + backtest.ts + metrics.ts) -----
def forecast_demand_source(method: str) -> str:
    for source in ("USAGE", "PURCHASE_ORDER_HISTORY", "TONER_BALIKAN"):
        if method.startswith(f"{source}_") or method.startswith(f"BACKTEST_{source}_"):
            return source
    return "RETURNED"  # forecast lama tanpa awalan sumber dihitung dari RETURNED


def error_metrics(actual: List[float], forecast: List[float]) -> Dict[str, Any]:
    if len(actual) != len(forecast):
        raise ValueError("Actual dan forecast harus memiliki jumlah periode yang sama.")
    if not actual:
        return {"mae": 0, "rmse": 0, "mape": None}
    errors = [a - f for a, f in zip(actual, forecast)]
    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    ratios = [abs(e / a) for e, a in zip(errors, actual) if a != 0]
    return {"mae": mae, "rmse": rmse, "mape": (sum(ratios) / len(ratios) * 100) if ratios else None}


def rolling_origin_backtest(values: List[float], lookback_weeks: int = 8, test_weeks: int = 4) -> Optional[Dict[str, Any]]:
    """Holdout bergulir 1 minggu ke depan: 4 minggu lengkap terakhir tidak pernah dipakai untuk forecast dirinya."""
    if len(values) < lookback_weeks + test_weeks:
        return None
    start = len(values) - test_weeks
    actual, moving, naive = [], [], []
    for index in range(start, len(values)):
        training = values[index - lookback_weeks:index]
        actual.append(values[index])
        moving.append(sum(training) / len(training))
        naive.append(values[index - 1])
    return {"actual": actual, "moving_average": moving, "seasonal_naive": naive, "test_start_index": start}


def forecast_accuracy_scores() -> List[Dict[str, Any]]:
    """Skor akurasi forecast tersimpan + backtest, format sama dengan tipe Score di web."""
    forecasts = _all("forecasts", "id,product_id,branch_id,forecast_date,forecast_quantity,forecast_method")
    forecasts.sort(key=lambda r: (str(r.get("forecast_date")), str(r.get("id"))))
    usage = [r for t in (OPERATIONAL, RESEARCH) for r in _usage_rows(t)]
    po_rows = [{**r, "po_date": r["transaction_date"]} for r in _valid_po_rows()]

    current_week = week_start(today_utc())
    sources = ("USAGE", "RETURNED", "TONER_BALIKAN", "PURCHASE_ORDER_HISTORY")
    actual_by_source: Dict[str, Dict[str, float]] = {s: {} for s in sources}
    series_by_source: Dict[str, Dict[str, Dict[date, float]]] = {s: {} for s in sources}
    latest_actual_week: Dict[str, Optional[date]] = {s: None for s in sources}

    def record(source: str, product_id: str, branch_id: Optional[str], day: date, quantity: float) -> None:
        week = week_start(day)
        series_key = f"{product_id}:{branch_id or 'global'}"
        actual_key = f"{series_key}:{week.isoformat()}"
        actual_by_source[source][actual_key] = actual_by_source[source].get(actual_key, 0.0) + quantity
        latest = latest_actual_week[source]
        if week < current_week and (latest is None or week > latest):
            latest_actual_week[source] = week
        weeks = series_by_source[source].setdefault(series_key, {})
        weeks[week] = weeks.get(week, 0.0) + quantity

    for row in usage:
        day = to_date(row.get("transaction_date"))
        quantity = float(row.get("quantity") or 0)
        if not row.get("product_id") or not row.get("branch_id") or day is None or quantity <= 0:
            continue
        if row.get("transaction_type") == "USAGE":
            record("USAGE", row["product_id"], row["branch_id"], day, quantity)
        else:
            record("RETURNED", row["product_id"], row["branch_id"], day, quantity)
            record("TONER_BALIKAN", row["product_id"], row["branch_id"], day, quantity)
    for row in po_rows:
        day = to_date(row.get("po_date"))
        try:
            quantity = float(row.get("quantity") or 0)
        except (TypeError, ValueError):
            continue
        state = str(row.get("state") or "").strip().upper()
        if not row.get("product_id") or not row.get("branch_id") or day is None or quantity <= 0 or state in EXCLUDED_PO_STATES:
            continue
        record("PURCHASE_ORDER_HISTORY", row["product_id"], row["branch_id"], day, quantity)

    grouped: Dict[str, Dict[str, Any]] = {}
    for row in forecasts:
        method = str(row.get("forecast_method") or "")
        source = forecast_demand_source(method)
        day = to_date(row.get("forecast_date"))
        latest = latest_actual_week[source]
        if day is None or latest is None or week_start(day) > latest:
            continue
        branch_key = row.get("branch_id") or "global"
        key = f"{source}:{row['product_id']}:{branch_key}:{method}"
        group = grouped.setdefault(key, {"productId": row["product_id"], "branchId": row.get("branch_id"), "method": method,
                                         "actual": [], "forecast": [], "start": row["forecast_date"], "end": row["forecast_date"]})
        group["actual"].append(actual_by_source[source].get(f"{row['product_id']}:{branch_key}:{week_start(day).isoformat()}", 0.0))
        group["forecast"].append(float(row.get("forecast_quantity") or 0))
        group["start"] = min(group["start"], row["forecast_date"])
        group["end"] = max(group["end"], row["forecast_date"])
    scores = [{**g, **error_metrics(g["actual"], g["forecast"])} for g in grouped.values()]

    for source in sources:
        for series_key, observed in series_by_source[source].items():
            weeks = sorted(w for w in observed if w < current_week)
            if not weeks:
                continue
            complete = []
            cursor = weeks[0]
            while cursor <= weeks[-1]:
                complete.append(cursor)
                cursor += timedelta(weeks=1)
            backtest = rolling_origin_backtest([observed.get(w, 0.0) for w in complete])
            if not backtest:
                continue
            product_id, branch_key = series_key.split(":")
            for method, forecast in ((f"BACKTEST_{source}_MOVING_AVERAGE_8W", backtest["moving_average"]),
                                     (f"BACKTEST_{source}_SEASONAL_NAIVE_1W", backtest["seasonal_naive"])):
                scores.append({"productId": product_id, "branchId": None if branch_key == "global" else branch_key, "method": method,
                               "actual": backtest["actual"], "forecast": forecast,
                               "start": complete[backtest["test_start_index"]].isoformat(), "end": complete[-1].isoformat(),
                               **error_metrics(backtest["actual"], forecast)})
    return scores + ml_model_scores()


def ml_model_scores() -> List[Dict[str, Any]]:
    """Skor uji keempat model ML (Hybrid, Pure XGBoost, Random Forest, Ridge) untuk sumber demand yang dipakai forecast."""
    source, raw_rows = select_demand_source()
    today = today_utc()
    mapped = _mapped_rows(raw_rows, week_start(today))
    if not mapped:
        return []
    products = {str(p["id"]): p for p in _all("products", "id,sku,source_description")}
    branch_names = {str(b["id"]): str(b.get("branch_name") or "") for b in _all("branches", "id,branch_name")}
    last_week = week_start(max(row["_date"] for row in mapped))
    dates = [last_week + timedelta(weeks=step) for step in range(1, 5)]
    by_product: Dict[str, List[Dict[str, Any]]] = {}
    for row in mapped:
        by_product.setdefault(str(row["product_id"]), []).append(row)
    scores = []
    for product_id, rows in by_product.items():
        if is_demand_proxy(products.get(product_id)) or _completed_months(rows, today) < ML_MIN_COMPLETED_MONTHS:
            continue
        try:
            matrices, name_to_branch = product_matrices(rows, branch_names)
            _, accuracy, _, _ = ml_points_for_product(product_id, matrices, name_to_branch, source, dates)
        except Exception:
            continue
        scores.extend({"productId": a["product_id"], "branchId": None, "method": a["forecast_method"], "actual": a["actual"],
                       "forecast": a["forecast"], "start": a["period_start"], "end": a["period_end"],
                       "mae": a["mae"], "rmse": a["rmse"], "mape": a["mape"]} for a in accuracy)
    return scores


# --- Laporan Pareto dengan filter ------------------------------------------------------
def filtered_demand_pareto(date_from: Optional[str] = None, date_to: Optional[str] = None, branch_id: Optional[str] = None,
                           product_id: Optional[str] = None, region: Optional[str] = None) -> List[Dict[str, Any]]:
    """Pareto cabang dari sumber permintaan yang sama dengan ROP. Filter cabang dan wilayah tidak mengubah kelas cabang."""
    _, raw_rows = select_demand_source()
    today = today_utc()
    products = {str(p["id"]): p for p in _all("products", "id,sku,source_description")}
    rows = [r for r in _mapped_rows(raw_rows, week_start(today)) if not is_demand_proxy(products.get(str(r["product_id"])))]
    if date_from or date_to:
        rows = [r for r in rows if (not date_from or r["_date"].isoformat() >= date_from) and (not date_to or r["_date"].isoformat() <= date_to)]
    else:
        rows = completed_month_rows(rows, today)
    if product_id:
        rows = [r for r in rows if str(r["product_id"]) == product_id]
    ranking = demand_pareto(rows, _all("branches", "id,branch_name,pareto_region"))
    return [{"key": row["branch_id"], "label": row["branch_name"], "quantity": row["historical_total_qty"],
             "region": row["region_label"], "regionKey": row["region"], "class": row["pareto_class"],
             "serviceLevel": row["service_level_pct"], "percentage": row["pareto_share_pct"],
             "cumulativePercentage": row["pareto_cumulative_pct"]}
            for row in ranking
            if row["historical_total_qty"] > 0 and (not branch_id or row["branch_id"] == branch_id) and (not region or row["region"] == region)]
