import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd

try:
    from scipy.stats import norm
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def service_level_to_z_score(service_level: float) -> float:
    """
    Mengonversi target Service Level (0.50 s/d 0.999) menjadi nilai Z-score distribusi normal standar.
    Contoh: 0.95 -> 1.645 (1.65), 0.90 -> 1.282 (1.28), 0.85 -> 1.036 (1.04).
    """
    sl = min(max(float(service_level), 0.50), 0.999)
    if HAS_SCIPY:
        return round(float(norm.ppf(sl)), 3)

    # Abramowitz & Stegun rational approximation fallback
    common_map = {0.99: 2.326, 0.98: 2.054, 0.95: 1.645, 0.90: 1.282, 0.85: 1.036, 0.80: 0.842}
    for k, v in common_map.items():
        if abs(sl - k) < 1e-4:
            return v
    t = math.sqrt(-2.0 * math.log(1.0 - sl))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    z = t - ((c2 * t + c1) * t + c0) / (((d3 * t + d2) * t + d1) * t + 1.0)
    return round(z, 3)


def compute_pareto_and_inventory_plan(
    branch_stats: Dict[str, Dict[str, Any]],
    branch_predictions: Dict[str, int],
    branch_weights: Dict[str, float],
    national_predicted_qty: int,
    national_monthly_df: pd.DataFrame,
    abc_thresholds: Dict[str, float] | None = None,
    service_levels: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """
    Menghubungkan Analisis Pareto (ABC) dengan Hasil Forecasting ML untuk menghitung
    Safety Stock (SS) dan Reorder Point (ROP) pada 22 Cabang RS Siloam serta Gudang Pusat PT Deparo.
    """
    if abc_thresholds is None:
        abc_thresholds = {"A": 80.0, "B": 95.0}
    if service_levels is None:
        service_levels = {"A": 0.95, "B": 0.90, "C": 0.85}

    thresh_a = float(abc_thresholds.get("A", 80.0))
    thresh_b = float(abc_thresholds.get("B", 95.0))

    # 1. Urutkan 22 cabang dari volume historis terbesar ke terkecil untuk Kurva Pareto (80/15/5)
    sorted_branches = sorted(
        branch_stats.values(),
        key=lambda x: (x["historical_total_qty"], x["historical_po_count"]),
        reverse=True
    )

    grand_total_qty = sum(item["historical_total_qty"] for item in sorted_branches)
    if grand_total_qty <= 0:
        grand_total_qty = 1

    cumulative_pct = 0.0
    branch_allocations: List[Dict[str, Any]] = []
    class_summary = {
        "A": {"branch_count": 0, "historical_qty": 0, "predicted_qty": 0, "total_ss": 0, "total_rop": 0},
        "B": {"branch_count": 0, "historical_qty": 0, "predicted_qty": 0, "total_ss": 0, "total_rop": 0},
        "C": {"branch_count": 0, "historical_qty": 0, "predicted_qty": 0, "total_ss": 0, "total_rop": 0},
    }

    for rank_idx, b_info in enumerate(sorted_branches, start=1):
        b_name = b_info["branch_name"]
        hist_qty = int(b_info["historical_total_qty"])
        share_pct = (hist_qty / grand_total_qty) * 100.0
        prev_cum = cumulative_pct
        cumulative_pct += share_pct

        # Tentukan Kelas Pareto A / B / C
        if cumulative_pct <= thresh_a or prev_cum < (thresh_a - 3.0):
            p_class = "A"
        elif cumulative_pct <= thresh_b or prev_cum < (thresh_b - 2.0):
            p_class = "B"
        else:
            p_class = "C"

        sl_val = float(service_levels.get(p_class, 0.90))
        z_val = service_level_to_z_score(sl_val)

        pred_m_qty = int(branch_predictions.get(b_name, 0))
        weight_val = float(branch_weights.get(b_name, 0.0))
        avg_lt_days = float(b_info["avg_lead_time_days"])
        lt_months = max(avg_lt_days, 1.0) / 30.0
        std_m_demand = float(b_info["monthly_std_demand"])

        # Rumus Safety Stock & Reorder Point (ROP)
        # SS_i = ceil(Z_i * sigma_{D,i} * sqrt(L_{months, i}))
        ss_qty = int(math.ceil(z_val * std_m_demand * math.sqrt(lt_months)))
        # Demand selama Lead Time (DL_i) = ceil(Prediksi_Bulanan_i * L_{months, i})
        dl_qty = int(math.ceil(pred_m_qty * lt_months))
        rop_qty = dl_qty + ss_qty
        max_stock_qty = pred_m_qty + ss_qty

        class_summary[p_class]["branch_count"] += 1
        class_summary[p_class]["historical_qty"] += hist_qty
        class_summary[p_class]["predicted_qty"] += pred_m_qty
        class_summary[p_class]["total_ss"] += ss_qty
        class_summary[p_class]["total_rop"] += rop_qty

        branch_allocations.append({
            "pareto_rank": rank_idx,
            "branch_id": int(b_info["branch_id"]),
            "branch_name": b_name,
            "po_prefix": b_info["po_prefix"],
            "customer_pt": b_info["customer_pt"],
            "historical_po_count": int(b_info["historical_po_count"]),
            "historical_total_qty": hist_qty,
            "zero_demand_months": int(b_info["zero_demand_months"]),
            "total_completed_months": int(b_info["total_completed_months"]),
            "intermittency_pct": float(b_info["intermittency_pct"]),
            "disaggregation_weight_pct": round(weight_val * 100.0, 2),
            "predicted_monthly_qty": pred_m_qty,
            "predicted_daily_demand": round(pred_m_qty / 30.0, 2),
            "pareto_share_pct": round(share_pct, 2),
            "pareto_cumulative_pct": round(min(cumulative_pct, 100.0), 2),
            "pareto_class": p_class,
            "service_level_pct": round(sl_val * 100.0, 1),
            "z_score": z_val,
            "avg_lead_time_days": round(avg_lt_days, 2),
            "lead_time_months": round(lt_months, 3),
            "monthly_demand_std": round(std_m_demand, 2),
            "lead_time_demand_qty": dl_qty,
            "safety_stock_qty": ss_qty,
            "reorder_point_qty": rop_qty,
            "recommended_max_stock_qty": max_stock_qty,
        })

    # 2. Hitung Safety Stock & Reorder Point Level Nasional (Gudang Pusat PT Deparo)
    nat_std = float(national_monthly_df["total_qty"].std(ddof=0))
    weighted_lt_days = sum(
        item["avg_lead_time_days"] * (item["disaggregation_weight_pct"] / 100.0)
        for item in branch_allocations
    )
    if weighted_lt_days <= 0:
        weighted_lt_days = 7.5
    nat_lt_months = weighted_lt_days / 30.0
    nat_z = service_level_to_z_score(float(service_levels.get("A", 0.95)))
    nat_ss = int(math.ceil(nat_z * nat_std * math.sqrt(nat_lt_months)))
    nat_dl = int(math.ceil(national_predicted_qty * nat_lt_months))
    nat_rop = nat_dl + nat_ss

    return {
        "national_inventory_plan": {
            "national_predicted_monthly_qty": int(national_predicted_qty),
            "national_predicted_daily_demand": round(national_predicted_qty / 30.0, 2),
            "weighted_avg_lead_time_days": round(weighted_lt_days, 2),
            "national_monthly_demand_std": round(nat_std, 2),
            "warehouse_service_level_pct": round(float(service_levels.get("A", 0.95)) * 100.0, 1),
            "warehouse_z_score": nat_z,
            "national_lead_time_demand_qty": nat_dl,
            "national_safety_stock_qty": nat_ss,
            "national_reorder_point_qty": nat_rop,
            "national_recommended_max_stock_qty": int(national_predicted_qty + nat_ss),
            "sum_branch_safety_stock_qty": sum(x["safety_stock_qty"] for x in branch_allocations),
            "sum_branch_reorder_point_qty": sum(x["reorder_point_qty"] for x in branch_allocations),
        },
        "pareto_class_summary": class_summary,
        "branch_allocations": branch_allocations,
    }
