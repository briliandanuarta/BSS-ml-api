import math
import os
import secrets
import shutil
from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .data_processor import (
    DEFAULT_DATASET_PATH,
    append_po_to_excel,
    build_hierarchical_matrices,
    clean_po_dataframe,
    load_raw_excel,
)
from .inventory import compute_pareto_and_inventory_plan
from .model import TopDownForecastingEngine
from .schemas import PORecordInput, PredictRequest, SyncPredictRequest, TrainRequest
from .schemas import SupabaseInventoryItem, SupabasePORecord
from .supabase_source import get_latest_results, load_operational_source, persist_results

app = FastAPI(
    title="Hierarchical ML Forecasting & Inventory Optimization API (RS Siloam)",
    description=(
        "Backend AI / Machine Learning Engine untuk Sistem Manajemen Persediaan Toner "
        "(Top-Down Hybrid ML Forecasting, Pareto ABC Analysis, Safety Stock, & Reorder Point)."
    ),
    version="2.1.0",
)

# Enable CORS so Frontend Web (Next.js / React / Vue / PHP / Node.js) can fetch the API directly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    """
    Validasi header X-API-Key jika environment variable ML_API_KEY diaktifkan di server/hosting.
    Jika ML_API_KEY kosong (mode development lokal), request tetap diizinkan.
    """
    expected_key = os.getenv("ML_API_KEY", "").strip()
    if not expected_key:
        if os.getenv("RAILWAY_ENVIRONMENT"):
            raise HTTPException(status_code=503, detail="Konfigurasi autentikasi ML API belum tersedia.")
        return
    if not x_api_key or not secrets.compare_digest(x_api_key.strip(), expected_key):
        raise HTTPException(status_code=401, detail="Unauthorized: X-API-Key tidak valid atau tidak disertakan.")


class EngineStateManager:
    """
    Menyimpan cache hasil preprocessing & model ML untuk masing-masing filter SKU ('ALL', 'HP 107A', 'HP 110A')
    agar response API ke website cepat (< 50ms) dan selalu sinkron ketika ada input PO baru.
    """

    def __init__(self, dataset_path: str = DEFAULT_DATASET_PATH):
        self.dataset_path = dataset_path
        self.raw_df: Optional[pd.DataFrame] = None
        self.caches: Dict[str, Dict[str, Any]] = {}

    def reload_raw(self):
        self.raw_df = load_raw_excel(self.dataset_path)
        self.caches.clear()

    def get_or_train(
        self,
        sku_filter: str = "ALL",
        test_months: int = 4,
        weight_window_months: int = 6,
        force_include_last_month: bool = True,
        custom_raw_df: Optional[pd.DataFrame] = None,
        force_retrain: bool = False,
    ) -> Dict[str, Any]:
        sku_key = sku_filter.strip().upper()
        if sku_key not in {"ALL", "HP 107A", "HP 110A"}:
            sku_key = "ALL"

        cache_id = f"{sku_key}|{test_months}|{weight_window_months}|{force_include_last_month}"
        if custom_raw_df is None and not force_retrain and cache_id in self.caches:
            return self.caches[cache_id]

        if custom_raw_df is not None:
            source_df = custom_raw_df
        else:
            if self.raw_df is None or force_retrain:
                self.raw_df = load_raw_excel(self.dataset_path)
            source_df = self.raw_df

        clean_df = clean_po_dataframe(source_df, sku_filter=sku_key)
        matrices = build_hierarchical_matrices(
            clean_df,
            force_include_last_month=force_include_last_month
        )

        engine = TopDownForecastingEngine()
        train_summary = engine.train_and_evaluate(
            national_monthly_df=matrices["national_monthly_df"],
            branch_monthly_matrix=matrices["branch_monthly_matrix"],
            test_months=test_months,
            weight_window_months=weight_window_months,
        )

        bundle = {
            "sku_filter": sku_key,
            "matrices": matrices,
            "engine": engine,
            "train_summary": train_summary,
        }
        if custom_raw_df is None:
            self.caches[cache_id] = bundle
        return bundle


state_manager = EngineStateManager()


@app.on_event("startup")
def startup_event():
    if os.path.exists(state_manager.dataset_path):
        state_manager.get_or_train(sku_filter="ALL")


@app.get("/", tags=["Health"])
@app.get("/api/v1/health", tags=["Health"])
def health_check():
    exists = os.path.exists(state_manager.dataset_path)
    auth_enabled = bool(os.getenv("ML_API_KEY", "").strip())
    return {
        "status": "ok",
        "service": "Hierarchical ML Forecasting & Inventory API (RS Siloam)",
        "version": "2.1.0",
        "auth_required": auth_enabled,
        "dataset_path": state_manager.dataset_path,
        "dataset_available": exists,
    }


@app.get("/api/v1/dashboard", tags=["Dashboard & Analytics"], dependencies=[Depends(verify_api_key)])
def get_dashboard_analytics(
    sku_filter: Literal["ALL", "HP 107A", "HP 110A"] = Query(
        default="ALL",
        description="Filter SKU: 'ALL' (Gabungan), 'HP 107A', atau 'HP 110A'"
    ),
    weight_window_months: int = Query(
        default=6,
        ge=1,
        le=31,
        description="Rentang bulan terakhir untuk bobot disagregasi cabang"
    ),
):
    """
    Endpoint utama untuk Website Visualisasi & Sistem Pareto:
    Mengembalikan ringkasan dataset, perbandingan SKU, histori bulanan Nasional vs kurva prediksi ML,
    tabel evaluasi 4 model ML (WAPE & RMSE), serta tabel lengkap Pareto ABC + Safety Stock + Reorder Point 22 Cabang.
    """
    try:
        bundle = state_manager.get_or_train(
            sku_filter=sku_filter,
            weight_window_months=weight_window_months
        )
        matrices = bundle["matrices"]
        engine: TopDownForecastingEngine = bundle["engine"]
        train_summary = bundle["train_summary"]

        # Global SKU distribution summary across the dataset
        all_clean_df = clean_po_dataframe(state_manager.raw_df, sku_filter="ALL")
        sku_summary = []
        total_all_po = len(all_clean_df)
        total_all_qty = int(all_clean_df["QTY"].sum())
        for sku_code, grp in all_clean_df.groupby("SKU_CODE"):
            po_cnt = int(len(grp))
            q_sum = int(grp["QTY"].sum())
            sku_summary.append({
                "sku_code": str(sku_code),
                "po_count": po_cnt,
                "po_share_pct": round((po_cnt / max(total_all_po, 1)) * 100.0, 2),
                "total_qty": q_sum,
                "qty_share_pct": round((q_sum / max(total_all_qty, 1)) * 100.0, 2),
            })

        # Next 1-month forecast + Pareto ABC + Safety Stock + ROP
        next_pred = engine.predict_future(
            horizon=1,
            model_type="hybrid_xgboost",
            weight_window_months=weight_window_months
        )
        step1 = next_pred["forecasts"][0]
        inventory_plan = compute_pareto_and_inventory_plan(
            branch_stats=matrices["branch_stats"],
            branch_predictions=step1["branch_predictions"],
            branch_weights=step1["branch_weights"],
            national_predicted_qty=step1["national_predicted_qty"],
            national_monthly_df=matrices["national_monthly_df"],
        )

        clean_df = matrices["clean_df"]
        state_counts = clean_df["STATE"].value_counts().to_dict()

        return {
            "status": "success",
            "sku_filter": sku_filter,
            "summary": {
                "total_po_transactions": int(len(clean_df)),
                "total_qty_ordered": int(clean_df["QTY"].sum()),
                "active_hospital_branches": len(matrices["all_branches"]),
                "date_range": {
                    "min_po_date": matrices["min_po_date"],
                    "max_po_date": matrices["max_po_date"],
                    "total_completed_months": train_summary["total_completed_months"],
                },
                "po_state_breakdown": {str(k): int(v) for k, v in state_counts.items()},
                "sku_distribution": sku_summary,
                "ongoing_month_monitoring": matrices["ongoing_month_info"],
                "next_month_forecast": {
                    "target_month": step1["target_month"],
                    "national_predicted_qty": step1["national_predicted_qty"],
                    "national_safety_stock_qty": inventory_plan["national_inventory_plan"]["national_safety_stock_qty"],
                    "national_reorder_point_qty": inventory_plan["national_inventory_plan"]["national_reorder_point_qty"],
                },
                "primary_model_metrics": train_summary["primary_model_evaluation"],
            },
            "national_history": train_summary["national_history"],
            "model_comparison": train_summary["model_comparison"],
            "national_inventory_plan": inventory_plan["national_inventory_plan"],
            "pareto_class_summary": inventory_plan["pareto_class_summary"],
            "pareto_branches": inventory_plan["branch_allocations"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memuat data dashboard: {str(e)}")


@app.post("/api/v1/train", tags=["Machine Learning"], dependencies=[Depends(verify_api_key)])
def train_forecasting_model(req: TrainRequest = TrainRequest()):
    """
    Melatih ulang pipeline Top-Down Hybrid ML (beserta 3 model ML pembanding) dan mengembalikan
    skor WAPE & RMSE pada Level Nasional maupun Level 22 Cabang RS Siloam.
    """
    try:
        custom_df = None
        if req.records and len(req.records) > 0:
            custom_df = pd.DataFrame([r.model_dump() for r in req.records])

        bundle = state_manager.get_or_train(
            sku_filter=req.sku_filter,
            test_months=req.test_months,
            weight_window_months=req.weight_window_months,
            force_include_last_month=req.force_include_last_month,
            custom_raw_df=custom_df,
            force_retrain=True,
        )
        train_summary = bundle["train_summary"]
        matrices = bundle["matrices"]

        return {
            "status": "success",
            "message": "Model Machine Learning berhasil dilatih dan dievaluasi.",
            "sku_filter": req.sku_filter,
            "dataset_info": {
                "total_valid_po_rows": int(len(matrices["clean_df"])),
                "total_branches": len(matrices["all_branches"]),
                "min_po_date": matrices["min_po_date"],
                "max_po_date": matrices["max_po_date"],
                "completed_months_count": train_summary["total_completed_months"],
                "train_months_count": train_summary["train_months_count"],
                "test_months_count": train_summary["test_months_count"],
                "ongoing_month_held_out": matrices["ongoing_month_info"],
            },
            "best_model_key": train_summary["best_model_key"],
            "primary_model_metrics": {
                "model_name": train_summary["primary_model_evaluation"]["model_name"],
                "national_metrics": train_summary["primary_model_evaluation"]["national_metrics"],
                "branch_metrics": train_summary["primary_model_evaluation"]["branch_metrics"],
            },
            "model_comparison": train_summary["model_comparison"],
            "latest_branch_weights_pct": train_summary["latest_branch_weights"],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal melatih model: {str(e)}")


@app.post("/api/v1/predict", tags=["Machine Learning & Inventory"], dependencies=[Depends(verify_api_key)])
def predict_demand_and_inventory(req: PredictRequest = PredictRequest()):
    """
    Memprediksi kebutuhan toner Nasional untuk 1 s/d N bulan ke depan, memecahnya ke 22 Cabang RS (Disagregasi),
    mengklasifikasikan Kelas Pareto (ABC), serta menghitung Safety Stock (SS) dan Reorder Point (ROP).
    """
    try:
        bundle = state_manager.get_or_train(
            sku_filter=req.sku_filter,
            weight_window_months=req.weight_window_months,
        )
        matrices = bundle["matrices"]
        engine: TopDownForecastingEngine = bundle["engine"]

        forecast_res = engine.predict_future(
            horizon=req.horizon,
            model_type=req.model_type,
            weight_window_months=req.weight_window_months,
        )

        abc_dict = req.abc_thresholds.model_dump()
        sl_dict = req.service_levels.model_dump()

        monthly_plans = []
        for f_item in forecast_res["forecasts"]:
            inv_plan = compute_pareto_and_inventory_plan(
                branch_stats=matrices["branch_stats"],
                branch_predictions=f_item["branch_predictions"],
                branch_weights=f_item["branch_weights"],
                national_predicted_qty=f_item["national_predicted_qty"],
                national_monthly_df=matrices["national_monthly_df"],
                abc_thresholds=abc_dict,
                service_levels=sl_dict,
            )
            monthly_plans.append({
                "step": f_item["step"],
                "target_month": f_item["target_month"],
                "national_forecast": inv_plan["national_inventory_plan"],
                "pareto_class_summary": inv_plan["pareto_class_summary"],
                "branch_allocations": inv_plan["branch_allocations"],
            })

        first_plan = monthly_plans[0]
        return {
            "status": "success",
            "sku_filter": req.sku_filter,
            "model_used": forecast_res["model_used"],
            "horizon": req.horizon,
            "weight_window_months": req.weight_window_months,
            "parameters": {
                "abc_thresholds_pct": abc_dict,
                "service_levels": sl_dict,
            },
            "target_month": first_plan["target_month"],
            "national_forecast": first_plan["national_forecast"],
            "pareto_class_summary": first_plan["pareto_class_summary"],
            "branch_allocations": first_plan["branch_allocations"],
            "multi_month_forecasts": monthly_plans,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal melakukan prediksi: {str(e)}")


@app.post("/api/v1/po", tags=["Data Input"], dependencies=[Depends(verify_api_key)])
def add_new_po_transaction(record: PORecordInput):
    """
    Menerima input 1 transaksi PO baru dari form Website, menyimpannya ke file DEPARO_MASTER_DATA.xlsx,
    dan memperbarui cache analitik.
    """
    try:
        saved = append_po_to_excel(record.model_dump(), excel_path=state_manager.dataset_path)
        state_manager.reload_raw()
        bundle = state_manager.get_or_train(sku_filter="ALL", force_include_last_month=False)
        return {
            "status": "success",
            "message": "Transaksi PO baru berhasil disimpan ke dataset master.",
            "saved_record": saved,
            "total_po_rows_now": int(len(bundle["matrices"]["clean_df"])),
            "ongoing_month_monitoring": bundle["matrices"]["ongoing_month_info"],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal menyimpan transaksi PO: {str(e)}")


@app.post("/api/v1/upload", tags=["Data Input"], dependencies=[Depends(verify_api_key)])
def upload_dataset_file(file: UploadFile = File(...)):
    """
    Mengunggah file Excel (.xlsx) baru dari Website untuk memperbarui dataset master dan melatih ulang model ML.
    """
    if not file.filename or not file.filename.lower().endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="File harus berformat Excel (.xlsx).")
    try:
        backup_path = state_manager.dataset_path + ".bak"
        if os.path.exists(state_manager.dataset_path):
            shutil.copyfile(state_manager.dataset_path, backup_path)

        with open(state_manager.dataset_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)

        state_manager.reload_raw()
        bundle = state_manager.get_or_train(sku_filter="ALL", force_retrain=True)
        return {
            "status": "success",
            "message": f"Dataset '{file.filename}' berhasil diunggah dan model telah dilatih ulang.",
            "total_valid_po_rows": int(len(bundle["matrices"]["clean_df"])),
            "completed_months_count": bundle["train_summary"]["total_completed_months"],
            "primary_model_metrics": bundle["train_summary"]["primary_model_evaluation"]["national_metrics"],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal memproses file upload: {str(e)}")


def _next_monday_after(date_str: str) -> datetime:
    dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
    days_ahead = (7 - dt.weekday()) % 7
    if days_ahead == 0:
        days_ahead = 7
    return dt + timedelta(days=days_ahead)


def _compute_rop_status(current_stock: int, reorder_point: int, safety_stock: int, predicted_monthly_qty: int) -> str:
    target_stock = predicted_monthly_qty + safety_stock
    if current_stock <= 0:
        return "STOCKOUT RISK"
    if current_stock < reorder_point:
        return "SEGERA ORDER"
    if current_stock < reorder_point * 1.25:
        return "PERLU DIPANTAU"
    if predicted_monthly_qty > 0 and current_stock > target_stock * 2:
        return "OVERSTOCK"
    return "AMAN"


def _compute_sync_for_supabase(req: SyncPredictRequest):
    """
    Endpoint Bridge Khusus untuk Next.js + Supabase (Project Web Teman Anda):
    1. Menerima array PO dari tabel `purchase_orders` & stok dari `inventory` Supabase (atau memakai Excel lokal jika kosong).
    2. Menjalankan Top-Down Hybrid ML (`hybrid_xgboost`) + 3 model pembanding + audit overfitting.
    3. Mengembalikan payload siap-upsert untuk tabel `forecasts`, `forecast_accuracy`, `reorder_points`, dan laporan `pareto_abc`.
    """
    try:
        branch_uuid_map: Dict[str, str] = {}
        product_uuid_map: Dict[str, str] = {}
        stock_map: Dict[str, int] = {}
        lt_override_map: Dict[str, float] = {}
        default_product_id: Optional[str] = None

        custom_df = None
        if req.records and len(req.records) > 0:
            rows_for_df: List[Dict[str, Any]] = []
            for r in req.records:
                b_norm = r.branch_name.strip().upper()
                b_canon = "SOE" if b_norm == "CLINIC SOE" else b_norm
                if r.branch_id:
                    branch_uuid_map[b_canon] = r.branch_id
                if r.product_id:
                    if default_product_id is None:
                        default_product_id = r.product_id
                    sku_upper = (r.sku or "HP 107A").upper()
                    sku_key = "HP 110A" if "110A" in sku_upper else "HP 107A"
                    product_uuid_map[sku_key] = r.product_id

                rows_for_df.append({
                    "PO_DATE": r.po_date,
                    "DELIVERY_DATE": r.delivery_date,
                    "NO_PO": r.no_po or "",
                    "UNIT": b_canon,
                    "QTY": r.qty,
                    "STATE": r.state,
                    "KETERANGAN": r.sku or "HP 107A Black Original Laser Toner (W1107A)",
                })
            custom_df = pd.DataFrame(rows_for_df)

        if req.inventory:
            for inv in req.inventory:
                b_norm = inv.branch_name.strip().upper()
                b_canon = "SOE" if b_norm == "CLINIC SOE" else b_norm
                if inv.branch_id:
                    branch_uuid_map[b_canon] = inv.branch_id
                if inv.product_id:
                    if default_product_id is None:
                        default_product_id = inv.product_id
                    sku_upper = (inv.sku or "").upper()
                    if "110A" in sku_upper:
                        product_uuid_map["HP 110A"] = inv.product_id
                    elif "107A" in sku_upper:
                        product_uuid_map["HP 107A"] = inv.product_id
                stock_map[b_canon] = stock_map.get(b_canon, 0) + int(inv.current_stock)
                if inv.lead_time_days is not None and inv.lead_time_days > 0:
                    lt_override_map[b_canon] = float(inv.lead_time_days)

        bundle = state_manager.get_or_train(
            sku_filter=req.sku_filter,
            test_months=req.test_months,
            weight_window_months=req.weight_window_months,
            force_include_last_month=req.force_include_last_month,
            custom_raw_df=custom_df,
            force_retrain=(custom_df is not None),
        )
        matrices = bundle["matrices"]
        engine: TopDownForecastingEngine = bundle["engine"]
        train_summary = bundle["train_summary"]

        # Apply optional lead_time_days override from Supabase master product if supplied
        branch_stats = {k: dict(v) for k, v in matrices["branch_stats"].items()}
        for b_name, lt_val in lt_override_map.items():
            if b_name in branch_stats:
                branch_stats[b_name]["avg_lead_time_days"] = round(lt_val, 2)

        forecast_res = engine.predict_future(
            horizon=req.horizon_months,
            model_type=req.model_type,
            weight_window_months=req.weight_window_months,
        )

        abc_dict = req.abc_thresholds.model_dump()
        sl_dict = req.service_levels.model_dump()

        monthly_plans = []
        for f_item in forecast_res["forecasts"]:
            inv_plan = compute_pareto_and_inventory_plan(
                branch_stats=branch_stats,
                branch_predictions=f_item["branch_predictions"],
                branch_weights=f_item["branch_weights"],
                national_predicted_qty=f_item["national_predicted_qty"],
                national_monthly_df=matrices["national_monthly_df"],
                abc_thresholds=abc_dict,
                service_levels=sl_dict,
            )
            monthly_plans.append({
                "step": f_item["step"],
                "target_month": f_item["target_month"],
                "national_forecast": inv_plan["national_inventory_plan"],
                "pareto_class_summary": inv_plan["pareto_class_summary"],
                "branch_allocations": inv_plan["branch_allocations"],
            })

        first_plan = monthly_plans[0]
        target_product_id = (
            product_uuid_map.get(req.sku_filter)
            or product_uuid_map.get("HP 107A")
            or default_product_id
        )
        demand_prefix = req.demand_source.strip().upper() or "USAGE"
        method_code = f"{demand_prefix}_{req.model_type.upper()}"
        calc_date = datetime.utcnow().strftime("%Y-%m-%d")

        # 1. Build weekly rows ready for Supabase `forecasts` table
        first_monday = _next_monday_after(matrices["max_po_date"])
        supabase_forecasts: List[Dict[str, Any]] = []
        for w_idx in range(req.horizon_weeks):
            f_date = (first_monday + timedelta(days=7 * w_idx)).strftime("%Y-%m-%d")
            h_days = (w_idx + 1) * 7
            # Pick corresponding monthly plan step (approx 4.33 weeks per month)
            m_step_idx = min(w_idx // 4, len(monthly_plans) - 1)
            plan_for_week = monthly_plans[m_step_idx]

            branch_week_sum = 0.0
            for b in plan_for_week["branch_allocations"]:
                b_name = b["branch_name"]
                weekly_qty = round(float(b["predicted_monthly_qty"]) * (7.0 / 30.0), 2)
                branch_week_sum += weekly_qty
                supabase_forecasts.append({
                    "product_id": target_product_id,
                    "branch_id": branch_uuid_map.get(b_name),
                    "branch_name": b_name,
                    "forecast_date": f_date,
                    "forecast_quantity": weekly_qty,
                    "forecast_method": method_code,
                    "hierarchy_level": "PRODUCT_BRANCH",
                    "horizon_days": h_days,
                })

            # Reconciled global PRODUCT row = sum of PRODUCT_BRANCH rows
            supabase_forecasts.append({
                "product_id": target_product_id,
                "branch_id": None,
                "branch_name": "Global",
                "forecast_date": f_date,
                "forecast_quantity": round(branch_week_sum, 2),
                "forecast_method": method_code,
                "hierarchy_level": "PRODUCT",
                "horizon_days": h_days,
            })

        # 2. Build evaluation rows ready for Supabase `forecast_accuracy` table
        test_preds = train_summary["primary_model_evaluation"]["test_predictions"]
        period_start = f"{test_preds[0]['year_month']}-01" if test_preds else matrices["min_po_date"]
        period_end = f"{test_preds[-1]['year_month']}-28" if test_preds else matrices["max_po_date"]
        supabase_forecast_accuracy: List[Dict[str, Any]] = []
        for m in train_summary["model_comparison"]:
            nm = m["national_metrics"]
            oa = m["overfit_audit"]
            sum_act = sum(float(tp["actual_qty"]) for tp in m["test_predictions"])
            sum_pred = sum(float(tp["predicted_qty"]) for tp in m["test_predictions"])
            supabase_forecast_accuracy.append({
                "product_id": target_product_id,
                "branch_id": None,
                "period_start": period_start,
                "period_end": period_end,
                "actual_quantity": round(sum_act, 2),
                "forecast_quantity": round(sum_pred, 2),
                "mae": nm["mae"],
                "rmse": nm["rmse"],
                "mape": nm["wape_pct"],
                "wape_pct": nm["wape_pct"],
                "r2_score": nm["r2_score"],
                "mase": oa["walk_forward_mase"],
                "overfit_ratio": oa["rmse_overfit_ratio"],
                "overfit_status": oa["status"],
                "forecast_method": f"{demand_prefix}_{m['model_key'].upper()}",
            })

        # 3. Build ROP + Safety Stock rows ready for Supabase `reorder_points` table
        supabase_reorder_points: List[Dict[str, Any]] = []
        pareto_abc: List[Dict[str, Any]] = []
        for b in first_plan["branch_allocations"]:
            b_name = b["branch_name"]
            b_uuid = branch_uuid_map.get(b_name)
            curr_stock = stock_map.get(b_name, 0)
            pred_m_qty = int(b["predicted_monthly_qty"])
            ss_qty = int(b["safety_stock_qty"])
            rop_qty = int(b["reorder_point_qty"])
            target_stock = pred_m_qty + ss_qty
            rec_order_qty = max(0, int(math.ceil(target_stock - curr_stock)))
            rop_status = _compute_rop_status(curr_stock, rop_qty, ss_qty, pred_m_qty)

            supabase_reorder_points.append({
                "product_id": target_product_id,
                "branch_id": b_uuid,
                "branch_name": b_name,
                "calculation_date": calc_date,
                "demand_source": demand_prefix,
                "current_stock": curr_stock,
                "demand_forecast": b["lead_time_demand_qty"],
                "lead_time": b["avg_lead_time_days"],
                "demand_variability": b["monthly_demand_std"],
                "service_level": round(b["service_level_pct"] / 100.0, 3),
                "safety_stock": ss_qty,
                "reorder_point": rop_qty,
                "recommended_order_quantity": rec_order_qty,
                "status": rop_status,
                "pareto_class": b["pareto_class"],
                "calculation_parameters": {
                    "source": "PYTHON_HYBRID_ML_API",
                    "model_used": forecast_res["model_used"],
                    "sku_filter": req.sku_filter,
                    "pareto_class": b["pareto_class"],
                    "z_score": b["z_score"],
                    "service_level_pct": b["service_level_pct"],
                    "predicted_monthly_qty": pred_m_qty,
                    "avg_lead_time_days": b["avg_lead_time_days"],
                },
            })

            pareto_abc.append({
                "pareto_rank": b["pareto_rank"],
                "branch_id": b_uuid,
                "branch_name": b_name,
                "historical_po_count": b["historical_po_count"],
                "historical_total_qty": b["historical_total_qty"],
                "pareto_share_pct": b["pareto_share_pct"],
                "pareto_cumulative_pct": b["pareto_cumulative_pct"],
                "pareto_class": b["pareto_class"],
                "service_level_pct": b["service_level_pct"],
                "predicted_monthly_qty": pred_m_qty,
                "avg_lead_time_days": b["avg_lead_time_days"],
                "safety_stock_qty": ss_qty,
                "reorder_point_qty": rop_qty,
            })

        return {
            "status": "success",
            "model_used": forecast_res["model_used"],
            "sku_filter": req.sku_filter,
            "data_source_mode": "SUPABASE_PAYLOAD" if custom_df is not None else "LOCAL_EXCEL_FALLBACK",
            "dataset_info": {
                "total_valid_po_rows": int(len(matrices["clean_df"])),
                "total_branches": len(matrices["all_branches"]),
                "min_po_date": matrices["min_po_date"],
                "max_po_date": matrices["max_po_date"],
                "completed_months_count": train_summary["total_completed_months"],
            },
            "national_forecast": first_plan["national_forecast"],
            "pareto_class_summary": first_plan["pareto_class_summary"],
            "pareto_abc": pareto_abc,
            "supabase_forecasts": supabase_forecasts,
            "supabase_forecast_accuracy": supabase_forecast_accuracy,
            "supabase_reorder_points": supabase_reorder_points,
            "national_history": train_summary["national_history"],
            "model_comparison": train_summary["model_comparison"],
            "residual_diagnostics": train_summary["residual_diagnostics"],
            "multi_month_forecasts": monthly_plans,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal menjalankan sync-predict: {str(e)}")


@app.post("/api/v1/sync-predict", tags=["Supabase Web Integration"], dependencies=[Depends(verify_api_key)])
def sync_predict_for_supabase(req: SyncPredictRequest = SyncPredictRequest()):
    """Read production source data in Railway, compute all products, then commit one snapshot."""
    try:
        usage_rows, inventory_rows, source_counts, branch_catalog = load_operational_source()
        by_product: Dict[str, List[Dict[str, Any]]] = {}
        for row in usage_rows:
            model_sku = row.get("model_sku")
            if model_sku is None:
                raise RuntimeError(f"SKU {row['sku']} belum didukung model forecast.")
            by_product.setdefault(row["product_id"], []).append({**row, "model_sku": model_sku})
        if not by_product:
            raise RuntimeError("Tidak ada produk dengan histori demand yang dapat diproses.")

        all_forecasts: List[Dict[str, Any]] = []
        all_accuracy: List[Dict[str, Any]] = []
        all_rop: List[Dict[str, Any]] = []
        model_used = ""
        datasets = []
        for product_id, rows in by_product.items():
            model_sku = rows[0]["model_sku"]
            product_info = rows[0]["product"]
            records = [SupabasePORecord(
                po_date=row["date"], delivery_date=None, no_po=row["usage_id"], branch_id=row["branch_id"],
                branch_name=row["branch_name"], product_id=product_id, sku=row["model_sku"], qty=row["quantity"], state="Invoice",
            ) for row in rows]
            stock_by_branch = {row["branch_id"]: row for row in inventory_rows if row["product_id"] == product_id}
            for row in rows:
                stock_by_branch.setdefault(row["branch_id"], {
                    "product_id": product_id, "branch_id": row["branch_id"], "branch_name": row["branch_name"],
                    "sku": row["sku"], "current_stock": 0, "lead_time_days": row["lead_time_days"],
                })
            stock = [SupabaseInventoryItem(**row) for row in stock_by_branch.values()]
            sub_request = req.model_copy(update={"records": records, "inventory": stock, "sku_filter": model_sku, "demand_source": "USAGE", "force_include_last_month": False})
            result = _compute_sync_for_supabase(sub_request)
            if not result.get("supabase_forecasts") or not result.get("supabase_reorder_points"):
                raise RuntimeError(f"Model tidak menghasilkan forecast dan ROP untuk produk {product_id}.")
            known_branches = {row["branch_id"] for row in rows} | {row["branch_id"] for row in stock}
            result["supabase_forecasts"] = [item for item in result["supabase_forecasts"] if item.get("hierarchy_level") == "PRODUCT" or item.get("branch_id") in known_branches]
            result["supabase_reorder_points"] = [item for item in result["supabase_reorder_points"] if item.get("branch_id") in known_branches]
            for item in result["supabase_forecasts"] + result["supabase_forecast_accuracy"] + result["supabase_reorder_points"]:
                item["product"] = product_info
            all_forecasts.extend(result["supabase_forecasts"])
            all_accuracy.extend(result["supabase_forecast_accuracy"])
            all_rop.extend(result["supabase_reorder_points"])
            datasets.append(result.get("dataset_info", {}))
            model_used = result.get("model_used") or model_used

        # Pareto is national and based only on the same operational USAGE source.
        branch_totals: Dict[str, Dict[str, Any]] = {}
        for branch in branch_catalog:
            branch_totals[branch["branch_id"]] = {"branch_name": branch["branch_name"], "quantity": 0, "count": 0}
        for row in usage_rows:
            item = branch_totals.setdefault(row["branch_id"], {"branch_name": row["branch_name"], "quantity": 0, "count": 0})
            item["quantity"] += row["quantity"]
            item["count"] += 1
        ranked = sorted(branch_totals.items(), key=lambda pair: (-pair[1]["quantity"], pair[1]["branch_name"]))
        total_quantity = sum(item["quantity"] for _, item in ranked) or 1
        cumulative = 0.0
        pareto: List[Dict[str, Any]] = []
        pareto_class_by_branch: Dict[str, str] = {}
        for rank, (branch_id, item) in enumerate(ranked, start=1):
            share = item["quantity"] / total_quantity * 100
            cumulative += share
            cls = "C" if item["quantity"] <= 0 else "A" if cumulative - share < 80 else "B" if cumulative - share < 95 else "C"
            pareto_class_by_branch[branch_id] = cls
            branch_rop = [row for row in all_rop if row.get("branch_id") == branch_id]
            pareto.append({
                "pareto_rank": rank, "branch_id": branch_id, "branch_name": item["branch_name"],
                "historical_po_count": item["count"], "historical_total_qty": item["quantity"],
                "pareto_share_pct": round(share, 4), "pareto_cumulative_pct": round(cumulative, 4),
                "pareto_class": cls, "service_level_pct": None,
                "predicted_monthly_qty": sum(int(float(row.get("demand_forecast") or 0)) for row in branch_rop),
                "avg_lead_time_days": max((float(row.get("lead_time") or 0) for row in branch_rop), default=0),
                "safety_stock_qty": sum(int(float(row.get("safety_stock") or 0)) for row in branch_rop),
                "reorder_point_qty": sum(int(float(row.get("reorder_point") or 0)) for row in branch_rop),
            })
        for row in all_rop:
            branch_id = row.get("branch_id")
            row["pareto_class"] = pareto_class_by_branch.get(branch_id, "C")
            params = row.setdefault("calculation_parameters", {})
            if isinstance(params, dict):
                params["pareto_class"] = row["pareto_class"]

        results = {
            "status": "SUCCEEDED", "model": model_used, "model_used": model_used, "sku_filter": "ALL", "demand_source": "USAGE",
            "data_source_mode": "SUPABASE_USAGE", "dataset_info": {"products": len(by_product), "usage_rows": len(usage_rows), "total_branches": len(branch_totals), "products_dataset": datasets},
            "pareto_abc": pareto, "supabase_forecasts": all_forecasts,
            "supabase_forecast_accuracy": all_accuracy, "supabase_reorder_points": all_rop,
        }
        run_id = persist_results(results, model_used or "hybrid_xgboost", "USAGE", source_counts)
        results["run_id"] = run_id
        results["completed_at"] = datetime.utcnow().isoformat() + "Z"
        results["counts"] = {"forecasts": len(all_forecasts), "forecast_accuracy": len(all_accuracy), "reorder_points": len(all_rop)}
        return results
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Sinkronisasi ML gagal; snapshot terakhir tetap dipertahankan. {exc}") from None


@app.get("/api/v1/results", tags=["Supabase Web Integration"], dependencies=[Depends(verify_api_key)])
def latest_sync_results():
    try:
        results = get_latest_results()
        if results is None:
            raise HTTPException(status_code=404, detail="Belum ada hasil Railway ML yang tersimpan.")
        return results
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal membaca snapshot ML dari Supabase: {exc}") from None
