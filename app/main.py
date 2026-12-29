import os
import secrets
import threading
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional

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
from .schemas import ABCThresholds, PORecordInput, PredictRequest, ServiceLevels, TrainRequest
from pydantic import BaseModel, Field

from .supabase_source import get_latest_results, persist_results
from .web_contract import build_web_snapshot, filtered_demand_pareto, forecast_accuracy_scores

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


class WebSyncRequest(BaseModel):
    """Body POST /api/v1/sync-predict. Web mengirim "{}" sehingga semua nilai default dipakai."""
    demand_source: Optional[Literal["USAGE", "PURCHASE_ORDER_HISTORY", "TONER_BALIKAN", "RETURNED"]] = Field(
        default=None, description="Kosongkan agar urutan web dipakai: USAGE -> PURCHASE_ORDER_HISTORY -> TONER_BALIKAN.")
    horizon_weeks: int = Field(default=4, ge=1, le=52)
    lookback_weeks: int = Field(default=8, ge=2, le=104)
    service_levels: ServiceLevels = Field(default_factory=ServiceLevels, description="Service level per kelas Pareto (A/B/C).")
    abc_thresholds: ABCThresholds = Field(default_factory=ABCThresholds)
    default_lead_time_days: int = Field(default=7, ge=1, le=365)


_sync_lock = threading.Lock()


@app.post("/api/v1/sync-predict", tags=["Supabase Web Integration"], dependencies=[Depends(verify_api_key)])
def sync_predict_for_supabase(
    req: Optional[WebSyncRequest] = None,
    dry_run: bool = Query(default=False, description="True = hitung saja tanpa menyimpan ke Supabase."),
):
    """Hitung forecast, Pareto, SS, dan ROP dari data Supabase lalu simpan satu snapshot atomik (persist_ml_sync_run)."""
    req = req or WebSyncRequest()
    if not _sync_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Sinkronisasi ML lain sedang berjalan. Coba lagi setelah selesai.")
    try:
        results, model, demand_source, source_counts = build_web_snapshot(
            demand_source=req.demand_source, horizon_weeks=req.horizon_weeks, lookback_weeks=req.lookback_weeks,
            service_levels=req.service_levels.model_dump(), abc_thresholds=req.abc_thresholds.model_dump(), default_lead_time_days=req.default_lead_time_days,
        )
        if not results["supabase_forecasts"] or not results["supabase_reorder_points"]:
            raise RuntimeError("Model tidak menghasilkan forecast atau reorder point.")
        counts = {"forecasts": len(results["supabase_forecasts"]), "forecast_accuracy": len(results["supabase_forecast_accuracy"]),
                  "reorder_points": len(results["supabase_reorder_points"])}
        run_id = "DRY_RUN" if dry_run else persist_results(results, model, demand_source, source_counts)
        return {"status": "SUCCEEDED", "run_id": run_id, "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "source_counts": source_counts, "counts": counts, "persisted": not dry_run, **results}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Sinkronisasi ML gagal; snapshot terakhir tetap dipertahankan. {exc}") from None
    finally:
        _sync_lock.release()


@app.post("/api/v1/forecast-accuracy", tags=["Supabase Web Integration"], dependencies=[Depends(verify_api_key)])
def forecast_accuracy_for_web():
    """Akurasi forecast tersimpan + backtest moving average 8 minggu & naive 1 minggu (aturan web). Tidak menyimpan apa pun."""
    try:
        rows = forecast_accuracy_scores()
        return {"status": "SUCCEEDED", "model": "BACKTEST_AND_FORECAST_METRICS", "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "rows": rows}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Evaluasi akurasi gagal dihitung. {exc}") from None


@app.get("/api/v1/pareto", tags=["Supabase Web Integration"], dependencies=[Depends(verify_api_key)])
def demand_pareto_for_web(
    date_from: Optional[str] = Query(default=None, alias="from", pattern=r"^\d{4}-\d{2}-\d{2}$"),
    date_to: Optional[str] = Query(default=None, alias="to", pattern=r"^\d{4}-\d{2}-\d{2}$"),
    branch_id: Optional[str] = Query(default=None),
    product_id: Optional[str] = Query(default=None),
    region: Optional[Literal["JABODETABEK", "JAVA_OUTSIDE_JABODETABEK", "OUTSIDE_JAVA"]] = Query(default=None),
):
    """Kelas Pareto ABC cabang dari volume permintaan di database, dengan filter laporan Pareto web."""
    if date_from and date_to and date_from > date_to:
        raise HTTPException(status_code=400, detail="Filter Pareto tidak valid.")
    try:
        return {"data": filtered_demand_pareto(date_from, date_to, branch_id, product_id, region)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Pareto gagal dihitung. {exc}") from None


@app.get("/api/v1/results", tags=["Supabase Web Integration"], dependencies=[Depends(verify_api_key)])
def latest_sync_results():
    try:
        results = get_latest_results()
        if results is None:
            raise HTTPException(status_code=404, detail="Belum ada hasil ML yang tersimpan.")
        return results
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal membaca snapshot ML dari Supabase: {exc}") from None
