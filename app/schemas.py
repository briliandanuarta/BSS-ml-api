from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field


class ABCThresholds(BaseModel):
    A: float = Field(default=80.0, ge=10.0, le=95.0, description="Batas persentase kumulatif maksimum Kelas A (%)")
    B: float = Field(default=95.0, ge=50.0, le=99.9, description="Batas persentase kumulatif maksimum Kelas B (%)")


class ServiceLevels(BaseModel):
    A: float = Field(default=0.95, ge=0.50, le=0.999, description="Target Service Level Kelas A (default 95%)")
    B: float = Field(default=0.90, ge=0.50, le=0.999, description="Target Service Level Kelas B (default 90%)")
    C: float = Field(default=0.85, ge=0.50, le=0.999, description="Target Service Level Kelas C (default 85%)")


class PORecordInput(BaseModel):
    po_date: str = Field(..., description="Tanggal PO (YYYY-MM-DD atau DD-MM-YYYY)", examples=["2026-08-25"])
    no_po: str = Field(..., description="Nomor PO", examples=["PO-02-260801999"])
    unit: str = Field(..., description="Nama Cabang RS Siloam", examples=["KEBON JERUK"])
    qty: int = Field(..., gt=0, description="Kuantitas toner yang dipesan (pcs)", examples=[40])
    state: str = Field(default="On Proses", description="Status PO (Invoice / On Proses)", examples=["On Proses"])
    delivery_date: Optional[str] = Field(default=None, description="Tanggal pengiriman (YYYY-MM-DD)", examples=["2026-08-28"])
    keterangan: str = Field(
        default="HP 107A Black Original Laser Toner (W1107A)",
        description="Deskripsi / SKU Toner",
        examples=["HP 107A Black Original Laser Toner (W1107A)"]
    )


class TrainRequest(BaseModel):
    sku_filter: Literal["ALL", "HP 107A", "HP 110A"] = Field(
        default="ALL",
        description="Filter SKU untuk training: 'ALL' (gabungan), 'HP 107A', atau 'HP 110A'"
    )
    test_months: int = Field(
        default=4,
        ge=2,
        le=8,
        description="Jumlah bulan penuh terakhir yang digunakan sebagai Test Set evaluasi WAPE & RMSE"
    )
    weight_window_months: int = Field(
        default=6,
        ge=1,
        le=31,
        description="Rentang bulan terakhir untuk menghitung proporsi disagregasi cabang (Rolling Window)"
    )
    force_include_last_month: bool = Field(
        default=True,
        description="Jika True dan bulan terakhir sudah di akhir bulan (>= tgl 25), masukkan sebagai Completed Month"
    )
    records: Optional[List[PORecordInput]] = Field(
        default=None,
        description="Opsional: Data PO JSON langsung jika ingin melatih dari payload JSON selain file Excel master"
    )


class PredictRequest(BaseModel):
    horizon: int = Field(default=1, ge=1, le=12, description="Jumlah bulan ke depan yang ingin diprediksi (1 s/d 12)")
    sku_filter: Literal["ALL", "HP 107A", "HP 110A"] = Field(
        default="ALL",
        description="Filter SKU: 'ALL', 'HP 107A', atau 'HP 110A'"
    )
    model_type: Literal["hybrid_xgboost", "pure_xgboost", "random_forest", "ridge_regression"] = Field(
        default="hybrid_xgboost",
        description="Pilihan model ML untuk prediksi nasional"
    )
    weight_window_months: int = Field(
        default=6,
        ge=1,
        le=31,
        description="Rentang bulan terakhir untuk bobot disagregasi cabang"
    )
    abc_thresholds: ABCThresholds = Field(default_factory=ABCThresholds)
    service_levels: ServiceLevels = Field(default_factory=ServiceLevels)


class MetricsResult(BaseModel):
    wape_pct: float = Field(..., description="Weighted Absolute Percentage Error (%)")
    rmse: float = Field(..., description="Root Mean Square Error (pcs)")
    mae: float = Field(..., description="Mean Absolute Error (pcs)")
    r2_score: float = Field(default=0.0, description="Coefficient of Determination / R-Squared (R²)")


class ModelEvaluationItem(BaseModel):
    model_name: str
    national_metrics: MetricsResult
    branch_metrics: MetricsResult
    test_predictions: List[Dict[str, float | str]]


class BranchInventoryAllocation(BaseModel):
    branch_id: int
    branch_name: str
    po_prefix: str
    customer_pt: str
    historical_po_count: int
    historical_total_qty: int
    zero_demand_months: int
    total_completed_months: int
    intermittency_pct: float
    disaggregation_weight_pct: float
    predicted_monthly_qty: int
    predicted_daily_demand: float
    pareto_share_pct: float
    pareto_cumulative_pct: float
    pareto_class: Literal["A", "B", "C"]
    service_level_pct: float
    z_score: float
    avg_lead_time_days: float
    lead_time_months: float
    monthly_demand_std: float
    lead_time_demand_qty: int
    safety_stock_qty: int
    reorder_point_qty: int
    recommended_max_stock_qty: int


class SupabasePORecord(BaseModel):
    po_date: str = Field(..., description="Tanggal PO (YYYY-MM-DD)", examples=["2026-08-20"])
    delivery_date: Optional[str] = Field(default=None, description="Tanggal pengiriman aktual/estimasi (YYYY-MM-DD)")
    no_po: Optional[str] = Field(default="", description="Nomor PO")
    branch_id: Optional[str] = Field(default=None, description="UUID cabang dari tabel branches Supabase")
    branch_name: str = Field(..., description="Nama cabang RS Siloam (contoh: SURABAYA, KEBON JERUK)")
    product_id: Optional[str] = Field(default=None, description="UUID produk dari tabel products Supabase")
    sku: Optional[str] = Field(default="HP 107A", description="SKU atau deskripsi produk")
    qty: int = Field(..., gt=0, description="Kuantitas order (pcs)")
    state: str = Field(default="Invoice", description="Status PO")


class SupabaseInventoryItem(BaseModel):
    branch_id: Optional[str] = Field(default=None, description="UUID cabang dari tabel branches Supabase")
    branch_name: str = Field(..., description="Nama cabang RS Siloam")
    product_id: Optional[str] = Field(default=None, description="UUID produk dari tabel products Supabase")
    sku: Optional[str] = Field(default="ALL", description="SKU produk")
    current_stock: int = Field(default=0, ge=0, description="Posisi stok siap saat ini di cabang")
    lead_time_days: Optional[float] = Field(default=None, ge=0, description="Opsional: override lead time hari dari master produk")


class SyncPredictRequest(BaseModel):
    records: Optional[List[SupabasePORecord]] = Field(
        default=None,
        description="Array transaksi PO dari tabel purchase_orders Supabase. Jika kosong, menggunakan dataset Excel lokal."
    )
    inventory: Optional[List[SupabaseInventoryItem]] = Field(
        default=None,
        description="Array posisi stok terkini dari tabel inventory Supabase untuk menghitung status & jumlah order ROP."
    )
    sku_filter: Literal["ALL", "HP 107A", "HP 110A"] = Field(default="ALL")
    horizon_months: int = Field(default=1, ge=1, le=12, description="Horizon prediksi bulanan (1 s/d 12 bulan)")
    horizon_weeks: int = Field(default=4, ge=1, le=52, description="Jumlah minggu ke depan untuk baris tabel forecasts Supabase")
    test_months: int = Field(default=4, ge=2, le=8)
    weight_window_months: int = Field(default=6, ge=1, le=31)
    force_include_last_month: bool = Field(default=False)
    model_type: Literal["hybrid_xgboost", "pure_xgboost", "random_forest", "ridge_regression"] = Field(
        default="hybrid_xgboost"
    )
    demand_source: str = Field(default="USAGE", description="Label demand_source untuk tabel reorder_points Supabase")
    abc_thresholds: ABCThresholds = Field(default_factory=ABCThresholds)
    service_levels: ServiceLevels = Field(default_factory=ServiceLevels)
