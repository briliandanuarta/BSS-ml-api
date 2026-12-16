import json
from app.data_processor import (
    DEFAULT_DATASET_PATH,
    build_hierarchical_matrices,
    clean_po_dataframe,
    load_raw_excel,
)
from app.inventory import compute_pareto_and_inventory_plan
from app.model import TopDownForecastingEngine


def main():
    print("=" * 85)
    print("VERIFIKASI END-TO-END: TOP-DOWN HYBRID ML FORECASTING & INVENTORY OPTIMIZATION")
    print(f"Dataset: {DEFAULT_DATASET_PATH}")
    print("=" * 85)

    raw_df = load_raw_excel(DEFAULT_DATASET_PATH)
    for sku_mode in ["ALL", "HP 107A", "HP 110A"]:
        clean_df = clean_po_dataframe(raw_df, sku_filter=sku_mode)
        matrices = build_hierarchical_matrices(clean_df, force_include_last_month=True)

        engine = TopDownForecastingEngine()
        train_res = engine.train_and_evaluate(
            national_monthly_df=matrices["national_monthly_df"],
            branch_monthly_matrix=matrices["branch_monthly_matrix"],
            test_months=4,
            weight_window_months=6,
        )

        print(f"\n--- [SKU FILTER: {sku_mode}] ---")
        print(
            f"Total PO Valid: {len(clean_df)} baris | Total Qty: {clean_df['QTY'].sum():,} pcs | "
            f"Rentang: {matrices['min_po_date']} s/d {matrices['max_po_date']} "
            f"({train_res['total_completed_months']} bulan)"
        )
        print("Komparasi 4 Model Machine Learning (Test Set 4 Bulan Terakhir: Mei - Agu 2026):")
        for m in train_res["model_comparison"]:
            nm = m["national_metrics"]
            bm = m["branch_metrics"]
            print(
                f"  * {m['model_name']:<43} -> "
                f"National WAPE: {nm['wape_pct']:>5.2f}% (RMSE: {nm['rmse']:>6.1f}) | "
                f"Branch WAPE: {bm['wape_pct']:>5.2f}% (RMSE: {bm['rmse']:>5.1f})"
            )

        if sku_mode == "ALL":
            pred_res = engine.predict_future(horizon=1, model_type="hybrid_xgboost", weight_window_months=6)
            step1 = pred_res["forecasts"][0]
            inv_plan = compute_pareto_and_inventory_plan(
                branch_stats=matrices["branch_stats"],
                branch_predictions=step1["branch_predictions"],
                branch_weights=step1["branch_weights"],
                national_predicted_qty=step1["national_predicted_qty"],
                national_monthly_df=matrices["national_monthly_df"],
            )
            nat_plan = inv_plan["national_inventory_plan"]
            print(f"\nPREDIKSI BULAN DEPAN ({step1['target_month']}) - GUDANG PUSAT PT DEPARO:")
            print(
                f"  Prediksi Nasional : {nat_plan['national_predicted_monthly_qty']:,} pcs/bulan "
                f"({nat_plan['national_predicted_daily_demand']} pcs/hari)"
            )
            print(
                f"  Safety Stock Pusat: {nat_plan['national_safety_stock_qty']:,} pcs | "
                f"Reorder Point (ROP) Pusat: {nat_plan['national_reorder_point_qty']:,} pcs"
            )
            print("\nTABEL ALOKASI 22 CABANG RS SILOAM (PARETO ABC -> ML FORECAST -> SAFETY STOCK & ROP):")
            header = (
                f"{'Rank':<4} {'Cabang RS':<21} {'ABC':<3} {'Share%':>6} {'Cum%':>6} "
                f"{'ZeroM':>6} {'Pred/Bln':>8} {'AvgLT':>7} {'SS':>5} {'ROP':>5}"
            )
            print(header)
            print("-" * len(header))
            for b in inv_plan["branch_allocations"]:
                zm_str = f"{b['zero_demand_months']}/{b['total_completed_months']}"
                print(
                    f"{b['pareto_rank']:<4} {b['branch_name']:<21} {b['pareto_class']:<3} "
                    f"{b['pareto_share_pct']:>5.2f}% {b['pareto_cumulative_pct']:>5.2f}% "
                    f"{zm_str:>6} {b['predicted_monthly_qty']:>8} "
                    f"{b['avg_lead_time_days']:>5.1f}hr {b['safety_stock_qty']:>5} {b['reorder_point_qty']:>5}"
                )


if __name__ == "__main__":
    main()
