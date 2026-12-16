import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from app.data_processor import (
    DEFAULT_DATASET_PATH,
    build_hierarchical_matrices,
    clean_po_dataframe,
    load_raw_excel,
)
from app.inventory import compute_pareto_and_inventory_plan
from app.model import TopDownForecastingEngine

# Set agar tampilan tabel Pandas di Terminal rapi dan tidak terpotong (seperti di Google Colab)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1200)
pd.set_option("display.expand_frame_repr", False)

FEATURE_DESCRIPTIONS = {
    "month_index": "Tren Pertumbuhan Waktu Jangka Panjang (Ridge Trend Component)",
    "rolling_mean_3": "Rata-rata Bergerak Permintaan 3 Bulan Terakhir (Level Baseline)",
    "month_sin": "Komponen Siklus Musiman Tahunan (Sinus Bulan 1-12)",
    "month_cos": "Komponen Siklus Musiman Tahunan (Cosinus Bulan 1-12)",
    "lag_1": "Momentum Permintaan 1 Bulan Sebelumnya (t-1 terhadap Rolling Mean)",
    "lag_2": "Momentum Permintaan 2 Bulan Sebelumnya (t-2)",
    "lag_3": "Momentum Permintaan 3 Bulan Sebelumnya (t-3)",
    "rolling_std_3": "Koefisien Variasi / Volatilitas 3 Bulan Terakhir (CV)",
}


def run_colab_style_visualization(sku_filter: str = "ALL", show_plot: bool = True):
    print("=" * 122)
    print(f" LAPORAN AUDIT OVERFITTING, DIAGNOSTIK REGRESI & VISUALISASI MODEL ML (SKU: {sku_filter})")
    print(f" Referensi Metodologi: Hyndman & Athanasopoulos (FPP3, 2021) & Hyndman & Koehler (2006)")
    print(f" Dataset : {DEFAULT_DATASET_PATH}")
    print("=" * 122)

    # 1. Load & Preprocess Data
    raw_df = load_raw_excel(DEFAULT_DATASET_PATH)
    clean_df = clean_po_dataframe(raw_df, sku_filter=sku_filter)
    matrices = build_hierarchical_matrices(clean_df, force_include_last_month=True)

    # 2. Train & Evaluate 4 ML Models
    engine = TopDownForecastingEngine()
    train_res = engine.train_and_evaluate(
        national_monthly_df=matrices["national_monthly_df"],
        branch_monthly_matrix=matrices["branch_monthly_matrix"],
        test_months=4,
        weight_window_months=6,
    )

    # 3. Predict Next 3 Months & Compute Pareto ABC + Safety Stock + ROP
    pred_res = engine.predict_future(
        horizon=3,
        model_type="hybrid_xgboost",
        weight_window_months=6,
    )
    step1 = pred_res["forecasts"][0]
    inv_plan = compute_pareto_and_inventory_plan(
        branch_stats=matrices["branch_stats"],
        branch_predictions=step1["branch_predictions"],
        branch_weights=step1["branch_weights"],
        national_predicted_qty=step1["national_predicted_qty"],
        national_monthly_df=matrices["national_monthly_df"],
    )

    # =========================================================================
    # TABEL 1: RINGKASAN DATASET & PEMBAGIAN SKU
    # =========================================================================
    print("\n[1] RINGKASAN DATASET & DISTRIBUSI SKU")
    print("-" * 122)
    sku_summary_df = (
        clean_df.groupby("SKU_CODE")
        .agg(
            Jumlah_PO=("QTY", "count"),
            Total_Qty_Pcs=("QTY", "sum"),
            Rata2_Qty_Per_PO=("QTY", "mean"),
        )
        .reset_index()
    )
    sku_summary_df["Persentase_PO (%)"] = (sku_summary_df["Jumlah_PO"] / len(clean_df) * 100).round(2)
    sku_summary_df["Persentase_Qty (%)"] = (sku_summary_df["Total_Qty_Pcs"] / clean_df["QTY"].sum() * 100).round(2)
    sku_summary_df["Rata2_Qty_Per_PO"] = sku_summary_df["Rata2_Qty_Per_PO"].round(2)
    print(sku_summary_df.to_string(index=False))

    # =========================================================================
    # TABEL 2: AUDIT OVERFITTING (TRAIN vs TEST vs WALK-FORWARD CV & MASE)
    # =========================================================================
    print("\n[2] TABEL AUDIT OVERFITTING & GENERALISASI 4 MODEL ML (TRAIN vs TEST vs WALK-FORWARD 8 BULAN & MASE)")
    print("-" * 122)
    in_s = train_res["in_sample_metrics"]
    res_d = train_res["residual_diagnostics"]
    print(
        f" * Overall Zero-Leakage Fit (24 Train + 4 Out-of-Sample Test) -> "
        f"R²: {in_s['r2_score']:.4f} | WAPE: {in_s['wape_pct']:.2f}% | RMSE: {in_s['rmse']:.2f} pcs | MASE: {in_s['mase']:.3f}\n"
        f" * Uji White-Noise Residual (Hyndman FPP3 Bab 5.4) -> "
        f"Mean Bias Error (MBE): {res_d['mean_bias_error']:+.2f} pcs | "
        f"Lag-1 Autocorrelation ACF(1): {res_d['acf_lag1']:+.4f} "
        f"(Batas 95% White-Noise: +/-{res_d['white_noise_bound_95']:.4f} -> "
        f"{'LOLOS / TIDAK ADA AUTOKORELASI TERSISA' if res_d['is_uncorrelated_white_noise'] else 'ADA AUTOKORELASI'})\n"
    )

    eval_rows = []
    for m in train_res["model_comparison"]:
        tr_m = m["train_metrics"]
        te_m = m["national_metrics"]
        wf_m = m["walk_forward_metrics"]
        bm = m["branch_metrics"]
        oa = m["overfit_audit"]
        eval_rows.append({
            "Model Machine Learning": m["model_name"],
            "Train WAPE(%)": tr_m["wape_pct"],
            "Test WAPE(%)": te_m["wape_pct"],
            "Gap WAPE(%)": f"{oa['wape_gap_pct']:+.2f}%",
            "Train RMSE": tr_m["rmse"],
            "Test RMSE": te_m["rmse"],
            "Overfit Ratio": f"{oa['rmse_overfit_ratio']:.2f}x",
            "WalkFwd 8m WAPE(%)": wf_m["wape_pct"],
            "MASE(<1 Baik)": wf_m["mase"],
            "Branch WAPE(%)": bm["wape_pct"],
            "Status Diagnosis": oa["status"],
        })
    eval_df = pd.DataFrame(eval_rows)
    print(eval_df.to_string(index=False))

    # =========================================================================
    # TABEL 3: FEATURE IMPORTANCE (KONTRIBUSI VARIABEL PREDIKTOR ML)
    # =========================================================================
    print("\n[3] TABEL FEATURE IMPORTANCE (PENGARUH FITUR TIME-SERIES TERHADAP PREDIKSI MODEL ML)")
    print("-" * 122)
    fi_rows = []
    for rank_i, item in enumerate(train_res["feature_importances"], start=1):
        fname = item["feature"]
        fi_rows.append({
            "Rank": rank_i,
            "Nama Fitur": fname,
            "Hybrid XGBoost (%)": item["hybrid_xgboost_pct"],
            "Pure XGBoost (%)": item["pure_xgboost_pct"],
            "Random Forest (%)": item["random_forest_pct"],
            "Interpretasi / Peran Fitur": FEATURE_DESCRIPTIONS.get(fname, ""),
        })
    fi_df = pd.DataFrame(fi_rows)
    print(fi_df.to_string(index=False))

    # =========================================================================
    # TABEL 4: DIAGNOSTIK RESIDUAL ERROR PADA BULAN TEST SET (OUT-OF-SAMPLE)
    # =========================================================================
    print("\n[4] TABEL DIAGNOSTIK OUT-OF-SAMPLE TEST SET (MEI - AGU 2026: MODEL BELUM PERNAH MELIHAT DATA INI SAAT TRAINING)")
    print("-" * 122)
    prim_eval = train_res["primary_model_evaluation"]
    test_rows = []
    for t in prim_eval["test_predictions"]:
        act = float(t["actual_qty"])
        pred = float(t["predicted_qty"])
        residual = round(act - pred, 1)
        err = float(t["abs_error"])
        err_pct = round((err / max(act, 1.0)) * 100.0, 2)
        bias_label = "Under-forecast (+)" if residual > 0 else ("Over-forecast (-)" if residual < 0 else "Exact (0)")
        test_rows.append({
            "Bulan Uji": t["year_month"],
            "Aktual (Y)": int(act),
            "Prediksi Out-of-Sample (Y_hat)": round(pred, 1),
            "Residual (Y - Y_hat)": residual,
            "Abs Error (pcs)": round(err, 1),
            "Error (%)": err_pct,
            "Akurasi (%)": round(100.0 - err_pct, 2),
            "Arah Residual": bias_label,
        })
    test_df = pd.DataFrame(test_rows)
    print(test_df.to_string(index=False))

    # =========================================================================
    # TABEL 5: PROYEKSI PREDIKSI 3 BULAN KE DEPAN & STOK GUDANG PUSAT PT DEPARO
    # =========================================================================
    print("\n[5] PROYEKSI PREDIKSI NASIONAL 3 BULAN KE DEPAN (SEP - NOV 2026) & RENCANA GUDANG PUSAT")
    print("-" * 122)
    nat_plan = inv_plan["national_inventory_plan"]
    fut_rows = []
    for f in pred_res["forecasts"]:
        fut_rows.append({
            "Horizon": f"Bulan +{f['step']}",
            "Bulan Target": f["target_month"],
            "Prediksi Nasional (pcs)": f["national_predicted_qty"],
            "Kebutuhan Harian (pcs/hari)": round(f["national_predicted_qty"] / 30.0, 2),
            "Safety Stock Pusat (pcs)": nat_plan["national_safety_stock_qty"],
            "Reorder Point / ROP Pusat (pcs)": nat_plan["national_reorder_point_qty"],
        })
    fut_df = pd.DataFrame(fut_rows)
    print(fut_df.to_string(index=False))

    # =========================================================================
    # TABEL 6: TABEL LENGKAP 22 CABANG RS SILOAM (PARETO ABC + FORECAST + SS + ROP)
    # =========================================================================
    print(f"\n[6] TABEL PARETO (ABC), PREDIKSI ML ({step1['target_month']}), SAFETY STOCK (SS), & REORDER POINT (ROP) 22 CABANG")
    print("-" * 122)
    branch_rows = []
    for b in inv_plan["branch_allocations"]:
        branch_rows.append({
            "Rank": b["pareto_rank"],
            "Cabang RS (UNIT)": b["branch_name"],
            "ABC": b["pareto_class"],
            "Total PO": b["historical_po_count"],
            "Hist Qty": b["historical_total_qty"],
            "Share(%)": b["pareto_share_pct"],
            "Cum(%)": b["pareto_cumulative_pct"],
            "Bulan Nol": f"{b['zero_demand_months']}/{b['total_completed_months']}",
            "Bobot 6Bln(%)": b["disaggregation_weight_pct"],
            "Prediksi/Bln": b["predicted_monthly_qty"],
            "AvgLT(Hr)": b["avg_lead_time_days"],
            "Std/Bln": b["monthly_demand_std"],
            "SL(%)": b["service_level_pct"],
            "SS(pcs)": b["safety_stock_qty"],
            "ROP(pcs)": b["reorder_point_qty"],
        })
    branch_df = pd.DataFrame(branch_rows)
    print(branch_df.to_string(index=False))
    print("=" * 122)

    # =========================================================================
    # VISUALISASI 6-PANEL MATPLOTLIB (SEPERTI DI GOOGLE COLAB / JUPYTER)
    # =========================================================================
    hist = train_res["national_history"]
    fut = pred_res["forecasts"]
    models_comp = train_res["model_comparison"]
    branches_alloc = inv_plan["branch_allocations"]
    fi_list = train_res["feature_importances"]

    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))
    fig.suptitle(
        f"Audit Overfitting (Train vs Test), Diagnostik Regresi ML (WAPE, RMSE, R², MASE, ACF) & Inventori (SKU: {sku_filter})",
        fontsize=13.5,
        fontweight="bold",
    )

    # --- Panel (0, 0): Tren Historis vs Train Fit, Out-of-Sample Test, & Forecast ---
    ax1 = axes[0, 0]
    m_hist = [h["year_month"] for h in hist]
    q_act = [h["actual_qty"] for h in hist]
    q_fit_train = [h["fitted_qty"] if h["split_role"].startswith("TRAIN") else np.nan for h in hist]
    q_fit_test = [h["fitted_qty"] if h["split_role"].startswith("TEST") else np.nan for h in hist]
    # Connect last train point to first test point visually
    test_start_i = len(m_hist) - 4
    if test_start_i > 0:
        q_fit_test[test_start_i - 1] = q_fit_train[test_start_i - 1]

    m_fut = [f["target_month"] for f in fut]
    q_fut = [f["national_predicted_qty"] for f in fut]

    all_m = m_hist + m_fut
    x_h = np.arange(len(m_hist))
    x_f = np.arange(len(m_hist) - 1, len(all_m))

    ax1.axvspan(len(m_hist) - 4.5, len(m_hist) - 0.5, color="#FEF3C7", alpha=0.7, label="Area Test Set (Out-of-Sample)")
    ax1.axvspan(len(m_hist) - 0.5, len(all_m) - 0.5, color="#DBEAFE", alpha=0.6, label="Forecast Horizon (3 Bln)")
    ax1.plot(x_h, q_act, marker="o", color="#0F172A", linewidth=2, markersize=3.5, label="Aktual Nasional")
    ax1.plot(x_h, q_fit_train, linestyle="--", color="#2563EB", linewidth=1.8, label="In-Sample Train Fit")
    ax1.plot(x_h, q_fit_test, marker="s", linestyle="-", color="#DC2626", linewidth=2.2, markersize=4.5, label="Out-of-Sample Test Pred")
    ax1.plot(x_f, [q_act[-1]] + q_fut, marker="D", color="#059669", linewidth=2.2, markersize=4.5, label="Prediksi (Sep-Nov 26)")
    ax1.set_title("1. Tren Nasional: Train Fit vs Out-of-Sample Test & Forecast", fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("Kuantitas Toner (pcs)")
    ax1.set_xticks(np.arange(0, len(all_m), 3))
    ax1.set_xticklabels([all_m[i] for i in range(0, len(all_m), 3)], rotation=40, ha="right", fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=7.2, loc="upper left")

    # --- Panel (0, 1): Audit Overfitting (Train WAPE vs Test WAPE vs Walk-Forward 8m WAPE) ---
    ax2 = axes[0, 1]
    m_names = [m["model_name"].split(" (")[0] for m in models_comp]
    tr_wapes = [m["train_metrics"]["wape_pct"] for m in models_comp]
    te_wapes = [m["national_metrics"]["wape_pct"] for m in models_comp]
    wf_wapes = [m["walk_forward_metrics"]["wape_pct"] for m in models_comp]

    x_m = np.arange(len(m_names))
    w_m = 0.26
    ax2.bar(x_m - w_m, tr_wapes, width=w_m, color="#3B82F6", label="Train WAPE (%)")
    ax2.bar(x_m, te_wapes, width=w_m, color="#10B981", label="Test WAPE (4 Bln) (%)")
    ax2.bar(x_m + w_m, wf_wapes, width=w_m, color="#F59E0B", label="Walk-Forward CV (8 Bln) (%)")

    for i_m, (tr_w, te_w, m_item) in enumerate(zip(tr_wapes, te_wapes, models_comp)):
        ratio_v = m_item["overfit_audit"]["rmse_overfit_ratio"]
        ax2.text(
            i_m,
            max(tr_w, te_w, wf_wapes[i_m]) + 0.35,
            f"Ratio: {ratio_v:.2f}x",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#B91C1C" if ratio_v > 1.8 else "#065F46",
        )

    ax2.set_title("2. Audit Overfitting: Train vs Test vs Walk-Forward WAPE (%)", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("WAPE (%) - Semakin Kecil & Seimbang Semakin Baik")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(m_names, rotation=12, fontsize=8)
    ax2.set_ylim(0, max(max(te_wapes), max(wf_wapes)) * 1.28)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.5, loc="upper left")

    # --- Panel (0, 2): Scatter Plot Actual vs Predicted (Train vs Out-of-Sample Test) ---
    ax3 = axes[0, 2]
    train_pairs = [(h["actual_qty"], h["fitted_qty"]) for h in hist if h["split_role"].startswith("TRAIN")]
    test_pairs = [(h["actual_qty"], h["fitted_qty"]) for h in hist if h["split_role"].startswith("TEST")]

    y_tr_act = np.array([p[0] for p in train_pairs], dtype=float)
    y_tr_prd = np.array([p[1] for p in train_pairs], dtype=float)
    y_te_act = np.array([p[0] for p in test_pairs], dtype=float)
    y_te_prd = np.array([p[1] for p in test_pairs], dtype=float)

    ax3.scatter(y_tr_act, y_tr_prd, color="#2563EB", alpha=0.8, s=48, edgecolors="white", label=f"Train Set (n={len(train_pairs)})")
    ax3.scatter(y_te_act, y_te_prd, color="#DC2626", s=75, marker="D", edgecolors="black", label=f"Out-of-Sample Test (n={len(test_pairs)})")

    all_y = np.concatenate([y_tr_act, y_te_act, y_tr_prd, y_te_prd])
    min_v = float(all_y.min()) * 0.92
    max_v = float(all_y.max()) * 1.06
    ax3.plot([min_v, max_v], [min_v, max_v], color="#059669", linestyle="--", linewidth=1.8, label="Garis Ideal (Actual = Predicted)")
    ax3.set_xlim(min_v, max_v)
    ax3.set_ylim(min_v, max_v)
    ax3.set_title(
        f"3. Scatter Actual vs Predicted (Zero-Leakage R² = {in_s['r2_score']:.4f})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax3.set_xlabel("Aktual Demand Nasional (pcs)")
    ax3.set_ylabel("Prediksi Hybrid Detrended XGBoost (pcs)")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(fontsize=7.8, loc="upper left")

    # --- Panel (1, 0): Feature Importance Plot (Hybrid XGBoost vs Pure XGBoost) ---
    ax4 = axes[1, 0]
    fi_rev = list(reversed(fi_list))
    f_labels = [x["feature"] for x in fi_rev]
    hyb_vals = [x["hybrid_xgboost_pct"] for x in fi_rev]
    xgb_vals = [x["pure_xgboost_pct"] for x in fi_rev]
    y_pos = np.arange(len(f_labels))
    h_bar = 0.36

    ax4.barh(y_pos + h_bar / 2, hyb_vals, height=h_bar, color="#059669", label="Hybrid Detrended XGBoost (%)")
    ax4.barh(y_pos - h_bar / 2, xgb_vals, height=h_bar, color="#2563EB", alpha=0.75, label="Pure XGBoost (%)")
    for idx_y, val_h in enumerate(hyb_vals):
        ax4.text(val_h + 0.5, idx_y + h_bar / 2, f"{val_h:.1f}%", va="center", fontsize=7.5, fontweight="bold", color="#065F46")
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(f_labels, fontsize=8.5)
    ax4.set_xlabel("Kontribusi / Importance (%)")
    ax4.set_xlim(0, max(max(hyb_vals), max(xgb_vals)) * 1.18)
    ax4.set_title("4. Feature Importance Model Machine Learning", fontsize=10.2, fontweight="bold")
    ax4.grid(axis="x", linestyle=":", alpha=0.5)
    ax4.legend(fontsize=7.8, loc="lower right")

    # --- Panel (1, 1): Residual Error Analysis Plot (e_t = Actual - Predicted) ---
    ax5 = axes[1, 1]
    res_items = [h for h in hist if h["residual_error"] is not None]
    res_months = [h["year_month"] for h in res_items]
    res_vals = [h["residual_error"] for h in res_items]
    res_colors = ["#DC2626" if h["split_role"].startswith("TEST") else "#059669" for h in res_items]
    x_res = np.arange(len(res_months))

    ax5.axhline(0, color="#0F172A", linewidth=1.3, linestyle="-")
    ax5.axhline(in_s["rmse"], color="#DC2626", linewidth=1.0, linestyle="--", label=f"+/-RMSE ({in_s['rmse']:.0f} pcs)")
    ax5.axhline(-in_s["rmse"], color="#DC2626", linewidth=1.0, linestyle="--")
    ax5.bar(x_res, res_vals, color=res_colors, width=0.6, edgecolor="#1E293B", linewidth=0.5)
    ax5.set_title(
        f"5. Diagnostik Residual (MBE={res_d['mean_bias_error']:+.1f}, ACF1={res_d['acf_lag1']:+.2f})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax5.set_ylabel("Residual Error (pcs) [Hijau=Train, Merah=Test]")
    ax5.set_xticks(np.arange(0, len(res_months), 3))
    ax5.set_xticklabels([res_months[i] for i in range(0, len(res_months), 3)], rotation=40, ha="right", fontsize=8)
    ax5.grid(True, linestyle=":", alpha=0.5)
    ax5.legend(fontsize=7.5, loc="upper left")

    # --- Panel (1, 2): Kurva Pareto (ABC) & Reorder Point (ROP) 22 Cabang RS ---
    ax6 = axes[1, 2]
    b_lbls = [f"{b['branch_name']} ({b['pareto_class']})" for b in branches_alloc]
    p_vals = [b["predicted_monthly_qty"] for b in branches_alloc]
    ss_vals = [b["safety_stock_qty"] for b in branches_alloc]
    rop_vals = [b["reorder_point_qty"] for b in branches_alloc]
    b_cum = [b["pareto_cumulative_pct"] for b in branches_alloc]
    x_b = np.arange(len(b_lbls))
    w_bar = 0.28

    ax6.bar(x_b - w_bar, p_vals, width=w_bar, color="#2563EB", label="Prediksi ML / Bln")
    ax6.bar(x_b, ss_vals, width=w_bar, color="#10B981", label="Safety Stock (SS)")
    ax6.bar(x_b + w_bar, rop_vals, width=w_bar, color="#EF4444", label="Reorder Point (ROP)")
    ax6.set_title(f"6. Pareto ABC, Prediksi ({step1['target_month']}), SS & ROP 22 Cabang", fontsize=10.2, fontweight="bold")
    ax6.set_ylabel("Kuantitas Toner (pcs)")
    ax6.set_xticks(x_b)
    ax6.set_xticklabels(b_lbls, rotation=45, ha="right", fontsize=7)
    ax6.grid(axis="y", linestyle=":", alpha=0.4)

    ax6_twin = ax6.twinx()
    ax6_twin.plot(x_b, b_cum, color="#7C3AED", marker="o", linewidth=1.6, markersize=3, label="Kumulatif Pareto (%)")
    ax6_twin.axhline(80, color="#2563EB", linestyle=":", linewidth=1)
    ax6_twin.axhline(95, color="#F59E0B", linestyle=":", linewidth=1)
    ax6_twin.set_ylabel("Kumulatif Pareto (%)", color="#7C3AED", fontsize=8.5)
    ax6_twin.set_ylim(0, 105)
    ax6_twin.legend(fontsize=7.2, loc="upper center")

    plt.tight_layout()
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    no_gui = "--no-gui" in sys.argv
    run_colab_style_visualization(sku_filter="ALL", show_plot=not no_gui)
