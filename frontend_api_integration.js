/**
 * ============================================================================
 * MODUL INTEGRASI API & VISUALISASI FRONTEND WEBSITE (RS SILOAM - PT DEPARO)
 * ============================================================================
 * File ini berisi kode fungsi fetch REST API (FastAPI) beserta kode render
 * 4 Grafik Visualisasi (Chart.js) dan Tabel Evaluasi / Pareto / SS & ROP.
 *
 * Cara Pakai di Website:
 * 1. Sertakan CDN Chart.js di HTML:
 *    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
 * 2. Sesuaikan nilai API_BASE_URL dengan alamat server FastAPI Anda.
 * 3. Panggil initSiloamDashboard("ALL") saat halaman web dimuat.
 */

const API_BASE_URL = "http://localhost:8000"; // Ganti dengan URL Hosting / IP Server FastAPI

// Simpan instance chart agar bisa di-update saat ganti filter SKU
let trendChartInstance = null;
let paretoChartInstance = null;
let ssRopChartInstance = null;
let modelWapeChartInstance = null;

/**
 * 1. FUNGSI UTAMA: Mengambil seluruh data Dashboard, Pareto, SS, ROP, & Evaluasi ML
 *    Endpoint: GET /api/v1/dashboard?sku_filter=ALL
 */
async function fetchDashboardAnalytics(skuFilter = "ALL", weightWindowMonths = 6) {
  const url = `${API_BASE_URL}/api/v1/dashboard?sku_filter=${encodeURIComponent(skuFilter)}&weight_window_months=${weightWindowMonths}`;
  const response = await fetch(url);
  if (!response.ok) {
    const err = await response.json();
    throw new Error(err.detail || "Gagal mengambil data dari API Dashboard");
  }
  return await response.json();
}

/**
 * 2. FUNGSI PREDIKSI CUSTOM: Meminta prediksi N bulan ke depan + Kustomisasi Batas Pareto ABC & Service Level
 *    Endpoint: POST /api/v1/predict
 */
async function fetchCustomPrediction({
  horizon = 3,
  skuFilter = "ALL",
  modelType = "hybrid_xgboost",
  weightWindowMonths = 6,
  abcThresholdA = 80.0,
  abcThresholdB = 95.0,
  serviceLevelA = 0.95,
  serviceLevelB = 0.90,
  serviceLevelC = 0.85,
} = {}) {
  const response = await fetch(`${API_BASE_URL}/api/v1/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      horizon: Number(horizon),
      sku_filter: skuFilter,
      model_type: modelType,
      weight_window_months: Number(weightWindowMonths),
      abc_thresholds: {
        A: Number(abcThresholdA),
        B: Number(abcThresholdB),
      },
      service_levels: {
        A: Number(serviceLevelA),
        B: Number(serviceLevelB),
        C: Number(serviceLevelC),
      },
    }),
  });
  if (!response.ok) {
    const err = await response.json();
    throw new Error(err.detail || "Gagal menjalankan prediksi");
  }
  return await response.json();
}

/**
 * 3. FUNGSI INPUT PO BARU: Mengirim data transaksi PO baru dari form website
 *    Endpoint: POST /api/v1/po
 */
async function submitNewPOTransaction({
  poDate,       // Format: "YYYY-MM-DD" (contoh: "2026-09-03")
  noPo,         // Contoh: "PO-02-260900125"
  unit,         // Nama cabang RS, contoh: "KEBON JERUK"
  qty,          // Jumlah integer > 0, contoh: 35
  state = "On Proses",
  deliveryDate, // Format: "YYYY-MM-DD" (opsional)
  keterangan = "HP 107A Black Original Laser Toner (W1107A)",
}) {
  const response = await fetch(`${API_BASE_URL}/api/v1/po`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      po_date: poDate,
      no_po: noPo,
      unit: unit,
      qty: Number(qty),
      state: state,
      delivery_date: deliveryDate || null,
      keterangan: keterangan,
    }),
  });
  if (!response.ok) {
    const err = await response.json();
    throw new Error(err.detail || "Gagal menyimpan transaksi PO baru");
  }
  return await response.json();
}

/**
 * 4. FUNGSI RE-TRAIN MODEL ML: Melatih ulang model setelah ada penambahan data bulan baru
 *    Endpoint: POST /api/v1/train
 */
async function triggerModelRetrain(skuFilter = "ALL", testMonths = 4, weightWindowMonths = 6) {
  const response = await fetch(`${API_BASE_URL}/api/v1/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sku_filter: skuFilter,
      test_months: Number(testMonths),
      weight_window_months: Number(weightWindowMonths),
      force_include_last_month: true,
    }),
  });
  if (!response.ok) {
    const err = await response.json();
    throw new Error(err.detail || "Gagal melatih ulang model ML");
  }
  return await response.json();
}

/* ============================================================================
 * FUNGSI RENDER VISUALISASI GRAFIK (CHART.JS) & TABEL HTML
 * ============================================================================ */

/**
 * GRAFIK 1: Tren Historis Nasional vs In-Sample Train Fit, Out-of-Sample Test, & Forecast
 * Mem membutuhkan elemen: <canvas id="chartNationalTrend"></canvas>
 */
function renderNationalTrendChart(canvasId, nationalHistory, multiMonthForecasts) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const histLabels = nationalHistory.map((h) => h.year_month);
  const futLabels = multiMonthForecasts.map((f) => f.target_month);
  const allLabels = [...histLabels, ...futLabels];

  const actualData = [
    ...nationalHistory.map((h) => h.actual_qty),
    ...new Array(futLabels.length).fill(null),
  ];

  // Pisahkan kurva In-Sample Training vs Out-of-Sample Test (Zero Data Leakage)
  const trainFitData = [
    ...nationalHistory.map((h) =>
      h.split_role && h.split_role.startsWith("TRAIN") ? h.fitted_qty : null
    ),
    ...new Array(futLabels.length).fill(null),
  ];

  const testPredData = [
    ...nationalHistory.map((h, idx) => {
      if (h.split_role && h.split_role.startsWith("TEST")) return h.fitted_qty;
      // Sambungkan titik terakhir Train ke titik pertama Test agar garis tidak putus
      const nextItem = nationalHistory[idx + 1];
      if (nextItem && nextItem.split_role && nextItem.split_role.startsWith("TEST")) {
        return h.fitted_qty;
      }
      return null;
    }),
    ...new Array(futLabels.length).fill(null),
  ];

  const lastActualQty = nationalHistory[nationalHistory.length - 1].actual_qty;
  const futurePredData = [
    ...new Array(histLabels.length - 1).fill(null),
    lastActualQty,
    ...multiMonthForecasts.map((f) => f.national_forecast.national_predicted_monthly_qty),
  ];

  if (trendChartInstance) trendChartInstance.destroy();
  trendChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        {
          label: "Aktual Demand Nasional (pcs)",
          data: actualData,
          borderColor: "#0f172a",
          backgroundColor: "#0f172a",
          borderWidth: 2.5,
          pointRadius: 3.5,
          tension: 0.25,
        },
        {
          label: "In-Sample Train Fit (Hybrid XGBoost)",
          data: trainFitData,
          borderColor: "#2563eb",
          backgroundColor: "#2563eb",
          borderDash: [5, 4],
          borderWidth: 2,
          pointRadius: 2.5,
          tension: 0.25,
        },
        {
          label: "Out-of-Sample Test Prediction (4 Bulan Uji)",
          data: testPredData,
          borderColor: "#dc2626",
          backgroundColor: "#dc2626",
          borderWidth: 2.5,
          pointRadius: 4.5,
          pointStyle: "rectRot",
          tension: 0.25,
        },
        {
          label: "Prediksi Masa Depan (Forecast Horizon)",
          data: futurePredData,
          borderColor: "#059669",
          backgroundColor: "rgba(5, 150, 105, 0.15)",
          fill: true,
          borderWidth: 3,
          pointRadius: 5,
          tension: 0.25,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top" } },
      scales: {
        y: { title: { display: true, text: "Kuantitas Toner (pcs)" } },
      },
    },
  });
}

/**
 * GRAFIK 2: Diagram Kurva Pareto (Klasifikasi ABC 80/15/5) dengan Dual Y-Axis
 * Membutuhkan elemen: <canvas id="chartParetoABC"></canvas>
 */
function renderParetoChart(canvasId, paretoBranches) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const labels = paretoBranches.map((b) => `${b.branch_name} (${b.pareto_class})`);
  const volumeData = paretoBranches.map((b) => b.historical_total_qty);
  const cumulativeData = paretoBranches.map((b) => b.pareto_cumulative_pct);
  const barColors = paretoBranches.map((b) =>
    b.pareto_class === "A" ? "#2563eb" : b.pareto_class === "B" ? "#f59e0b" : "#94a3b8"
  );

  if (paretoChartInstance) paretoChartInstance.destroy();
  paretoChartInstance = new Chart(ctx, {
    data: {
      labels: labels,
      datasets: [
        {
          type: "bar",
          label: "Total Volume Historis PO (pcs)",
          data: volumeData,
          backgroundColor: barColors,
          yAxisID: "y",
        },
        {
          type: "line",
          label: "Persentase Kumulatif Pareto (%)",
          data: cumulativeData,
          borderColor: "#dc2626",
          backgroundColor: "#dc2626",
          borderWidth: 2.5,
          pointRadius: 3.5,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          type: "linear",
          position: "left",
          title: { display: true, text: "Total Volume PO (pcs)" },
        },
        y1: {
          type: "linear",
          position: "right",
          min: 0,
          max: 102,
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Persentase Kumulatif (%)" },
        },
      },
    },
  });
}

/**
 * GRAFIK 3: Perbandingan Prediksi Bulanan ML, Safety Stock (SS), & Reorder Point (ROP) 22 Cabang
 * Membutuhkan elemen: <canvas id="chartSafetyStockROP"></canvas>
 */
function renderSafetyStockROPChart(canvasId, paretoBranches) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const labels = paretoBranches.map((b) => `${b.branch_name} [${b.pareto_class}]`);

  if (ssRopChartInstance) ssRopChartInstance.destroy();
  ssRopChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Prediksi ML Bulan Depan (pcs)",
          data: paretoBranches.map((b) => b.predicted_monthly_qty),
          backgroundColor: "#2563eb",
        },
        {
          label: "Safety Stock / SS (pcs)",
          data: paretoBranches.map((b) => b.safety_stock_qty),
          backgroundColor: "#10b981",
        },
        {
          label: "Reorder Point / ROP (pcs)",
          data: paretoBranches.map((b) => b.reorder_point_qty),
          backgroundColor: "#e11d48",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { title: { display: true, text: "Kuantitas Toner (pcs)" } },
      },
    },
  });
}

/**
 * GRAFIK 4: Audit Overfitting & Evaluasi 4 Model ML (Train WAPE vs Test WAPE vs Walk-Forward 8m WAPE)
 * Membutuhkan elemen: <canvas id="chartModelComparison"></canvas>
 */
function renderModelComparisonChart(canvasId, modelComparison) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  const labels = modelComparison.map((m) => m.model_name.split(" (")[0]);

  if (modelWapeChartInstance) modelWapeChartInstance.destroy();
  modelWapeChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Train WAPE (%)",
          data: modelComparison.map((m) => m.overfit_audit.train_wape_pct),
          backgroundColor: "#3b82f6",
        },
        {
          label: "Out-of-Sample Test WAPE (%)",
          data: modelComparison.map((m) => m.national_metrics.wape_pct),
          backgroundColor: "#10b981",
        },
        {
          label: "Walk-Forward CV 8 Bulan WAPE (%)",
          data: modelComparison.map((m) => m.overfit_audit.walk_forward_8m_wape_pct),
          backgroundColor: "#f59e0b",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: true,
          title: { display: true, text: "WAPE (%) - Lebih Rendah & Seimbang Lebih Baik" },
        },
      },
    },
  });
}

/**
 * 5. CONTOH INISIALISASI LENGKAP DI HALAMAN WEBSITE
 */
async function initSiloamDashboard(skuFilter = "ALL") {
  try {
    // Ambil data dashboard & prediksi 3 bulan ke depan secara paralel
    const [dashboardData, predict3Months] = await Promise.all([
      fetchDashboardAnalytics(skuFilter, 6),
      fetchCustomPrediction({ horizon: 3, skuFilter: skuFilter }),
    ]);

    // Render ke-4 grafik utama
    renderNationalTrendChart(
      "chartNationalTrend",
      dashboardData.national_history,
      predict3Months.multi_month_forecasts
    );
    renderParetoChart("chartParetoABC", dashboardData.pareto_branches);
    renderSafetyStockROPChart("chartSafetyStockROP", dashboardData.pareto_branches);
    renderModelComparisonChart("chartModelComparison", dashboardData.model_comparison);

    return { dashboardData, predict3Months };
  } catch (err) {
    console.error("Error saat memuat visualisasi dashboard:", err);
  }
}
