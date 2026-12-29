"""Uji aturan jalur sinkronisasi web (web_contract.py)."""
import unittest
from datetime import date
from unittest.mock import patch

from app import web_contract as wc


def row(product, branch, day, qty):
    return {"id": f"{branch}{day}", "product_id": product, "branch_id": branch, "_date": date.fromisoformat(day), "quantity": float(qty)}


class WebContractTests(unittest.TestCase):
    def test_week_starts_on_monday(self):
        self.assertEqual(wc.week_start(date(2026, 12, 20)), date(2026, 12, 14))  # Minggu -> Senin sebelumnya
        self.assertEqual(wc.week_start(date(2026, 12, 21)), date(2026, 12, 21))

    def test_js_rounding(self):
        self.assertEqual(wc.js_round2(2.345), 2.35)
        self.assertEqual(wc.js_round2(0.125), 0.13)

    def test_moving_average_matches_web(self):
        rows = [row("p", "b1", "2026-12-07", 4), row("p", "b1", "2026-12-14", 6), row("p", "b2", "2026-12-15", 8)]
        points, last_week = wc.moving_average_points(rows, "USAGE", 4, 8)
        self.assertEqual(last_week, date(2026, 12, 14))
        b1 = [p for p in points if p["branch_id"] == "b1"]
        self.assertEqual([p["horizon_days"] for p in b1], [7, 14, 21, 28])
        self.assertEqual(b1[0]["forecast_date"], "2026-12-21")
        self.assertEqual(b1[0]["forecast_quantity"], 1.25)  # (4 + 6) / 8 minggu
        self.assertEqual(b1[0]["forecast_method"], "USAGE_MOVING_AVERAGE_8W")
        reconciled = wc.reconcile_product_level(points)
        product = [p for p in reconciled if p["hierarchy_level"] == "PRODUCT" and p["horizon_days"] == 7]
        self.assertEqual(product[0]["forecast_quantity"], 2.25)  # 1.25 + 1.0
        self.assertIsNone(product[0]["branch_id"])

    def test_status_rules(self):
        self.assertEqual(wc.reorder_status(0, 20, 100, 80), "STOCKOUT RISK")
        self.assertEqual(wc.reorder_status(19, 20, 100, 80), "SEGERA ORDER")
        self.assertEqual(wc.reorder_status(24, 20, 100, 80), "PERLU DIPANTAU")
        self.assertEqual(wc.reorder_status(25, 20, 100, 80), "AMAN")
        self.assertEqual(wc.reorder_status(201, 20, 100, 80), "OVERSTOCK")
        self.assertEqual(wc.reorder_status(0, 0, 0, 0), "AMAN")  # cabang tanpa kebutuhan

    def test_pareto_follows_volume_not_region(self):
        branches = [{"id": "1", "branch_name": "SURABAYA"}, {"id": "2", "branch_name": "MAMPANG"},
                    {"id": "3", "branch_name": "BOGOR"}, {"id": "4", "branch_name": "KANTOR"}]
        rows = [row("p", "1", "2026-01-05", 80), row("p", "3", "2026-01-05", 15), row("p", "2", "2026-01-05", 5), row("p", "4", "2026-01-05", 900)]
        pareto = wc.demand_pareto(rows, branches)
        self.assertEqual([(p["branch_name"], p["pareto_class"], p["service_level_pct"]) for p in pareto],
                         [("SURABAYA", "A", 95.0), ("BOGOR", "B", 90.0), ("MAMPANG", "C", 85.0)])
        self.assertEqual(pareto[2]["region"], "JABODETABEK")

    def test_lead_time_priority(self):
        po = [{"branch_id": "1", "transaction_date": "2026-01-01", "delivery_date": "2026-01-05"},
              {"branch_id": "1", "transaction_date": "2026-01-01", "delivery_date": "2026-06-05"},   # > 45 hari diabaikan
              {"branch_id": "2", "transaction_date": "2026-01-01", "delivery_date": None}]
        orders = [{"branch_id": "1", "ordered_at": "2026-02-01T01:00:00Z", "received_at": "2026-02-09T01:00:00Z"}]
        with patch.object(wc, "_all", return_value=orders):
            history = wc.branch_lead_times(po)
        self.assertEqual(history, {"1": 6.0})
        self.assertEqual(wc.resolve_lead_time("1", "AMBON", history, {"lead_time_days": 7}, 7), (6.0, "BRANCH_HISTORY"))
        self.assertEqual(wc.resolve_lead_time("2", "AMBON", history, {"lead_time_days": 9}, 7), (9.0, "PRODUCT"))
        self.assertEqual(wc.resolve_lead_time("2", "AMBON", history, {}, 7), (14.0, "BRANCH_DEFAULT"))
        self.assertEqual(wc.resolve_lead_time("2", "CABANG BARU", history, {}, 7), (7.0, "DEFAULT"))

    def test_demand_proxy_and_regions(self):
        self.assertTrue(wc.is_demand_proxy({"sku": "RETURNED-PROXY-01"}))
        self.assertTrue(wc.is_demand_proxy({"source_description": "Proxy kategori toner"}))
        self.assertFalse(wc.is_demand_proxy({"sku": "W1107A"}))
        self.assertEqual(wc.classify_branch_region("KEBON JERUK")["key"], "JABODETABEK")
        self.assertEqual(wc.classify_branch_region("SURABAYA")["key"], "JAVA_OUTSIDE_JABODETABEK")
        self.assertEqual(wc.classify_branch_region("PALANGKARAYA")["key"], "OUTSIDE_JAVA")

    def test_backtest_and_metrics_match_web(self):
        values = [float(v) for v in range(1, 13)]
        backtest = wc.rolling_origin_backtest(values)
        self.assertEqual(backtest["test_start_index"], 8)
        self.assertEqual(backtest["actual"], [9.0, 10.0, 11.0, 12.0])
        self.assertEqual(backtest["moving_average"], [4.5, 5.5, 6.5, 7.5])
        self.assertEqual(backtest["seasonal_naive"], [8.0, 9.0, 10.0, 11.0])
        self.assertIsNone(wc.rolling_origin_backtest(values[:11]))
        metrics = wc.error_metrics([0, 10], [2, 5])
        self.assertEqual(metrics["mae"], 3.5)
        self.assertEqual(metrics["mape"], 50.0)  # periode actual 0 dilewati, sama seperti web
        self.assertIsNone(wc.error_metrics([0], [1])["mape"])

    def test_forecast_source_prefix(self):
        self.assertEqual(wc.forecast_demand_source("BACKTEST_PURCHASE_ORDER_HISTORY_MOVING_AVERAGE_8W"), "PURCHASE_ORDER_HISTORY")
        self.assertEqual(wc.forecast_demand_source("USAGE_HYBRID_XGBOOST"), "USAGE")
        self.assertEqual(wc.forecast_demand_source("MOVING_AVERAGE"), "RETURNED")


if __name__ == "__main__":
    unittest.main()
