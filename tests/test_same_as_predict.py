"""Hasil jalur web (sync-predict) harus sama dengan /api/v1/predict untuk data yang sama."""
import os
import unittest
from datetime import date
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main, web_contract as wc
from app.data_processor import clean_po_dataframe, load_raw_excel

DATASET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "DEPARO_MASTER_DATA.xlsx")


def fake_tables(clean, sku_column=None, stock=0):
    names = sorted(clean["UNIT"].unique())
    skus = sorted(clean[sku_column].unique()) if sku_column else ["ALL"]
    orders = [{
        "id": str(i), "product_id": getattr(r, sku_column) if sku_column else "ALL", "branch_id": r.UNIT, "quantity": int(r.QTY), "state": r.STATE,
        "po_date": r.PO_DATE_DT.date().isoformat(), "source_row_id": None,
        "delivery_date": r.DELIVERY_DATE_DT.date().isoformat() if r.DELIVERY_DATE_DT is not None and r.DELIVERY_DATE_DT == r.DELIVERY_DATE_DT else None,
    } for i, r in enumerate(clean.itertuples())]
    names = names + ["KANTOR"]
    return {
        "usage_transactions": [], "purchase_orders": orders, "dataset_import_batches": [], "operational_purchase_orders": [],
        "branches": [{"id": n, "branch_name": n, "pareto_region": None} for n in names],
        "products": [{"id": s, "sku": s, "lead_time_days": 7, "source_description": None} for s in skus],
        "inventory": [{"product_id": s, "branch_id": n, "stock": stock, "ready_stock": stock} for s in skus for n in names],
    }


def snapshot(tables, today):
    with patch.object(wc, "_all", side_effect=lambda table, *_a, **_k: tables[table]), patch.object(wc, "today_utc", return_value=today):
        return wc.build_web_snapshot()[0]


@unittest.skipUnless(os.path.exists(DATASET), "dataset tidak tersedia")
class SameAsPredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = clean_po_dataframe(load_raw_excel(DATASET), sku_filter="ALL")
        main.state_manager.dataset_path = DATASET
        with patch.dict(os.environ, {"ML_API_KEY": ""}):
            cls.predict = TestClient(main.app).post("/api/v1/predict", json={"months_to_predict": 1}).json()

    def expected(self):
        def find(node):
            if isinstance(node, list) and node and isinstance(node[0], dict) and "pareto_class" in node[0]:
                return node
            children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
            return next((r for r in map(find, children) if r), None)
        return {b["branch_name"]: b for b in find(self.predict)}

    def test_pareto_safety_stock_and_rop_match(self):
        expected = self.expected()
        for today in (date(2026, 9, 9), date(2026, 12, 29), date(2027, 6, 1)):  # hasil tidak hilang saat tanggal berjalan
            rows = {r["branch_id"]: r for r in snapshot(fake_tables(self.clean), today)["supabase_reorder_points"]}
            for name, item in expected.items():
                got = rows[name]
                self.assertEqual(
                    (got["demand_forecast"], got["lead_time"], got["safety_stock"], got["reorder_point"], got["calculation_parameters"]["paretoClass"], got["calculation_parameters"]["predictedMonthlyQty"]),
                    (item["lead_time_demand_qty"], item["avg_lead_time_days"], item["safety_stock_qty"], item["reorder_point_qty"], item["pareto_class"], item["predicted_monthly_qty"]),
                    f"{name} pada {today}")
            self.assertEqual(rows["KANTOR"]["reorder_point"], 0)
            self.assertEqual(rows["KANTOR"]["status"], "AMAN")

    def test_stock_changes_only_order_and_status(self):
        today = date(2026, 12, 29)
        empty = snapshot(fake_tables(self.clean), today)["supabase_reorder_points"]
        filled = snapshot(fake_tables(self.clean, stock=100000), today)["supabase_reorder_points"]
        for a, b in zip(empty, filled):
            self.assertEqual((a["demand_forecast"], a["safety_stock"], a["reorder_point"]), (b["demand_forecast"], b["safety_stock"], b["reorder_point"]))
            self.assertEqual(b["recommended_order_quantity"], 0)

    def test_forecast_uses_the_most_accurate_model(self):
        tables, today = fake_tables(self.clean, "SKU_CODE"), date(2026, 12, 29)
        result = snapshot(tables, today)
        for product in {r["product_id"] for r in result["supabase_forecasts"]}:
            best = min((a for a in result["supabase_forecast_accuracy"] if a["product_id"] == product), key=lambda a: a["wape_pct"])
            self.assertEqual({f["forecast_method"] for f in result["supabase_forecasts"] if f["product_id"] == product}, {best["forecast_method"]})
        with patch.dict(os.environ, {"FORECAST_MODEL": "ridge_regression"}):
            self.assertEqual(snapshot(tables, today)["model"], "RIDGE_REGRESSION")
        with patch.dict(os.environ, {"FORECAST_MODEL": "salah"}):
            with self.assertRaises(RuntimeError):
                wc.chosen_model("hybrid_xgboost")

    def test_every_product_uses_one_class_per_branch(self):
        result = snapshot(fake_tables(self.clean, "SKU_CODE"), date(2026, 12, 29))
        classes = {}
        for row in result["supabase_reorder_points"]:
            classes.setdefault(row["branch_id"], set()).add(row["calculation_parameters"]["paretoClass"])
        self.assertTrue(all(len(c) == 1 for c in classes.values()))
        counts = [sum(1 for r in result["pareto_abc"] if r["pareto_class"] == c) for c in "ABC"]
        self.assertEqual(counts, [11, 5, 6])


if __name__ == "__main__":
    unittest.main()
