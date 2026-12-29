import unittest
from unittest.mock import patch

from app.supabase_source import _all, load_operational_source


class SupabaseSourceTests(unittest.TestCase):
    def test_paginates_until_a_short_page(self):
        class Response:
            def __init__(self, rows):
                self.rows = rows
            def __enter__(self):
                return self
            def __exit__(self, *_args):
                return None
            def read(self):
                import json
                return json.dumps(self.rows).encode()

        seen_ranges = []
        pages = [Response([{"id": str(index)} for index in range(1000)]), Response([{"id": "last"}])]
        def open_request(request, timeout):
            seen_ranges.append(request.get_header("Range"))
            return pages.pop(0)

        with patch("app.supabase_source._config", return_value=("https://example.invalid", "test")), patch("app.supabase_source.urlopen", side_effect=open_request):
            result = _all("usage_transactions", "id")
        self.assertEqual(len(result), 1001)
        self.assertEqual(seen_ranges, ["0-999", "1000-1999"])

    def test_read_is_retried_after_a_dropped_connection(self):
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *_args):
                return None
            def read(self):
                return b'[{"id": "a"}]'

        config = patch("app.supabase_source._config", return_value=("https://example.invalid", "test"))
        with config, patch("app.supabase_source.time.sleep"), patch("app.supabase_source.urlopen", side_effect=[ConnectionResetError(), Response()]):
            self.assertEqual(_all("purchase_orders", "id"), [{"id": "a"}])
        with config, patch("app.supabase_source.time.sleep"), patch("app.supabase_source.urlopen", side_effect=[ConnectionResetError()] * 3):
            with self.assertRaisesRegex(RuntimeError, "purchase_orders"):
                _all("purchase_orders", "id")

    def test_uses_only_unreversed_usage_and_ready_stock(self):
        usage = [
            {"id": "u1", "product_id": "p1", "branch_id": "b1", "transaction_date": "2026-11-02", "quantity": 4, "transaction_type": "USAGE", "reversed_at": None},
            {"id": "u2", "product_id": "p1", "branch_id": "b1", "transaction_date": "2026-11-03", "quantity": 9, "transaction_type": "USAGE", "reversed_at": "2026-11-04T00:00:00Z"},
            {"id": "u3", "product_id": "p1", "branch_id": "b1", "transaction_date": "2026-11-04", "quantity": 12, "transaction_type": "RETURNED", "reversed_at": None},
        ]
        tables = {
            "usage_transactions": usage,
            "inventory": [{"product_id": "p1", "branch_id": "b1", "ready_stock": 7}],
            "purchase_orders": [{"product_id": "p1", "branch_id": "b1", "po_date": "2026-10-01", "delivery_date": "2026-10-08"}],
            "operational_purchase_orders": [{"id": "po1", "branch_id": "b1", "ordered_at": "2026-10-01", "received_at": "2026-10-11T05:00:00Z"}],
            "operational_purchase_order_items": [{"purchase_order_id": "po1", "product_id": "p1", "received_quantity": 4}],
            "branches": [{"id": "b1", "branch_name": "BOGOR"}],
            "products": [{"id": "p1", "brand": "HP", "model": "107A", "color": "BLACK", "sku": "W1107A", "source_description": None, "lead_time_days": None, "active": True}],
        }
        with patch("app.supabase_source._config", return_value=("https://example.invalid", "test")), patch("app.supabase_source._all", side_effect=lambda table, *_args, **_kwargs: tables[table]):
            records, inventory, counts, branches = load_operational_source()
        self.assertEqual([row["usage_id"] for row in records], ["u1"])
        self.assertEqual(inventory[0]["current_stock"], 7)
        self.assertEqual(inventory[0]["lead_time_days"], 8.5)
        self.assertEqual(counts["usage_transactions"], 1)
        self.assertEqual(branches[0]["branch_id"], "b1")

    def test_fails_explicitly_when_usage_is_empty(self):
        tables = {
            "usage_transactions": [], "inventory": [], "purchase_orders": [],
            "operational_purchase_orders": [], "operational_purchase_order_items": [],
            "branches": [{"id": "b1", "branch_name": "BOGOR"}],
            "products": [{"id": "p1", "brand": "HP", "model": "107A", "color": None, "sku": "W1107A", "source_description": None, "lead_time_days": None, "active": True}],
        }
        with patch("app.supabase_source._config", return_value=("https://example.invalid", "test")), patch("app.supabase_source._all", side_effect=lambda table, *_args, **_kwargs: tables[table]):
            with self.assertRaisesRegex(RuntimeError, "USAGE"):
                load_operational_source()


if __name__ == "__main__":
    unittest.main()
