"""Server-side Supabase reader/writer for production ML synchronization."""
import json
import math
import os
import time
from typing import Any, Dict, List, Tuple
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from datetime import date


READ_ATTEMPTS = 3  # pembacaan aman diulang bila koneksi terputus sesaat
READ_TIMEOUT_SECONDS = 40


def _config() -> Tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("Railway membutuhkan SUPABASE_URL dan SUPABASE_SERVICE_ROLE_KEY untuk membaca data operasional.")
    return url, key


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


def _request(path: str, *, query: Dict[str, str] | None = None, method: str = "GET", body: Any = None, prefer: str | None = None) -> Any:
    url, key = _config()
    suffix = f"?{urlencode(query)}" if query else ""
    headers = {"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json"}
    payload = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        payload = json.dumps(_json_safe(body), separators=(",", ":"), allow_nan=False).encode()
    if prefer:
        headers["Prefer"] = prefer
    request = Request(f"{url}/rest/v1/{path}{suffix}", data=payload, headers=headers, method=method)
    try:
        with urlopen(request, timeout=120) as response:
            raw = response.read()
            return json.loads(raw) if raw else None
    except HTTPError as exc:
        # Never include request headers or environment values in surfaced errors.
        detail = exc.read().decode("utf-8", errors="replace")[:600]
        raise RuntimeError(f"Supabase REST {path} gagal (HTTP {exc.code}): {detail}") from None
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Supabase REST {path} tidak dapat dihubungi: {exc.reason if isinstance(exc, URLError) else 'timeout'}") from None


def _read_page(request: Request, table: str) -> Any:
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            with urlopen(request, timeout=READ_TIMEOUT_SECONDS) as response:
                return json.loads(response.read() or b"[]")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:600]
            raise RuntimeError(f"Supabase REST {table} gagal (HTTP {exc.code}): {detail}") from None
        except (URLError, ConnectionError, TimeoutError, IncompleteRead) as exc:
            if attempt == READ_ATTEMPTS:
                reason = exc.reason if isinstance(exc, URLError) else type(exc).__name__
                raise RuntimeError(f"Supabase REST {table} tidak dapat dihubungi: {reason}") from None
            time.sleep(attempt)


def _all(table: str, select: str, filters: Dict[str, str] | None = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for start in range(0, 10_000_000, 1000):
        query = {"select": select, "order": "id.asc", **(filters or {})}
        url, key = _config()
        request = Request(
            f"{url}/rest/v1/{table}?{urlencode(query)}",
            headers={"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json", "Range-Unit": "items", "Range": f"{start}-{start + 999}"},
        )
        page = _read_page(request, table)
        if not isinstance(page, list):
            raise RuntimeError(f"Supabase REST {table} mengembalikan format yang tidak valid.")
        rows.extend(page)
        if len(page) < 1000:
            return rows
    raise RuntimeError(f"Pembacaan Supabase {table} melewati batas aman pagination.")


def load_operational_source() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int], List[Dict[str, str]]]:
    """Return normalized usage records, ready stock and auditable source counts."""
    # Fail early if the production service credentials are not configured.
    _config()
    usages = _all("usage_transactions", "id,product_id,branch_id,transaction_date,quantity,transaction_type,reversed_at", {
        "transaction_type": "eq.USAGE", "reversed_at": "is.null", "product_id": "not.is.null", "branch_id": "not.is.null",
    })
    inventories = _all("inventory", "product_id,branch_id,ready_stock")
    receipt_rows = _all("purchase_orders", "product_id,branch_id,po_date,delivery_date", {
        "po_date": "not.is.null", "delivery_date": "not.is.null", "branch_id": "not.is.null", "product_id": "not.is.null",
    })
    received_orders = _all("operational_purchase_orders", "id,branch_id,ordered_at,received_at", {
        "status": "eq.RECEIVED", "received_at": "not.is.null",
    })
    received_items = _all("operational_purchase_order_items", "purchase_order_id,product_id,received_quantity")
    branches = _all("branches", "id,branch_name")
    products = _all("products", "id,brand,model,color,sku,source_description,lead_time_days,active")
    branch_by_id = {str(row["id"]): row for row in branches if row.get("id")}
    product_by_id = {str(row["id"]): row for row in products if row.get("id") and row.get("active", True)}
    receipt_lead_times: Dict[Tuple[str, str], List[int]] = {}
    for row in receipt_rows:
        try:
            days = (date.fromisoformat(str(row["delivery_date"])[:10]) - date.fromisoformat(str(row["po_date"])[:10])).days
        except (KeyError, ValueError, TypeError):
            continue
        if 0 <= days <= 45:
            key = (str(row["product_id"]), str(row["branch_id"]))
            receipt_lead_times.setdefault(key, []).append(days)
    order_by_id = {str(row["id"]): row for row in received_orders if row.get("id")}
    for item in received_items:
        order = order_by_id.get(str(item.get("purchase_order_id")))
        if not order or not order.get("received_at") or not order.get("ordered_at") or not item.get("product_id"):
            continue
        try:
            days = (date.fromisoformat(str(order["received_at"])[:10]) - date.fromisoformat(str(order["ordered_at"])[:10])).days
            quantity = int(item.get("received_quantity") or 0)
        except (ValueError, TypeError):
            continue
        if 0 <= days <= 45 and quantity > 0:
            key = (str(item["product_id"]), str(order["branch_id"]))
            receipt_lead_times.setdefault(key, []).append(days)

    def lead_time_for(product: Dict[str, Any], branch_id: str) -> Any:
        configured = product.get("lead_time_days")
        if configured is not None and float(configured) > 0:
            return configured
        history = receipt_lead_times.get((str(product["id"]), branch_id), [])
        return (sum(history) / len(history)) if history else None

    records: List[Dict[str, Any]] = []
    for row in usages:
        if row.get("transaction_type") != "USAGE":
            continue
        branch = branch_by_id.get(str(row.get("branch_id")))
        product = product_by_id.get(str(row.get("product_id")))
        try:
            quantity = int(row.get("quantity"))
        except (TypeError, ValueError):
            continue
        tx_date = row.get("transaction_date")
        if not branch or not product or not branch.get("branch_name") or not tx_date or quantity <= 0 or row.get("reversed_at") is not None:
            continue
        sku = str(product.get("sku") or product.get("source_description") or "").strip()
        if not sku:
            continue
        identity_text = " ".join(str(product.get(key) or "") for key in ("brand", "model", "sku", "source_description")).upper()
        model_sku = "HP 110A" if "110A" in identity_text else "HP 107A" if "107A" in identity_text or "W1107A" in identity_text else None
        records.append({
            "usage_id": row["id"], "product_id": str(product["id"]), "branch_id": str(branch["id"]),
            "branch_name": str(branch["branch_name"]), "date": str(tx_date)[:10], "quantity": quantity,
            "sku": sku, "model_sku": model_sku, "lead_time_days": lead_time_for(product, str(branch["id"])),
            "product": {"id": str(product["id"]), "brand": product.get("brand"), "model": product.get("model"), "color": product.get("color"), "sku": sku},
        })
    inventory: List[Dict[str, Any]] = []
    for row in inventories:
        branch = branch_by_id.get(str(row.get("branch_id")))
        product = product_by_id.get(str(row.get("product_id")))
        if not branch or not product:
            continue
        try:
            ready_stock = max(0, int(row.get("ready_stock") or 0))
        except (TypeError, ValueError):
            continue
        inventory.append({
            "product_id": str(product["id"]), "branch_id": str(branch["id"]),
            "branch_name": str(branch["branch_name"]), "sku": str(product.get("sku") or product.get("source_description") or ""),
            "current_stock": ready_stock, "lead_time_days": lead_time_for(product, str(branch["id"])),
        })
    if not records:
        raise RuntimeError("Tidak ada usage_transactions bertipe USAGE yang valid dan belum di-reverse.")
    catalog = [{"branch_id": str(row["id"]), "branch_name": str(row["branch_name"])} for row in branches if row.get("id") and row.get("branch_name")]
    return records, inventory, {"usage_transactions": len(records), "inventory_rows": len(inventory), "receipt_rows_for_lead_time": len(receipt_rows) + len(received_items), "products": len(product_by_id), "branches": len(branch_by_id)}, catalog


def persist_results(results: Dict[str, Any], model: str, demand_source: str, source_counts: Dict[str, int]) -> str:
    result = _request("rpc/persist_ml_sync_run", method="POST", body={
        "p_results": results, "p_model": model, "p_demand_source": demand_source, "p_source_counts": source_counts,
    })
    if not isinstance(result, str):
        raise RuntimeError("Supabase tidak mengembalikan run_id setelah penyimpanan ML.")
    return result


def get_latest_results() -> Dict[str, Any] | None:
    runs = _request("rpc/get_latest_ml_sync_run", method="POST", body={})
    if not isinstance(runs, list) or not runs:
        return None
    run = runs[0]
    if not isinstance(run, dict) or run.get("status") != "SUCCEEDED" or not isinstance(run.get("results"), dict):
        return None
    return {"run_id": run.get("id"), "status": run.get("status"), "model": run.get("model"), "demand_source": run.get("demand_source"),
            "source_counts": run.get("source_counts") or {}, "counts": {"forecasts": run.get("forecast_count", 0), "forecast_accuracy": run.get("accuracy_count", 0), "reorder_points": run.get("reorder_point_count", 0)},
            "completed_at": run.get("completed_at"), **run["results"]}
