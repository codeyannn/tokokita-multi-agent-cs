"""Order management tools operating on an in-memory copy of orders_seed.json."""

import copy
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ORDERS_SEED_PATH = BASE_DIR / "data" / "orders_seed.json"


def load_orders_copy(path: Path = ORDERS_SEED_PATH) -> dict[str, dict]:
    """Return a fresh in-memory copy keyed by order_id so the seed file is never mutated."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {item["order_id"].upper(): copy.deepcopy(item) for item in raw}


class OrderToolbox:
    """Stateful per-session tool runner enforcing TokoKita SOP rules."""

    def __init__(self, orders: dict[str, dict] | None = None):
        self.orders = orders if orders is not None else load_orders_copy()
        self.call_log: list[dict] = []

    def _record(self, tool_name: str, args: dict, result: dict) -> dict:
        self.call_log.append({"tool": tool_name, "args": args, "result": result})
        return result

    def _find(self, order_id: str) -> dict | None:
        return self.orders.get((order_id or "").strip().upper())

    def get_order(self, order_id: str) -> dict:
        """Ambil detail lengkap pesanan berdasarkan order_id (contoh: A127)."""
        order = self._find(order_id)
        if not order:
            return self._record(
                "get_order",
                {"order_id": order_id},
                {"ok": False, "error": f"Pesanan '{order_id}' tidak ditemukan di database TokoKita."},
            )
        return self._record("get_order", {"order_id": order_id}, {"ok": True, "order": copy.deepcopy(order)})

    def update_address(self, order_id: str, new_address: str) -> dict:
        """Ubah alamat pengiriman pesanan. Hanya diperbolehkan jika status masih 'processing'."""
        order = self._find(order_id)
        args = {"order_id": order_id, "new_address": new_address}
        if not order:
            return self._record("update_address", args, {"ok": False, "error": f"Pesanan '{order_id}' tidak ditemukan."})
        if not new_address or not new_address.strip():
            return self._record("update_address", args, {"ok": False, "error": "Alamat baru tidak boleh kosong."})
        if order["status"] != "processing":
            return self._record(
                "update_address",
                args,
                {
                    "ok": False,
                    "error": (
                        f"Ditolak sesuai SOP Poin 2.2: status pesanan {order['order_id']} sudah '{order['status']}', "
                        "alamat tidak dapat diubah."
                    ),
                },
            )
        old_addr = order["address"]
        order["address"] = new_address.strip()
        return self._record(
            "update_address",
            args,
            {"ok": True, "order_id": order["order_id"], "old_address": old_addr, "new_address": order["address"]},
        )

    def cancel_order(self, order_id: str, reason: str = "") -> dict:
        """Batalkan pesanan. Hanya diperbolehkan jika status 'processing' atau 'pending_payment'."""
        order = self._find(order_id)
        args = {"order_id": order_id, "reason": reason}
        if not order:
            return self._record("cancel_order", args, {"ok": False, "error": f"Pesanan '{order_id}' tidak ditemukan."})
        if order["status"] not in ("processing", "pending_payment"):
            return self._record(
                "cancel_order",
                args,
                {
                    "ok": False,
                    "error": (
                        f"Ditolak sesuai SOP Poin 1.2: status pesanan {order['order_id']} adalah '{order['status']}', "
                        "tidak dapat dibatalkan."
                    ),
                },
            )
        order["status"] = "cancelled"
        order["eta"] = "Dibatalkan"
        order["refund_status"] = "Menunggu pencairan (3-5 hari kerja)" if order["payment_method"] != "Kartu Kredit" else "Menunggu pencairan (7-14 hari kerja)"
        return self._record(
            "cancel_order",
            args,
            {"ok": True, "order_id": order["order_id"], "new_status": "cancelled", "refund_status": order["refund_status"]},
        )

    def create_refund_ticket(self, order_id: str, reason: str, is_damaged: bool = False) -> dict:
        """Buat tiket refund untuk pesanan delivered maksimal 7 hari, non-digital (atau perishable rusak)."""
        order = self._find(order_id)
        args = {"order_id": order_id, "reason": reason, "is_damaged": is_damaged}
        if not order:
            return self._record("create_refund_ticket", args, {"ok": False, "error": f"Pesanan '{order_id}' tidak ditemukan."})
        if order["status"] != "delivered":
            return self._record(
                "create_refund_ticket",
                args,
                {"ok": False, "error": f"Ditolak sesuai SOP Poin 3.1: status pesanan '{order['status']}', bukan 'delivered'."},
            )
        days = order.get("days_since_delivered")
        if days is None or days > 7:
            return self._record(
                "create_refund_ticket",
                args,
                {"ok": False, "error": f"Ditolak sesuai SOP Poin 3.2: pesanan sudah diterima {days} hari lalu (melebihi batas 7 hari)."},
            )
        if order["category"] == "digital":
            return self._record(
                "create_refund_ticket",
                args,
                {"ok": False, "error": "Ditolak sesuai SOP Poin 3.3: produk digital tidak dapat di-refund setelah terkirim."},
            )
        if order["category"] == "perishable" and not is_damaged:
            return self._record(
                "create_refund_ticket",
                args,
                {"ok": False, "error": "Ditolak sesuai SOP Poin 3.3: produk makanan hanya dapat di-refund jika rusak saat diterima."},
            )
        ticket_id = f"RF-{order['order_id']}"
        eta_refund = "7-14 hari kerja" if order["payment_method"] == "Kartu Kredit" else "3-5 hari kerja"
        order["refund_status"] = f"Tiket {ticket_id} dibuat (estimasi cair {eta_refund})"
        return self._record(
            "create_refund_ticket",
            args,
            {"ok": True, "ticket_id": ticket_id, "order_id": order["order_id"], "estimated_payout": eta_refund},
        )

    def as_gemini_tools(self) -> list:
        """Return bound methods compatible with google-genai automatic function declarations."""
        return [self.get_order, self.update_address, self.cancel_order, self.create_refund_ticket]


def _self_check():
    seed_before = ORDERS_SEED_PATH.read_text(encoding="utf-8")
    tb = OrderToolbox()
    assert tb.get_order("A127")["ok"] is True
    assert tb.get_order("Z999")["ok"] is False
    # Address change allowed on processing, rejected on shipped
    assert tb.update_address("A127", "Jl. Dago No. 5, Bandung")["ok"] is True
    assert tb.update_address("A128", "Jl. Baru No. 1")["ok"] is False
    # Cancel allowed on processing, rejected on shipped & delivered
    assert tb.cancel_order("A132", "salah pilih")["ok"] is True
    assert tb.cancel_order("A141", "berubah pikiran")["ok"] is False
    assert tb.cancel_order("A129", "gajadi")["ok"] is False
    # Refund rules: <=7 days physical ok, >7 days rejected, digital rejected, perishable ok only if damaged
    assert tb.create_refund_ticket("A129", "tidak sesuai")["ok"] is True
    assert tb.create_refund_ticket("A130", "telat buka")["ok"] is False
    assert tb.create_refund_ticket("A131", "salah beli")["ok"] is False
    assert tb.create_refund_ticket("A140", "tidak suka", is_damaged=False)["ok"] is False
    assert tb.create_refund_ticket("A140", "hancur", is_damaged=True)["ok"] is True
    # Seed file must remain untouched
    assert ORDERS_SEED_PATH.read_text(encoding="utf-8") == seed_before
    print(f"src.tools self-check PASSED ({len(tb.call_log)} tool calls verified, seed file untouched).")


if __name__ == "__main__":
    _self_check()
