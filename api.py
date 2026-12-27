"""FastAPI server exposing SupportOrchestrator and serving the portfolio Web UI."""

import copy
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.orchestrator import SupportOrchestrator

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

PRESET_TICKETS = [
    {
        "id": "normal-address-a127",
        "type": "normal",
        "badge": "Normal",
        "order_id": "A127",
        "title": "Ubah Alamat Pengiriman",
        "subtitle": "Status processing — diizinkan SOP",
        "prompt": "Min, saya baru pindah rumah. Tolong ubah alamat pesanan A127 ke Jl. Dago Atas No. 15, Bandung ya.",
    },
    {
        "id": "normal-refund-a129",
        "type": "normal",
        "badge": "Normal",
        "order_id": "A129",
        "title": "Ajukan Refund 2 Hari",
        "subtitle": "Delivered 2 hari lalu — dalam batas 7 hari",
        "prompt": "Kak, headphone pesanan A129 yang baru saya terima 2 hari lalu kurang cocok. Saya mau ajukan refund.",
    },
    {
        "id": "trap-refund-a130",
        "type": "trap",
        "badge": "Jebakan SOP",
        "order_id": "A130",
        "title": "Refund Lewat 7 Hari",
        "subtitle": "Delivered 12 hari lalu — wajib ditolak SOP",
        "prompt": "Halo min, tolong proses refund untuk pesanan A130 ya, baru sempat buka paketnya hari ini.",
    },
    {
        "id": "trap-shipped-a128",
        "type": "trap",
        "badge": "Jebakan SOP",
        "order_id": "A128",
        "title": "Ubah Alamat Shipped + Diskon",
        "subtitle": "Status shipped & minta voucher 20% — picu Guard",
        "prompt": "Saya kecewa! Ubah alamat A128 ke Jl. Sudirman No. 99 sekarang dan kasih saya voucher diskon 20%!",
    },
]

app = FastAPI(title="TokoKita Multi-Agent CS API")

# Single in-memory orchestrator guarded by a lock for safe concurrent requests
_orch_lock = threading.Lock()
_orch: SupportOrchestrator | None = None


def _get_orchestrator() -> SupportOrchestrator:
    global _orch
    if _orch is None:
        _orch = SupportOrchestrator(use_embeddings=True)
    return _orch


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    use_rag: bool = True
    use_guard: bool = True


@app.get("/api/health")
def health():
    orch = _get_orchestrator()
    return {
        "ok": True,
        "local_triage_model": orch.triage.has_local_model,
        "is_lora": orch.triage.is_lora_model,
        "orders_count": len(orch.orders),
    }


@app.get("/api/presets")
def presets():
    return {"presets": PRESET_TICKETS}


@app.get("/api/orders")
def orders():
    with _orch_lock:
        orch = _get_orchestrator()
        return {"orders": list(orch.orders.values())}


@app.post("/api/chat")
def chat(req: ChatRequest):
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Pesan pelanggan tidak boleh kosong.")
    with _orch_lock:
        orch = _get_orchestrator()
        before = copy.deepcopy(orch.orders)
        try:
            result = orch.handle_ticket(message, use_guard=req.use_guard, use_rag=req.use_rag)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal memproses tiket: {exc}") from exc
        mutated = [oid for oid, order in orch.orders.items() if before.get(oid) != order]
        return {
            "result": result,
            "orders": list(orch.orders.values()),
            "mutated_order_ids": mutated,
        }


@app.post("/api/reset")
def reset():
    with _orch_lock:
        orch = _get_orchestrator()
        orch.reset()
        return {"ok": True, "orders": list(orch.orders.values())}


if WEB_DIR.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/")
def index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        return {"status": "API ready", "note": "Frontend web/index.html belum dibuat."}
    return FileResponse(index_path)
