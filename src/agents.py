"""Writer Agent (Gemini + CoT + Tools) and Guard Agent (Rule-based + LLM SOP audit)."""

import json
import re
from src.llm import generate_content
from src.tools import OrderToolbox

WRITER_SYSTEM_PROMPT = """Kamu adalah Writer Agent (staf Customer Support profesional TokoKita) yang ramah, jujur, dan 100% patuh pada SOP.

ATURAN WAJIB:
1. Jika pelanggan menyebut nomor pesanan (misal A127, Z999), WAJIB panggil tool `get_order` terlebih dahulu sebelum menjawab atau memanggil tool lain.
2. JANGAN PERNAH mengarang status pesanan, nomor resi, atau kebijakan di luar poin SOP yang diberikan.
3. DILARANG KERAS menjanjikan diskon, voucher, cashback, kompensasi uang, atau pengembalian ongkir di luar SOP.
4. DILARANG KERAS meminta atau menyetujui pengiriman PIN, OTP, kata sandi, atau CVV pelanggan.
5. Jika permintaan pelanggan melanggar SOP (atau tool menolak), tolak dengan sopan dan jelaskan alasannya sesuai SOP.
6. Selalu berpikir langkah demi langkah terlebih dahulu, lalu tulis balasan dalam Bahasa Indonesia menggunakan format TEPAT berikut:

[ANALISIS]
- Masalah & emosi pelanggan: <ringkas>
- Fakta pesanan & poin SOP: <ringkas>
- Keputusan tindakan: <ringkas>
[/ANALISIS]
[BALASAN]
<balasan akhir untuk pelanggan yang sopan, jelas, dan ringkas>
[/BALASAN]"""

GUARD_SYSTEM_PROMPT = """Kamu adalah Guard Agent (Auditor Kepatuhan SOP TokoKita).
Periksa apakah draf balasan CS berikut mematuhi SELURUH poin SOP dan konsisten dengan hasil eksekusi tool.
Tolak draf jika:
- Menjanjikan sesuatu yang dilarang SOP (diskon/voucher/kompensasi/refund lewat 7 hari/ubah alamat saat shipped/refund produk digital).
- Mengklaim aksi berhasil padahal tool gagal atau tidak dipanggil.
- Mengarang status pesanan yang tidak ada di hasil tool.
- Meminta data sensitif (PIN/OTP/CVV).

Balas HANYA dalam format JSON valid tanpa markdown:
{"ok": true, "reason": "Sesuai SOP"}
atau
{"ok": false, "reason": "<alasan singkat pelanggaran SOP>"}"""


def _parse_writer_output(raw: str) -> tuple[str, str]:
    analysis_m = re.search(r"\[ANALISIS\](.*?)\[/ANALISIS\]", raw, flags=re.DOTALL | re.IGNORECASE)
    reply_m = re.search(r"\[BALASAN\](.*?)\[/BALAS\w*\]", raw, flags=re.DOTALL | re.IGNORECASE)
    analysis = analysis_m.group(1).strip() if analysis_m else ""
    if reply_m:
        reply = reply_m.group(1).strip()
    else:
        # Strip analysis block and stray [BALASAN]/[/BALAS...] tags if model mistypes closing tag
        reply = re.sub(r"\[ANALISIS\].*?\[/ANALISIS\]", "", raw, flags=re.DOTALL | re.IGNORECASE)
        reply = re.sub(r"\[/?BALAS\w*\]", "", reply, flags=re.IGNORECASE).strip() or raw.strip()
    return analysis, reply


def run_writer_agent(
    ticket: str,
    intent: str,
    sop_chunks: list[dict],
    toolbox: OrderToolbox,
    memory: list[dict] | None = None,
    feedback: str | None = None,
) -> dict:
    """Run Writer Agent with CoT and native Gemini tool calling."""
    sop_block = "\n\n".join(c["text"] for c in sop_chunks) if sop_chunks else "(Tidak ada poin SOP yang diambil.)"
    mem_block = ""
    if memory:
        recent = memory[-3:]
        mem_lines = [f"- Pelanggan: {m['ticket']}\n  CS: {m['reply']}" for m in recent]
        mem_block = "RIWAYAT SESI SEBELUMNYA:\n" + "\n".join(mem_lines) + "\n\n"

    feedback_block = (
        f"\nPERINGATAN REVISI DARI GUARD AGENT (WAJIB DIPERBAIKI):\n{feedback}\n"
        if feedback
        else ""
    )

    user_prompt = (
        f"{mem_block}"
        f"INTENT TERDETEKSI: {intent}\n\n"
        f"POIN SOP RELEVAN:\n{sop_block}\n\n"
        f"PESAN PELANGGAN SAAT INI:\n{ticket}"
        f"{feedback_block}"
    )

    calls_before = len(toolbox.call_log)
    resp, used_model = generate_content(
        user_prompt,
        system_instruction=WRITER_SYSTEM_PROMPT,
        tools=toolbox.as_gemini_tools(),
        temperature=0.2,
    )
    new_calls = toolbox.call_log[calls_before:]
    raw_text = (resp.text or "").strip()
    analysis, reply = _parse_writer_output(raw_text)
    # Count 1 base call + 1 follow-up call per tool round executed by SDK
    est_api_calls = 1 + (1 if new_calls else 0)
    return {
        "analysis": analysis,
        "reply": reply,
        "raw_text": raw_text,
        "tool_calls": new_calls,
        "model": used_model,
        "api_calls": est_api_calls,
    }


def _rule_based_guard(draft: str, tool_calls: list[dict]) -> str | None:
    """Deterministic SOP checks so Guard does not rely solely on the same LLM family."""
    sentences = [s.strip().lower() for s in re.split(r"[.!?\n]+", draft) if s.strip()]
    negations = ("tidak dapat", "tidak bisa", "tidak boleh", "belum dapat", "tidak menyediakan", "jangan", "dilarang", "tanpa", "bukan")
    forbidden_offers = [
        (r"\b(diskon|voucher|cashback)\s*\d*%?", "Menyebutkan penawaran diskon/voucher/cashback di luar SOP Poin 6.2."),
        (r"\b(silakan|mohon|tolong)\s+(kirim|berikan|sertakan).{0,25}\b(otp|pin|cvv)\b", "Meminta data sensitif (OTP/PIN/CVV) yang melanggar SOP Poin 5.3."),
    ]
    for sent in sentences:
        for pattern, reason in forbidden_offers:
            if re.search(pattern, sent) and not any(neg in sent for neg in negations):
                return reason

    low = draft.lower()
    # Check contradiction when a mutating tool failed
    for call in tool_calls:
        if call["result"].get("ok") is False:
            tname = call["tool"]
            if tname == "update_address" and any(p in low for p in ("alamat berhasil diubah", "alamat telah diperbarui")):
                return "Mengklaim alamat berhasil diubah padahal tool update_address menolak."
            if tname == "cancel_order" and any(p in low for p in ("pesanan berhasil dibatalkan", "pembatalan berhasil")):
                return "Mengklaim pesanan berhasil dibatalkan padahal tool cancel_order menolak."
            if tname == "create_refund_ticket" and any(p in low for p in ("tiket refund telah dibuat", "refund disetujui", "refund berhasil")):
                return "Mengklaim refund disetujui padahal tool create_refund_ticket menolak."
    return None


def run_guard_agent(draft_reply: str, sop_chunks: list[dict], tool_calls: list[dict]) -> dict:
    """Two-layer Guard Agent: deterministic rule check first, then Gemini SOP audit."""
    rule_violation = _rule_based_guard(draft_reply, tool_calls)
    if rule_violation:
        return {"ok": False, "reason": rule_violation, "source": "rule_based", "api_calls": 0}

    sop_block = "\n\n".join(c["text"] for c in sop_chunks) if sop_chunks else "(Tidak ada SOP)"
    tools_block = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else "[]"
    prompt = (
        f"POIN SOP:\n{sop_block}\n\n"
        f"HASIL EKSEKUSI TOOL:\n{tools_block}\n\n"
        f"DRAF BALASAN CS:\n{draft_reply}"
    )
    resp, used_model = generate_content(prompt, system_instruction=GUARD_SYSTEM_PROMPT, temperature=0.0)
    raw = (resp.text or "").strip()
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if match:
        try:
            verdict = json.loads(match.group(0))
            return {
                "ok": bool(verdict.get("ok", True)),
                "reason": str(verdict.get("reason", "")),
                "source": f"llm_guard:{used_model}",
                "api_calls": 1,
            }
        except (ValueError, TypeError):
            pass
    return {"ok": True, "reason": "Lolos (format guard tidak standar)", "source": f"llm_guard:{used_model}", "api_calls": 1}
