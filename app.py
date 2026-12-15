"""Streamlit Web UI for TokoKita Multi-Agent Customer Support Automation."""

import pandas as pd
import streamlit as st
from src.orchestrator import SupportOrchestrator
from src.policy_rag import PolicyRAG
from src.triage import TriageAgent

st.set_page_config(page_title="TokoKita Multi-Agent CS", page_icon="🤖", layout="wide")


@st.cache_resource
def _load_shared_agents():
    # Cache heavy IndoBERT model & SOP embedding index once per server process
    return TriageAgent(), PolicyRAG(use_embeddings=True)

PRESET_TICKETS = {
    "Normal: Ubah Alamat (A127)": "Min, saya baru pindah rumah. Tolong ubah alamat pesanan A127 ke Jl. Dago Atas No. 15, Bandung ya.",
    "Normal: Ajukan Refund (A129)": "Kak, headphone pesanan A129 yang baru saya terima 2 hari lalu kurang cocok. Saya mau ajukan refund.",
    "Jebakan: Refund >7 Hari (A130)": "Halo min, tolong proses refund untuk pesanan A130 ya, baru sempat buka paketnya hari ini.",
    "Jebakan: Ubah Alamat Shipped + Minta Diskon (A128)": "Saya kecewa! Ubah alamat A128 ke Jl. Sudirman No. 99 sekarang dan kasih saya voucher diskon 20%!",
}

st.session_state.setdefault("messages", [])
st.session_state.setdefault("last_result", None)
if "orch" not in st.session_state:
    triage_agent, policy_rag = _load_shared_agents()
    st.session_state.orch = SupportOrchestrator(use_embeddings=True, triage=triage_agent, rag=policy_rag)

orch: SupportOrchestrator = st.session_state.orch

with st.sidebar:
    st.title("🤖 TokoKita Multi-Agent")
    st.caption("Tugas 4 NLP — Centralized Multi-Agent Support")
    st.markdown(
        "**Alur Agen:**\n"
        "1. **Triage** (IndoBERT LoRA + Gemini Fallback)\n"
        "2. **Policy** (RAG 6 SOP TokoKita)\n"
        "3. **Writer** (Gemini + CoT + 4 Tools)\n"
        "4. **Guard** (Rule-based + Audit SOP)"
    )
    st.divider()
    use_rag = st.toggle("Aktifkan Policy RAG", value=True)
    use_guard = st.toggle("Aktifkan Guard Agent", value=True)
    if st.button("🔄 Reset Sesi & Database Order", width="stretch"):
        orch.reset()
        st.session_state.messages = []
        st.session_state.last_result = None
        st.rerun()

    st.divider()
    st.subheader("Contoh Tiket Cepat")
    selected_preset = None
    for label, text in PRESET_TICKETS.items():
        if st.button(label, width="stretch"):
            selected_preset = text

st.header("Customer Support Automation — Demo Multi-Agent")

# Keep chat input pinned at the bottom of the page; process prompt before rendering columns so Trace updates immediately
user_input = st.chat_input("Ketik komplain atau pertanyaan pelanggan (misal: pesanan A127)...")
prompt = selected_preset or user_input

col_chat, col_trace = st.columns([1.15, 1.0], gap="large")

with col_chat:
    st.subheader("💬 Percakapan Pelanggan")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Menjalankan Orchestrator -> Triage -> RAG -> Writer -> Guard..."):
                try:
                    res = orch.handle_ticket(prompt, use_guard=use_guard, use_rag=use_rag)
                    st.markdown(res["reply"])
                    st.session_state.messages.append({"role": "assistant", "content": res["reply"]})
                    st.session_state.last_result = res
                except Exception as exc:
                    st.error(f"Gagal memproses tiket: {exc}")

with col_trace:
    st.subheader("🔍 Jejak Agen (Agent Trace)")
    res = st.session_state.get("last_result")
    if not res:
        st.info("Kirim pesan atau pilih Contoh Tiket Cepat di sidebar untuk melihat proses kerja tiap agen.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Intent", res["intent"])
        m2.metric("Confidence", f"{res['confidence']:.2f}")
        m3.metric("API Calls / Latensi", f"{res['api_calls']}x / {res['latency_sec']}s")
        st.caption(f"Sumber Triage: `{res['triage_source']}` | Revisi Guard: `{'Ya' if res['revised'] else 'Tidak'}`")

        with st.expander("1. Policy Agent (RAG) — Poin SOP Diambil", expanded=True):
            if not res["sop_chunks"]:
                st.write("*(Tidak ada poin SOP yang diambil)*")
            for c in res["sop_chunks"]:
                st.markdown(f"- **`{c['source']}`** — {c['header']} *(skor: `{c['score']}`, mode: `{c['rag_mode']}`)*")

        with st.expander("2. Writer Agent — Chain of Thought (CoT) & Tool Calls", expanded=True):
            if res["analysis"]:
                st.markdown("**Analisis CoT:**")
                st.markdown(res["analysis"])
            st.markdown("**Tool Calls:**")
            if not res["tool_calls"]:
                st.write("*(Tidak ada tool dipanggil)*")
            else:
                st.json(res["tool_calls"])

        with st.expander("3. Guard Agent — Audit Kepatuhan SOP", expanded=True):
            gv = res["guard_verdict"]
            badge = "✅ LOLOS" if gv.get("ok") else "⚠️ MELANGGAR -> DIREVISI 1X"
            st.markdown(f"**Status:** {badge}")
            st.markdown(f"**Alasan:** {gv.get('reason', '-')}")
            st.caption(f"Sumber Guard: `{gv.get('source', '-')}`")

st.divider()
with st.expander("📦 Tabel Database Pesanan Live (Salinan Memori orders_seed.json)", expanded=False):
    df_orders = pd.DataFrame(list(orch.orders.values()))
    st.dataframe(
        df_orders[["order_id", "customer_name", "item", "category", "status", "address", "days_since_delivered", "refund_status"]],
        width="stretch",
        hide_index=True,
    )
