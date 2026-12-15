# Blueprint Arsitektur: Multi-Agent Customer Support Automation

## 1. Tujuan & Prinsip Desain
Membangun sistem **Multi-Agent Customer Support** berbahasa Indonesia untuk toko online fiktif **TokoKita**.
- **Tanpa framework berat (LangChain/CrewAI):** seluruh alur agen ditulis eksplisit dengan Python murni agar transparan dan mudah dijelaskan saat presentasi.
- **Kepatuhan SOP ketat:** LLM tidak boleh mengarang janji (diskon, refund di luar batas waktu, ubah alamat saat paket sudah dikirim).
- **State deterministik:** seluruh *tool* beroperasi pada salinan `data/orders_seed.json` di memori agar evaluasi antar-tiket tidak saling memengaruhi dan demo Web UI dapat di-reset kapan saja.

---

## 2. Peta Materi Kuliah ke Komponen Sistem

| Materi di Slide (`05_ LLM .pdf`) | Komponen di Proyek | Peran & Poin Penjelasan |
|---|---|---|
| Optimasi Prompt (hal. 18–23) | `src/agents.py` | System prompt spesifik peran (*Act as*), format terstruktur, dan batasan keras SOP. |
| Chain of Thought (hal. 19) | Writer Agent (`src/agents.py`) | Menganalisis masalah, status pesanan, dan kecocokan SOP langkah demi langkah sebelum menulis balasan. |
| Prompt Chaining (hal. 24–27) | `src/orchestrator.py` | Rantai 4 tahap: Triage → Policy RAG → Writer → Guard. |
| RAG (hal. 30–34) | `src/policy_rag.py` | Memecah 6 dokumen SOP per poin, membuat embedding (di-cache), dan mencari poin paling relevan via *cosine similarity*. |
| Fine-Tuning & PEFT/LoRA (hal. 35–42) | `notebooks/01_finetune_triage_kaggle.ipynb` & `src/triage.py` | Melatih `indobenchmark/indobert-base-p1` (Full vs LoRA `r=8`) untuk klasifikasi 10 *intent* secara cepat dan hemat. |
| Agentic: Tools & Memory (hal. 43–49) | `src/tools.py`, `src/orchestrator.py` | 4 *tool* nyata atas data pesanan (`get_order`, `update_address`, `cancel_order`, `create_refund_ticket`), memori sesi percakapan, dan *loop* revisi mandiri. |
| Multi-Agent Workflow (hal. 53–60) | `src/orchestrator.py` | Pola **Centralized (Orchestrator)** dengan 4 agen spesialis yang menggunakan model dan tugas berbeda. |
| Evaluasi (hal. 28–29, 52) | `eval/run_eval.py` | Objektif (Accuracy/Macro-F1 Triage, aksi tool, aturan jebakan) + Subjektif (*LLM-as-a-Judge* skala 1–5). |

---

## 3. Diagram Alur Multi-Agent

```mermaid
flowchart TD
    U["Pelanggan: Teks Komplain"] --> O["Orchestrator"]
    O --> T["Triage Agent<br/>IndoBERT Fine-Tuned / LoRA"]
    T -->|"intent + confidence"| O
    O --> P["Policy Agent<br/>RAG atas 6 SOP (.md)"]
    P -->|"top-k poin SOP"| O
    O --> W["Writer Agent<br/>Gemini + CoT + Tools"]
    W <-->|"function calling"| DB[("Salinan orders_seed.json")]
    W -->|"draf balasan"| G["Guard Agent<br/>Cek Aturan + Audit Gemini"]
    G -->|"lolos"| R["Balasan Final + Jejak Agen"]
    G -->|"melanggar SOP, revisi 1x"| W
```

### Derajat Otonomi (Slide Hal. 46)
- **Orchestrator (*Less Autonomous*):** urutan pemanggilan agen ditentukan oleh kode Python agar alur dapat diprediksi, hemat kuota API, dan mudah di-debug.
- **Writer Agent (*Semi-Autonomous*):** daftar 4 *tool* sudah ditentukan, namun Writer memutuskan sendiri *tool* mana yang perlu dipanggil dan dengan argumen apa berdasarkan isi pesan pelanggan dan SOP.

---

## 4. Konfigurasi Aktual, Evaluasi, & Batasan

1. **Konfigurasi LLM & Triage:**
   - **Triage Agent:** `indobenchmark/indobert-base-p1` (*Full Fine-Tuning* sebagai model terbaik, `conf_threshold = 0,85` berdasarkan uji kalibrasi di mana rata-rata *confidence* saat salah masih `0,813`).
   - **LLM & Embedding:** `gemini-4-hydrogen` dengan *circuit breaker* otomatis ke `gemini-3.5-flash-lite` bila terjadi `429`/`503`/`504`, serta `gemini-embedding-001` dengan *cache* lokal (`cache/`).
2. **Evaluasi Triage (E1):** TF-IDF + LogReg (`34,17%` F1 casual) vs IndoBERT Full (`49,24%` F1 casual, `100%` translated) vs IndoBERT LoRA `r=8` (`42,67%` F1 casual, `96,86%` translated, ukuran adapter `1,17 MB` vs `475,44 MB`).
3. **Evaluasi Sistem End-to-End (E2):** Membandingkan **Baseline Single-Prompt** (1 panggilan Gemini dengan seluruh 6 SOP ditempel di prompt + data order terkait, tanpa tool dan tanpa Guard) melawan **Multi-Agent System** pada 25 tiket (`data/eval_tickets.jsonl`: 15 normal + 10 jebakan).
4. **Keterbatasan yang Diakui (*Future Work*):**
   - Guard dan LLM-as-a-Judge memakai keluarga model Gemini yang sama dengan Writer (potensi *self-preference bias*), sehingga dimitigasi dengan pengecekan aturan deterministik (*rule-based check*).
   - Data latih Triage berasal dari terjemahan mesin (*translated dataset*), sehingga terjadi *domain shift* pada bahasa santai (`test_casual.csv`).
   - Belum ada verifikasi kepemilikan nama pelanggan pada *tool* `get_order` (sehingga pelanggan yang mengaku nama berbeda masih dapat melihat detail nomor pesanan lain jika tahu ID-nya); dicatat sebagai pengembangan keamanan lanjutan.
