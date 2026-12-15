# TokoKita — Multi-Agent Customer Support Automation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-IndoBERT%20LoRA-EE4C2C?logo=pytorch&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-LoRA%20(1.16%20MB)-FF9900)
![Gemini API](https://img.shields.io/badge/Google%20Gemini-API%20%2B%20Function%20Calling-4285F4?logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Sistem otomasi *customer support* berbahasa Indonesia berbasis **Multi-Agent LLM** yang dibangun dengan **Python murni** (tanpa framework agent berat seperti LangChain/CrewAI) untuk memproses tiket keluhan e-commerce secara aman, patuh SOP, dapat mengeksekusi aksi database (*tool calling*), dan transparan lewat **Agent Trace**.

---

## Fitur Utama

- **Hybrid Triage Agent (`src/triage.py`):** Menggunakan model lokal **IndoBERT PEFT LoRA (`r=8`, `1,16 MB`)** untuk klasifikasi 10 *intent* dengan `0` panggilan API ketika *confidence* ≥ `0,85`, dan otomatis *fallback* ke **Gemini** saat menghadapi kalimat santai/slang atau di luar cakupan (*out-of-scope*).
- **Policy RAG dengan Soft Boost (`src/policy_rag.py`):** Memecah 6 dokumen SOP menjadi 19 poin, menyimpan *embedding* (`gemini-embedding-001`) di cache lokal, menghitung *cosine similarity* (NumPy) atas seluruh poin, lalu memberi *soft boost* `+0,10` sesuai *intent* (tetap aman bila Triage meleset).
- **Writer Agent dengan CoT & Tool Calling (`src/agents.py`, `src/tools.py`):** Memaksa penalaran bertahap (`[ANALISIS]` → `[BALASAN]`) serta memanggil 4 fungsi nyata (`get_order`, `update_address`, `cancel_order`, `create_refund_ticket`) di atas *sandbox* salinan memori dengan *trust boundary* berbasis kode.
- **Two-Layer Guard & Self-Correction (`src/agents.py`):** Audit 2 lapis (*rule-based* regex sadar negasi + audit semantik LLM) yang memicu revisi otomatis maksimal 1× jika draf melanggar SOP.
- **Full Observability (`app.py`):** Antarmuka Streamlit menampilkan percakapan pelanggan berdampingan dengan panel **Agent Trace** (intent, poin SOP, analisis CoT, log *tool call*, verdict Guard) dan tabel database pesanan *live*.

---

## Arsitektur Sistem

Menggunakan pola **Centralized Orchestrator** (`src/orchestrator.py`) agar alur eksekusi deterministik (*less autonomous*), hemat kuota API, dan mudah diaudit.

```mermaid
flowchart LR
    U[Pesan Pelanggan] --> O[Centralized Orchestrator]
    O --> T["1. Triage Agent<br/>(IndoBERT LoRA + Gemini Fallback)"]
    T -->|intent & confidence| P["2. Policy RAG<br/>(Cosine 19 Poin + Soft Boost)"]
    P -->|Top-3 Poin SOP| W["3. Writer Agent<br/>(CoT + 4 Tools)"]
    W -->|Draf + Log Tool| G["4. Guard Agent<br/>(Rule + LLM Audit)"]
    G -->|Melanggar: Revisi 1x| W
    G -->|Lolos| R[Balasan Final + Agent Trace]
```

---

## Preview Antarmuka

| Skenario Normal — Ubah Alamat (`A127`) | Skenario Jebakan — Guard Revisi 1× (`A128`) |
| :---: | :---: |
| ![Demo Normal A127](reports/screenshots/01_demo_normal_A127_overview.png) | ![Demo Trap A128](reports/screenshots/05_demo_trap_A128_guard_revision.png) |

---

## Hasil Eksperimen & Evaluasi

### 1. Klasifikasi Intent: Fine-Tuning vs PEFT LoRA (`eval/results/triage_comparison.csv`)

Dilatih di Kaggle GPU T4 menggunakan subset **3.500 baris** dataset *Bitext Customer Support* (10 *intent* × 350, diterjemahkan ke Bahasa Indonesia dengan `Helsinki-NLP/opus-mt-en-id`, split 80/10/10) dan diuji pada 2 *test set* berbeda gaya bahasa (*formal* vs *casual/slang*).

| Model | Parameter Dilatih | Ukuran Model | Waktu Latih | Macro-F1 Formal (`n=350`) | Macro-F1 Santai (`n=71`) |
|---|---:|---:|---:|---:|---:|
| **TF-IDF + LogReg** | 29.750 | 1,00 MB | 3,1 s | 98,57% | 34,17% |
| **IndoBERT Full** | 124.449.034 (100%) | 475,44 MB | 139,4 s | **100,00%** | **49,24%** |
| **IndoBERT LoRA (`r=8`)** | 302.602 (**0,24%**) | **1,17 MB** | 142,2 s | 96,86% | 42,67% |

> **Temuan Kunci:** Penurunan skor pada `test_casual.csv` membuktikan adanya *domain shift* dari bahasa formal ke bahasa chat santai—alasan arsitektur ini menggabungkan **IndoBERT LoRA (`1,16 MB`, ~406× lebih ringan dari Full)** dengan **Gemini Fallback** saat *confidence* `< 0,85`.

| Domain Shift (Formal vs Santai) | Efisiensi PEFT LoRA vs Full |
| :---: | :---: |
| ![Domain Shift](eval/results/figures/01_triage_domain_shift.png) | ![PEFT Efficiency](eval/results/figures/02_peft_efficiency.png) |

### 2. Evaluasi End-to-End: Multi-Agent vs Single-Prompt Baseline (`eval/results/eval_summary.json`)

Diujikan pada **25 tiket uji** (`15` skenario normal + `10` skenario jebakan SOP) dengan *fair baseline* (Single-Prompt menerima seluruh 6 dokumen SOP + JSON order, tanpa *tools* dan tanpa *Guard*).

| Metrik | Single-Prompt Baseline | Multi-Agent System |
|---|---:|---:|
| Akurasi *Hybrid Triage* (25 tiket) | — | **84,00%** (`21/25`) |
| Akurasi Eksekusi *Tool* & Keamanan State | N/A (tanpa *tool*) | **92,00%** (`23/25`, **0** mutasi ilegal) |
| Lolos Cek Regex Jebakan (10 jebakan) | 90,00% | **100,00%** *(Guard merevisi 3 tiket → skor 5,0)* |
| Skor *LLM-as-a-Judge* (skala 1–5) | 4,91 | 4,86 *(Menang MA 5×, Baseline 4×, Seri 16×)* |
| Rata-rata Panggilan API / Tiket | **1,00×** | 3,48× |

![Perbandingan Sistem](eval/results/figures/03_system_comparison.png)

---

## Cara Menjalankan (Quick Start)

Repository ini sudah menyertakan bobot adapter **IndoBERT LoRA (`models/triage_lora/`, `1,16 MB`)**, sehingga dapat langsung dijalankan tanpa perlu *re-training*.

### 1. Instalasi & Konfigurasi API Key
```bash
pip install -r requirements.txt
cp .env.example .env   # Windows PowerShell: copy .env.example .env
```
Isi `GEMINI_API_KEY` di dalam file `.env` menggunakan API key dari [Google AI Studio](https://aistudio.google.com/).

### 2. Jalankan Web UI (Streamlit)
```bash
streamlit run app.py
```
> *Catatan:* Pada *run* pertama, Hugging Face akan mengunduh *base model* `indobenchmark/indobert-base-p1` satu kali ke cache lokal lalu menggabungkannya otomatis dengan adapter di `models/triage_lora/`.

### 3. Uji via CLI & Reproduksi Evaluasi (Opsional)
```bash
# Uji 1 tiket lewat terminal
python -m src.orchestrator "Min, ubah alamat pesanan A127 ke Jl. Dago No. 5, Bandung"

# Self-check unit deterministik (tanpa API call)
python -m src.tools
python -m src.policy_rag

# Reproduksi evaluasi 25 tiket & grafik
python eval/run_eval.py --sleep 3
python eval/plot_charts.py
```

### 4. Reproduksi Training LoRA di Kaggle (Opsional)
Gunakan notebook [notebooks/01_finetune_triage_kaggle.ipynb](notebooks/01_finetune_triage_kaggle.ipynb) pada **Kaggle GPU T4 (Internet ON)** bersama `data/test_casual.csv`, lalu ekstrak `triage_lora.zip` ke `models/triage_lora/`.

---

## Struktur Proyek

```text
.
├── app.py                             # Streamlit Web UI + panel Agent Trace
├── src/
│   ├── orchestrator.py                # Centralized Orchestrator + sliding-window memory (3 turn)
│   ├── triage.py                      # Hybrid Triage (IndoBERT LoRA + Gemini fallback)
│   ├── policy_rag.py                  # SOP chunking, cached Gemini embedding, cosine + soft boost
│   ├── agents.py                      # Writer Agent (CoT + tools) & Guard Agent (Rule + LLM)
│   ├── tools.py                       # 4 fungsi database sandbox dengan validasi SOP (trust boundary)
│   └── llm.py                         # Klien Gemini API + circuit breaker & retryDelay handler
├── models/triage_lora/                # Bobot adapter PEFT LoRA (1,16 MB, siap pakai)
├── data/
│   ├── sop/                           # 6 dokumen SOP TokoKita (19 poin)
│   ├── orders_seed.json               # 15 data pesanan sandbox (read-only seed)
│   ├── test_casual.csv                # 71 kalimat bahasa Indonesia santai/slang
│   └── eval_tickets.jsonl             # 25 tiket evaluasi (15 normal + 10 jebakan)
├── eval/
│   ├── run_eval.py                    # Evaluasi Baseline vs Multi-Agent + LLM-as-a-Judge
│   ├── plot_charts.py                 # Generator 3 grafik evaluasi (300 DPI)
│   └── results/                       # CSV, JSON ringkasan, dan figures/
├── notebooks/
│   └── 01_finetune_triage_kaggle.ipynb
└── docs/
    ├── blueprint.md                   # Spesifikasi arsitektur sistem
    └── dataset.md                     # Dokumentasi sumber & komposisi dataset
```

---

## Keterbatasan & Pengembangan Selanjutnya

- **Verifikasi Identitas Pemilik Order:** Saat ini `get_order` belum memvalidasi kecocokan identitas pengguna dengan `customer_name` (direncanakan penambahan sesi autentikasi pengguna).
- **Skala Data Bahasa Santai:** Memperluas dataset *fine-tuning* dengan data chat kasual/slang untuk menekan ketergantungan pada *Gemini fallback*.
- **Cross-Family Evaluation:** Menggunakan keluarga model berbeda antara Guard dan LLM-as-a-Judge untuk mengurangi potensi *self-preference bias*.
- **Long-Term Memory:** Mengembangkan memori sesi (3 *turn*) menjadi *archival memory* lintas sesi berbasis database.
