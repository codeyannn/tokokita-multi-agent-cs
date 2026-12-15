# Dokumentasi Dataset & Strategi Translasi

## 1. Sumber Dataset Utama
- **Dataset:** [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- **Ukuran Asli:** 26.872 baris, 10 kategori besar, 27 *intent* spesifik (Bahasa Inggris).
- **Kolom yang Dipakai:** `instruction` (teks pertanyaan/komplain pelanggan) dan `intent` (label kelas).

### Mengapa Bitext Dipilih?
- Domainnya persis *customer support* e-commerce (berbeda dengan `banking77` yang perbankan atau `Tobi-Bueck` yang IT helpdesk).
- Label *intent*-nya langsung dapat dipetakan 1-ke-1 ke dokumen SOP dan *tool* yang dimiliki sistem.

---

## 2. Pemetaan 10 Intent Terpilih ke SOP & Tool

| # | Intent | File SOP (`data/sop/`) | Tool Terkait |
|---|---|---|---|
| 1 | `cancel_order` | `pesanan.md` | `get_order`, `cancel_order` |
| 2 | `track_order` | `pengiriman.md` | `get_order` |
| 3 | `delivery_period` | `pengiriman.md` | `get_order` |
| 4 | `delivery_options` | `pengiriman.md` | — |
| 5 | `change_shipping_address` | `alamat.md` | `get_order`, `update_address` |
| 6 | `get_refund` | `refund.md` | `get_order`, `create_refund_ticket` |
| 7 | `track_refund` | `refund.md` | `get_order` |
| 8 | `check_refund_policy` | `refund.md` | — |
| 9 | `payment_issue` | `pembayaran.md` | `get_order` |
| 10 | `complaint` | `komplain.md` | `get_order` |

*(Catatan: ketersediaan seluruh 10 nama intent ini diverifikasi otomatis di sel awal `notebooks/01_finetune_triage_kaggle.ipynb`).*

---

## 3. Strategi Subset & Translasi ke Bahasa Indonesia
1. **Stratified Sampling:** Ambil **350 sampel per *intent*** = **3.500 baris** total (seimbang antar kelas).
2. **Normalisasi Placeholder Sebelum Translasi:** Placeholder seperti `{{Order Number}}` diganti dengan contoh realistis (misal `A127`) sebelum diterjemahkan agar hasil terjemahan mesin tidak rusak.
3. **Translasi Mesin Lokal (GPU Kaggle):** Menggunakan model `Helsinki-NLP/opus-mt-en-id` via `AutoModelForSeq2SeqLM` langsung di GPU T4 Kaggle (bebas batas `429 TooManyRequests` yang dialami layanan Google Translate pada IP Kaggle) dan disimpan ke cache `/kaggle/working/bitext_id_3500.csv`.
4. **Split Stratified (80 / 10 / 10):**
   - `train`: 2.800 sampel
   - `dev`: 350 sampel
   - `test_translated`: 350 sampel

---

## 4. Evaluasi Jujur dengan Dua Test Set
Karena teks Bitext bersifat sintetis dan hasil terjemahan mesin cenderung formal, skor F1 di `test_translated` dapat terlihat terlalu tinggi. Oleh karena itu, evaluasi Triage dilaporkan pada **dua *test set***:
1. **`test_translated` (350 kalimat):** mengukur performa pada distribusi yang sama dengan data latih.
2. **`data/test_casual.csv` (71 kalimat manual):** kalimat bahasa Indonesia santai/sehari-hari (singkatan, typo ringan, bahasa gaul seperti *"min paket gw blm nyampe"*) untuk mengukur ketahanan model pada kondisi demo nyata.
