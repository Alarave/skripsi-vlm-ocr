# Fase 4B: Agentic Multimodal Large Language Model (Qwen2-VL)

Folder ini memuat implementasi dan pengujian inferensi untuk cabang **Agentic MLLM**:
- **Model Dasar**: `Qwen2-VL-7B-Instruct` (dengan presisi FP16 atau kuantisasi 4-bit AWQ/BitsAndBytes untuk alokasi memori efisien).
- **Arsitektur Agen**:
  - Alur *Reasoning-Action* (ReAct loop <= 5 langkah).
  - Ruang aksi alat inspeksi mikro (*Action Space*):
    1. `crop_roi`: Pemotongan area kemasan resolusi asli tanpa kompresi untuk membaca teks kecil/detail.
    2. `enhance_patch`: Filter CLAHE lokal untuk mengatasi pantulan cahaya pada plastik botol kosmetik.
    3. `finalize_verdict`: Penerbitan keputusan terstruktur JSON seketika setelah bukti mencukupi.
- **Penyimpanan Jejak Penalaran**:
  - Seluruh jejak penalaran per produk (`Thought`, `Action`, `Observation`, latensi langkah) disimpan ke `outputs/agent_traces/{product_id}.json`.
- **Rencana Berkas Notebook**:
  1. `01_agentic_qwen2_setup_and_tools.ipynb`: Pemuatan model Qwen2-VL, inisialisasi callable tools, dan pengujian unit aksi alat visual.
  2. `02_agentic_react_perception_loop.ipynb`: Orkestrasi ReAct inference loop pada data uji, pelacakan trajectory, dan ekspor keputusan akhir.
