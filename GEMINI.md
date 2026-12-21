# Instruksi untuk Gemini / Asisten AI (`skripsi-vlm-ocr`)

## Tujuan Utama

Pemilik repositori ini meminta bantuan pengguna (temannya) untuk **menjalankan eksperimen notebook secara lokal menggunakan GPU NVIDIA** lalu mengirimkan kembali hasil keluarannya.

Saat pengguna membuka repositori ini dan meminta "jalankan semua" / "bantu running" / "lanjutkan eksperimen", **langsung jalankan alur otomatis di bawah ini** tanpa mengubah dataset atau struktur proyek.

## Struktur Repositori

- `dataset/sociolla_katalog/` - dataset bersih (`sociolla_katalog.csv`, `splits/`, `yolo_format/`). **Read-only, jangan diubah.**
- `notebooks/03_yolo_ocr/` - eksperimen cabang konvensional (YOLOv11m + PaddleOCR/RapidOCR):
  - `03_paddleocr_e2_p1_p5.ipynb` (`e2`)
  - `03_yolov11_paddleocr_p1_p5.ipynb` (`yolo`)
- `notebooks/04_qwen_vl/` - eksperimen cabang VLM (Qwen2-VL-7B Zero-Shot & QLoRA):
  - `04_qwen2_vl_zeroshot_baseline.ipynb` (`qwen-zeroshot`)
  - `04a_qwen2_vl_qlora_train.ipynb` (`qwen-qlora`)
  - `04b_qwen2_vl_qlora_eval.ipynb` (`qwen-qlora`)
- `run_all.py` - auto-runner Python lintas platform (deteksi GPU/VRAM, set `SOCIOLLA_DATASET_DIR`, eksekusi via `jupyter nbconvert --execute`, simpan log ke `outputs/run_summary.json` dan notebook hasil ke `outputs/executed/`).
- `run.ps1` / `run.bat` - launcher sekali klik Windows (buat `.venv`, install dependensi pertama kali, lalu jalankan `run_all.py`).

## Cara Menjalankan (Prioritas)

1. Cek GPU dan VRAM terlebih dahulu:
   ```powershell
   nvidia-smi
   ```
2. Uji rencana tanpa eksekusi berat:
   ```powershell
   python run_all.py --suite all --dry-run
   ```
3. Jalankan otomatis:
   - Windows (PowerShell):
     ```powershell
     .\run.ps1 -Suite all
     ```
   - Atau jalankan bertahap jika ingin aman:
     ```powershell
     .\run.ps1 -Suite nb03
     .\run.ps1 -Suite qwen-zeroshot
     .\run.ps1 -Suite qwen-qlora
     ```
   - Melanjutkan setelah gagal/terhenti:
     ```powershell
     .\run.ps1 -Suite all -SkipDone -NoInstall
     ```
   - Linux / macOS:
     ```bash
     python3 -m venv .venv && source .venv/bin/activate
     python run_all.py --suite all --install
     ```

## Aturan Penyesuaian VRAM

- Jika **VRAM GPU <= 12 GB** atau muncul error `CUDA out of memory`:
  - `03_yolov11_paddleocr_p1_p5.ipynb`: turunkan parameter `batch` YOLOv11m menjadi `8` (atau `4` jika masih OOM).
  - Notebook `04_*` (Qwen2-VL): turunkan `MAX_PIXELS` menjadi `512 * 28 * 28` atau `768 * 28 * 28`.
  - Catat perubahan parameter yang dilakukan agar pemilik repo tahu konfigurasi persisnya.
- Seluruh notebook sudah otomatis mendeteksi `dataset/sociolla_katalog` atau membaca env `SOCIOLLA_DATASET_DIR`.

## Batasan Wajib (Guardrails)

- **Jangan ubah** file di dalam `dataset/sociolla_katalog/`.
- **Jangan hardcode** atau commit API key, token Hugging Face, `kaggle.json`, `.env`, atau file bobot besar (`*.pt`, `*.zip`).
- **Jangan mengarang metrik.** Laporkan hanya angka dan error yang benar-benar muncul dari output eksekusi.
- Jika suatu notebook gagal karena OOM/dependensi, perbaiki penyebab minimalnya lalu jalankan ulang hanya suite yang gagal dengan `-SkipDone`.

## Hasil yang Harus Dikirim Balik ke Pemilik Repo

Setelah selesai, rangkum status `PASS`/`FAIL` tiap notebook beserta VRAM GPU dan perubahan parameter (jika ada), lalu sarankan pengguna mengirim kembali:
- `outputs/run_summary.json`
- `outputs/executed/*.ipynb`
- Folder metrik/hasil tambahan yang terbuat (misal `outputs/`, `work_p1_p5/`, `runs/`, `adapters/` bila diminta).
