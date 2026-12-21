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
  - `04_qwen2_vl_qlora_finetuning.ipynb` (`qwen-qlora`, gabungan training `P1`-`P5` + evaluasi `val`/`test` `P1`-`P5`)
- `run_all.py` - auto-runner Python lintas platform (deteksi GPU/VRAM, set `SOCIOLLA_DATASET_DIR`, daftarkan kernelspec terisolasi `skripsi-vlm-ocr`, streaming log ke `outputs/logs/`, eksekusi via `jupyter nbconvert --execute`, gabung ringkasan ke `outputs/run_summary.json`, dan simpan notebook hasil ke `outputs/executed/`).
- `run.ps1` / `run.bat` - launcher sekali klik Windows (cek Python, buat `.venv`, install dependensi per grup `nb03`/`nb04`, lalu jalankan `run_all.py`).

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
   - Atau jalankan bertahap jika ingin aman (marker dependensi `nb03` dan `nb04` terpisah otomatis):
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
  - `notebooks/03_yolo_ocr/03_yolov11_paddleocr_p1_p5.ipynb`: pada sel `YOLO_CFG`, ubah `"batch": 16 if CUDA else 2` menjadi `8` (atau `4` jika masih OOM).
  - Notebook `04_*` (`04_qwen2_vl_zeroshot_baseline.ipynb`, `04_qwen2_vl_qlora_finetuning.ipynb`): pada sel konfigurasi, ubah `MAX_PIXELS = 1024 * 28 * 28` menjadi `512 * 28 * 28` atau `768 * 28 * 28` (`MIN_PIXELS = 256 * 28 * 28`).
  - Catat perubahan parameter yang dilakukan agar pemilik repo tahu konfigurasi persisnya.
- Seluruh notebook sudah otomatis mendeteksi `dataset/sociolla_katalog` atau membaca env `SOCIOLLA_DATASET_DIR`.

## Catatan Dependensi Penting

- `nb03` membutuhkan `paddleocr>=2.7,<3` (jangan pakai PaddleOCR 3.x karena API berbeda).
- `nb04` (QLoRA) membutuhkan `unsloth`, `transformers==4.57.6`, `qwen-vl-utils`, serta `--no-deps trl==0.22.2 torchao>=0.16.0`.
- Pastikan `torch` yang terpasang mendukung CUDA (`python -c "import torch; print(torch.cuda.is_available())"`).
- `04_qwen2_vl_qlora_finetuning.ipynb` menyimpan adapter ke `outputs/models/qwen2vl-qlora-sociolla/`.

## Batasan Wajib (Guardrails)

- **Jangan ubah** file di dalam `dataset/sociolla_katalog/`.
- **Jangan hardcode** atau commit API key, token Hugging Face, `kaggle.json`, `.env`, atau file bobot besar (`*.pt`, `*.zip`).
- **Jangan mengarang metrik.** Laporkan hanya angka dan error yang benar-benar muncul dari output eksekusi.
- Jika suatu notebook gagal karena OOM/dependensi, periksa `outputs/logs/<nama_notebook>.log`, perbaiki penyebab minimalnya, lalu jalankan ulang hanya suite yang gagal dengan `-SkipDone`.

## Hasil yang Harus Dikirim Balik ke Pemilik Repo

Setelah selesai, `run_all.py` otomatis mengemas seluruh hasil (`outputs/`, `runs/` tanpa `last.pt`, dan `configs/`) ke **satu file arsip**:

- `hasil_skripsi_vlm_ocr_<timestamp>.zip` di root repositori (berisi `run_summary.json`, `executed/*.ipynb`, `logs/*.log`, `tables/`, `figures/`, `models/qwen2vl-qlora-sociolla/`, `runs/` dengan `best.pt` dan grafik YOLO, serta `configs/`).

Rangkum status `PASS`/`FAIL` tiap notebook beserta VRAM GPU dan perubahan parameter (jika ada), lalu sarankan pengguna mengirim file `.zip` tersebut ke pemilik repo via Google Drive / flashdisk (jangan di-push ke Git karena `.gitignore` sengaja mengabaikan `*.zip` dan `*.pt`). Pass `--no-bundle` hanya jika tidak ingin membuat zip.
