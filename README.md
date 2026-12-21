# skripsi-vlm-ocr

Repositori privat untuk menjalankan eksperimen `nb03` (YOLOv11m + PaddleOCR) dan `nb04` (Qwen2-VL-7B Zero-Shot & QLoRA) secara lokal.

## Auto-Run (Sekali Klik / Satu Perintah)

1. **Double-click `run.bat`** (Windows), atau jalankan di PowerShell:
   ```powershell
   .\run.ps1 -Suite all
   ```
   Skrip otomatis membuat `.venv`, memasang dependensi per grup (`nb03`/`nb04`), mengecek GPU/VRAM, mendaftarkan kernel Jupyter terisolasi, menjalankan seluruh notebook berurutan (`nb03` lalu `nb04`) dengan output live, dan menyimpan hasil ke:
   - `outputs/run_summary.json`
   - `outputs/executed/*.ipynb`
   - `outputs/logs/*.log`
   - `hasil_skripsi_vlm_ocr_<timestamp>.zip` (paket lengkap `outputs/`, `runs/` dengan `best.pt` tanpa `last.pt`, dan `configs/` untuk dikirim balik via Google Drive)

2. **Pilihan suite bertahap**:
   ```powershell
   .\run.ps1 -Suite nb03           # YOLOv11m + PaddleOCR/RapidOCR
   .\run.ps1 -Suite qwen-zeroshot  # Qwen2-VL-7B Zero-Shot
   .\run.ps1 -Suite qwen-qlora     # Qwen2-VL-7B QLoRA Train + Eval
   .\run.ps1 -Suite all -SkipDone -NoInstall  # Lanjutkan yang belum selesai
   ```

3. **Linux / macOS**:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   python run_all.py --suite all --install
   ```

## Pakai Gemini / Asisten AI

Repositori ini sudah menyertakan [GEMINI.md](GEMINI.md) berisi konteks penuh, aturan VRAM, dan batasan eksekusi. Saat membuka folder repo ini di Gemini CLI / Antigravity / IDE, cukup kirim prompt:

> Baca `GEMINI.md` di root repo ini, cek GPU/VRAM saya, lalu jalankan eksperimennya otomatis dengan `run_all.py` / `run.ps1`. Jika OOM, sesuaikan parameter VRAM sesuai aturan di `GEMINI.md`. Setelah selesai, rangkum hasil dari `outputs/run_summary.json`.

## Struktur

```text
skripsi-vlm-ocr/
├── dataset/
│   └── sociolla_katalog/
│       ├── sociolla_katalog.csv
│       ├── splits/ (train.csv, val.csv, test.csv)
│       └── yolo_format/ (images/, labels/)
├── notebooks/
│   ├── 03_yolo_ocr/
│   └── 04_qwen_vl/
├── GEMINI.md
├── run_all.py
├── run.ps1
├── run.bat
└── requirements.txt
```

## Setup Manual (Opsional, Python 3.10-3.12 + CUDA)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install ultralytics rapidocr-onnxruntime paddlepaddle "paddleocr>=2.7,<3" rapidfuzz ipykernel jupyter nbconvert
```

Tambahan untuk `nb04` (Qwen2-VL + QLoRA):

```powershell
pip install unsloth transformers==4.57.6 qwen-vl-utils
pip install --no-deps trl==0.22.2 "torchao>=0.16.0"
```

Seluruh notebook mendeteksi `dataset/sociolla_katalog` secara otomatis dari folder repositori ini. Jika dataset dipindah ke folder lain, set env:

```powershell
$env:SOCIOLLA_DATASET_DIR = "D:\path\ke\sociolla_katalog"
```

## Urutan Menjalankan

- `nb03`: `notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb` atau `03_yolov11_paddleocr_p1_p5.ipynb`
- `nb04`: `notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb`, lalu `04_qwen2_vl_qlora_finetuning.ipynb`

Jika VRAM GPU <= 12 GB, turunkan `batch` YOLOv11m ke `8` dan `MAX_PIXELS` Qwen2-VL ke `512 * 28 * 28` atau `768 * 28 * 28`.
