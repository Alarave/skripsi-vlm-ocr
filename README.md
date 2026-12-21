# skripsi-vlm-ocr

Repositori privat untuk menjalankan eksperimen `nb03` (YOLOv11m + PaddleOCR) dan `nb04` (Qwen2-VL-7B Zero-Shot & QLoRA) secara lokal.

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
└── requirements.txt
```

## Setup Lokal (Python 3.10-3.12 + CUDA)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install ultralytics rapidocr-onnxruntime rapidfuzz ipykernel jupyter
```

Tambahan untuk `nb04` (Qwen2-VL + QLoRA):

```powershell
pip install unsloth transformers==4.57.6 qwen-vl-utils
```

Seluruh notebook mendeteksi `dataset/sociolla_katalog` secara otomatis dari folder repositori ini. Jika dataset dipindah ke folder lain, set env:

```powershell
$env:SOCIOLLA_DATASET_DIR = "D:\path\ke\sociolla_katalog"
```

## Urutan Menjalankan

- `nb03`: `notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb` atau `03_yolov11_paddleocr_p1_p5.ipynb`
- `nb04`: `notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb`, atau `04a_qwen2_vl_qlora_train.ipynb` lalu `04b_qwen2_vl_qlora_eval.ipynb`

Jika VRAM GPU <= 12 GB, turunkan `batch` YOLOv11m ke `8` dan `MAX_PIXELS` Qwen2-VL ke `512 * 28 * 28` atau `768 * 28 * 28`.
