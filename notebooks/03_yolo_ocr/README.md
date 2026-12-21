# Fase 3: Pipeline Konvensional Hibrida YOLOv11 dan PaddleOCR
> **Judul Skripsi**: Komparasi Kinerja Model Konvensional Hibrida YOLOv11 dan PaddleOCR terhadap Agentic MLLM Qwen2-VL untuk Verifikasi Katalog Kosmetik Sociolla

Folder ini memuat implementasi dan evaluasi inferensi untuk cabang **Multimodal Konvensional Hibrida** mengadopsi kerangka kerja kolaborasi dua tahap (*two-stage collaboration*) Richo (2025):
- **Model Deteksi Objek Spasial (Tahap 1)**: `Ultralytics YOLOv11m` (C3k2, SPPF, Enhanced PAN, DSC, C2PSA attention, loss CIoU + DFL) untuk melokalisasi 3 kelas atribut kemasan tertutup: `brand` (0), `netto` (1), `product_type` (2).
- **Pemotongan RoI Ber-Margin Adaptif (Tahap Antara)**: Memotong patch resolusi asli dengan ekspansi margin adaptif $\delta = 10\%-15\%$ guna mencegah pemotongan huruf tepi (*boundary truncation*) pada kemasan melengkung/silindris (Richo, 2025; Gong et al., 2025).
- **Mesin Pembaca Teks Fisik (Tahap 2)**: `PaddleOCR PP-OCRv4` (detektor DBNet++ binarisasi diferensiabel, modul orientasi `use_angle_cls=True`, dan rekognizer SVTR-LCNet / CRNN CTC Loss).
- **Integrasi Spasial (Tahap 3)**: Fusi bounding box berbasis *Intersection over Area* ($\text{IoA} \ge 0.50$).
- **Matcher Ketidaksesuaian (Tahap 4 & 5)**:
  - Kemiripan nama merek dan tipe produk diukur dengan *Normalized Levenshtein Similarity* ($\ge 0.85$).
  - Kuantitas isi bersih dicocokkan secara persis (*exact match*) terhadap taksonomi atribut e-commerce MAVE (*Yang et al., 2022*).
- **Rujukan Ilmiah Primer**:
  - Richo. (2025). *Sistem Identifikasi Informasi Expired Date Produk Kemasan Menggunakan Kolaborasi Metode YOLO-v11m dan PaddleOCR*. Jurnal Rekayasa Sistem Informasi dan Teknologi (JRSIT), 2(3), 886-900.
