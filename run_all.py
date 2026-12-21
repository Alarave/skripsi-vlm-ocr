"""Auto-runner untuk mengeksekusi notebook eksperimen skripsi-vlm-ocr secara berurutan."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset" / "sociolla_katalog"
DATASET_MARKER = DATASET_DIR / "yolo_format" / "images" / "train"
EXEC_DIR = ROOT / "outputs" / "executed"
SUMMARY_PATH = ROOT / "outputs" / "run_summary.json"

SUITES: dict[str, list[str]] = {
    "e2": ["notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb"],
    "yolo": ["notebooks/03_yolo_ocr/03_yolov11_paddleocr_p1_p5.ipynb"],
    "nb03": [
        "notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb",
        "notebooks/03_yolo_ocr/03_yolov11_paddleocr_p1_p5.ipynb",
    ],
    "qwen-zeroshot": ["notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb"],
    "qwen-qlora": [
        "notebooks/04_qwen_vl/04a_qwen2_vl_qlora_train.ipynb",
        "notebooks/04_qwen_vl/04b_qwen2_vl_qlora_eval.ipynb",
    ],
    "nb04": [
        "notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb",
        "notebooks/04_qwen_vl/04a_qwen2_vl_qlora_train.ipynb",
        "notebooks/04_qwen_vl/04b_qwen2_vl_qlora_eval.ipynb",
    ],
    "all": [
        "notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb",
        "notebooks/03_yolo_ocr/03_yolov11_paddleocr_p1_p5.ipynb",
        "notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb",
        "notebooks/04_qwen_vl/04a_qwen2_vl_qlora_train.ipynb",
        "notebooks/04_qwen_vl/04b_qwen2_vl_qlora_eval.ipynb",
    ],
}

CORE_MODULES = ("jupyter", "nbconvert", "ipykernel", "pandas", "numpy", "cv2", "PIL", "rapidfuzz")
NB03_MODULES = ("ultralytics", "rapidocr_onnxruntime")
NB04_MODULES = ("torch", "transformers", "qwen_vl_utils")


def detect_gpu() -> list[dict[str, str]]:
    """Baca nama GPU dan total VRAM (MiB) via nvidia-smi bila tersedia."""
    if shutil.which("nvidia-smi") is None:
        return []
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if res.returncode != 0:
        return []
    gpus: list[dict[str, str]] = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            gpus.append({"name": parts[0], "vram_mib": parts[1]})
    return gpus


def missing_modules(modules: tuple[str, ...]) -> list[str]:
    return [m for m in modules if importlib.util.find_spec(m) is None]


def install_deps(suite: str) -> int:
    """Install paket wajib sesuai suite yang dipilih."""
    cmds: list[list[str]] = [
        [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "ultralytics",
            "rapidocr-onnxruntime",
            "rapidfuzz",
            "ipykernel",
            "jupyter",
            "nbconvert",
        ],
    ]
    if suite in ("nb04", "qwen-zeroshot", "qwen-qlora", "all"):
        cmds.append(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "unsloth",
                "transformers==4.57.6",
                "qwen-vl-utils",
            ]
        )
    for cmd in cmds:
        print(f"[install] {' '.join(cmd)}")
        rc = subprocess.run(cmd, shell=False, check=False).returncode
        if rc != 0:
            return rc
    return 0


def print_hardware_guidance(gpus: list[dict[str, str]]) -> None:
    if not gpus:
        print("[gpu] Tidak terdeteksi GPU NVIDIA (nvidia-smi tidak tersedia / gagal).")
        print("[gpu] Catatan: training YOLOv11m dan Qwen2-VL membutuhkan GPU CUDA.")
        return
    for idx, g in enumerate(gpus):
        try:
            vram_gb = float(g["vram_mib"]) / 1024.0
        except ValueError:
            vram_gb = 0.0
        print(f"[gpu:{idx}] {g['name']} | VRAM: {vram_gb:.1f} GB")
        if 0 < vram_gb <= 12.5:
            print(
                "[vram-tip] VRAM <= 12 GB: turunkan batch YOLOv11m ke 8 "
                "dan MAX_PIXELS Qwen2-VL ke 512*28*28 atau 768*28*28 bila OOM."
            )


def run_notebook(nb_rel: str, timeout: int, env: dict[str, str]) -> dict[str, object]:
    nb_path = ROOT / nb_rel
    out_path = EXEC_DIR / nb_path.name
    if not nb_path.exists():
        return {"notebook": nb_rel, "status": "FAIL", "elapsed_s": 0.0, "error": "File tidak ditemukan"}

    cmd = [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--output",
        out_path.name,
        "--output-dir",
        str(EXEC_DIR),
        f"--ExecutePreprocessor.timeout={timeout}",
        "--ExecutePreprocessor.kernel_name=python3",
        str(nb_path),
    ]
    print(f"\n[run] {nb_rel}")
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=str(nb_path.parent), env=env, capture_output=True, text=True, shell=False, check=False)
    elapsed = round(time.monotonic() - t0, 2)

    if res.returncode == 0:
        print(f"[PASS] {nb_rel} ({elapsed:.1f}s) -> {out_path.relative_to(ROOT)}")
        return {"notebook": nb_rel, "status": "PASS", "elapsed_s": elapsed, "output": str(out_path.relative_to(ROOT))}

    err_tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-15:])
    print(f"[FAIL] {nb_rel} ({elapsed:.1f}s)\n{err_tail}")
    return {"notebook": nb_rel, "status": "FAIL", "elapsed_s": elapsed, "error": err_tail}


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-runner eksperimen skripsi-vlm-ocr")
    parser.add_argument("--suite", choices=sorted(SUITES.keys()), default="all", help="Kelompok notebook")
    parser.add_argument("--install", action="store_true", help="Install dependensi sebelum eksekusi")
    parser.add_argument("--skip-done", action="store_true", help="Lewati notebook yang sudah ada di outputs/executed/")
    parser.add_argument("--dry-run", action="store_true", help="Tampilkan rencana tanpa menjalankan notebook")
    parser.add_argument("--timeout", type=int, default=0, help="Timeout per sel (detik, 0=tanpa batas)")
    args = parser.parse_args()

    print(f"[repo] {ROOT}")
    print(f"[suite] {args.suite}")
    gpus = detect_gpu()
    print_hardware_guidance(gpus)

    ds_env = os.environ.get("SOCIOLLA_DATASET_DIR")
    ds_dir = Path(ds_env) if ds_env else DATASET_DIR
    marker = ds_dir / "yolo_format" / "images" / "train"
    print(f"[dataset] {ds_dir} | ready={marker.exists()}")

    notebooks = SUITES[args.suite]
    print("[plan]")
    for nb in notebooks:
        print(f"  - {nb}")

    required = list(CORE_MODULES)
    if args.suite in ("e2", "yolo", "nb03", "all"):
        required.extend(NB03_MODULES)
    if args.suite in ("qwen-zeroshot", "qwen-qlora", "nb04", "all"):
        required.extend(NB04_MODULES)
    miss = missing_modules(tuple(dict.fromkeys(required)))
    if miss:
        print(f"[deps] Modul belum terpasang: {', '.join(miss)}")

    if args.dry_run:
        print("[dry-run] Selesai tanpa menjalankan notebook.")
        return 0

    if not marker.exists():
        print(
            f"[ERROR] Dataset tidak ditemukan di {marker}. "
            "Pastikan folder dataset/sociolla_katalog ada atau set env SOCIOLLA_DATASET_DIR."
        )
        return 2

    if args.install:
        rc = install_deps(args.suite)
        if rc != 0:
            print(f"[ERROR] Instalasi dependensi gagal (exit={rc}).")
            return rc
    elif miss:
        print(f"[ERROR] Jalankan ulang dengan --install atau pasang paket: {', '.join(miss)}")
        return 3

    EXEC_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["SOCIOLLA_DATASET_DIR"] = str(ds_dir)
    env["PYTHONUTF8"] = "1"

    results: list[dict[str, object]] = []
    failed = False
    for nb_rel in notebooks:
        out_path = EXEC_DIR / Path(nb_rel).name
        if args.skip_done and out_path.exists():
            print(f"[SKIP] {nb_rel} (sudah ada: {out_path.relative_to(ROOT)})")
            results.append({"notebook": nb_rel, "status": "SKIP", "elapsed_s": 0.0, "output": str(out_path.relative_to(ROOT))})
            continue
        item = run_notebook(nb_rel, args.timeout, env)
        results.append(item)
        if item["status"] == "FAIL":
            failed = True
            break

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "dataset_dir": str(ds_dir),
        "gpus": gpus,
        "results": results,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[summary] Disimpan ke {SUMMARY_PATH.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
