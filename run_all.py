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
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset" / "sociolla_katalog"
DATASET_MARKER = DATASET_DIR / "yolo_format" / "images" / "train"
EXEC_DIR = ROOT / "outputs" / "executed"
LOG_DIR = ROOT / "outputs" / "logs"
SUMMARY_PATH = ROOT / "outputs" / "run_summary.json"
KERNEL_NAME = "skripsi-vlm-ocr"

SUITES: dict[str, list[str]] = {
    "e2": ["notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb"],
    "yolo": ["notebooks/03_yolo_ocr/03_yolov11_paddleocr_p1_p5.ipynb"],
    "nb03": [
        "notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb",
        "notebooks/03_yolo_ocr/03_yolov11_paddleocr_p1_p5.ipynb",
    ],
    "qwen-zeroshot": ["notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb"],
    "qwen-qlora": ["notebooks/04_qwen_vl/04_qwen2_vl_qlora_finetuning.ipynb"],
    "nb04": [
        "notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb",
        "notebooks/04_qwen_vl/04_qwen2_vl_qlora_finetuning.ipynb",
    ],
    "all": [
        "notebooks/03_yolo_ocr/03_paddleocr_e2_p1_p5.ipynb",
        "notebooks/03_yolo_ocr/03_yolov11_paddleocr_p1_p5.ipynb",
        "notebooks/04_qwen_vl/04_qwen2_vl_zeroshot_baseline.ipynb",
        "notebooks/04_qwen_vl/04_qwen2_vl_qlora_finetuning.ipynb",
    ],
}

CORE_MODULES = ("jupyter", "nbconvert", "ipykernel", "pandas", "numpy", "cv2", "PIL", "rapidfuzz")
NB03_E2_MODULES = ("rapidocr_onnxruntime",)
NB03_YOLO_MODULES = ("ultralytics", "paddle", "paddleocr")
NB04_BASE_MODULES = ("torch", "transformers", "qwen_vl_utils", "unsloth")
NB04_QLORA_MODULES = ("trl", "torchao")


def required_modules(suite: str) -> tuple[str, ...]:
    mods = list(CORE_MODULES)
    if suite in ("e2", "nb03", "all"):
        mods.extend(NB03_E2_MODULES)
    if suite in ("yolo", "nb03", "all"):
        mods.extend(NB03_YOLO_MODULES)
    if suite in ("qwen-zeroshot", "qwen-qlora", "nb04", "all"):
        mods.extend(NB04_BASE_MODULES)
    if suite in ("qwen-qlora", "nb04", "all"):
        mods.extend(NB04_QLORA_MODULES)
    return tuple(dict.fromkeys(mods))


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
    ]
    if suite in ("e2", "yolo", "nb03", "all"):
        cmds.append(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "ultralytics",
                "rapidocr-onnxruntime",
                "paddlepaddle",
                "paddleocr>=2.7,<3",
                "rapidfuzz",
                "ipykernel",
                "jupyter",
                "nbconvert",
            ]
        )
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
                "rapidfuzz",
                "ipykernel",
                "jupyter",
                "nbconvert",
            ]
        )
    if suite in ("nb04", "qwen-qlora", "all"):
        cmds.append(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "trl==0.22.2",
                "torchao>=0.16.0",
            ]
        )
    for cmd in cmds:
        print(f"[install] {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, shell=False, check=False).returncode
        if rc != 0:
            return rc
    return 0


def ensure_kernelspec() -> int:
    """Daftarkan kernel Jupyter terisolasi di dalam sys.prefix agar tidak salah interpreter."""
    cmd = [
        sys.executable,
        "-m",
        "ipykernel",
        "install",
        "--prefix",
        sys.prefix,
        "--name",
        KERNEL_NAME,
        "--display-name",
        f"Python ({KERNEL_NAME})",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False)
    if res.returncode != 0:
        print(f"[ERROR] Gagal mendaftarkan kernelspec {KERNEL_NAME}: {res.stderr.strip()}", flush=True)
    return res.returncode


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
                "[vram-tip] VRAM <= 12 GB: turunkan YOLO_CFG['batch'] ke 8 "
                "dan MAX_PIXELS Qwen2-VL ke 512*28*28 atau 768*28*28 bila OOM."
            )


def load_existing_results() -> dict[str, dict[str, object]]:
    if not SUMMARY_PATH.exists():
        return {}
    try:
        data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        rows = data.get("results", [])
        if isinstance(rows, list):
            return {
                str(r["notebook"]): r
                for r in rows
                if isinstance(r, dict) and "notebook" in r
            }
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def save_summary(
    suite: str,
    ds_dir: Path,
    gpus: list[dict[str, str]],
    results_map: dict[str, dict[str, object]],
) -> None:
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "last_suite": suite,
        "dataset_dir": str(ds_dir),
        "gpus": gpus,
        "results": list(results_map.values()),
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_notebook(nb_rel: str, timeout: int, env: dict[str, str]) -> dict[str, object]:
    nb_path = ROOT / nb_rel
    out_path = EXEC_DIR / nb_path.name
    log_path = LOG_DIR / f"{nb_path.stem}.log"
    if not nb_path.exists():
        return {"notebook": nb_rel, "status": "FAIL", "elapsed_s": 0.0, "error": "File tidak ditemukan"}

    LOG_DIR.mkdir(parents=True, exist_ok=True)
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
        f"--ExecutePreprocessor.kernel_name={KERNEL_NAME}",
        str(nb_path),
    ]
    print(f"\n[run] {nb_rel} (log: {log_path.relative_to(ROOT)})", flush=True)
    t0 = time.monotonic()
    tail: list[str] = []
    with log_path.open("w", encoding="utf-8", errors="replace") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(nb_path.parent),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_f.write(line)
            sys.stdout.write(line)
            tail.append(line.rstrip())
            if len(tail) > 20:
                tail.pop(0)
        rc = proc.wait()
    elapsed = round(time.monotonic() - t0, 2)

    if rc == 0:
        print(f"[PASS] {nb_rel} ({elapsed:.1f}s) -> {out_path.relative_to(ROOT)}", flush=True)
        return {
            "notebook": nb_rel,
            "status": "PASS",
            "elapsed_s": elapsed,
            "output": str(out_path.relative_to(ROOT)),
            "log": str(log_path.relative_to(ROOT)),
        }

    err_tail = "\n".join(tail[-15:])
    print(f"[FAIL] {nb_rel} ({elapsed:.1f}s) | log: {log_path.relative_to(ROOT)}", flush=True)
    return {
        "notebook": nb_rel,
        "status": "FAIL",
        "elapsed_s": elapsed,
        "log": str(log_path.relative_to(ROOT)),
        "error": err_tail,
    }


def bundle_outputs() -> Path | None:
    """Kemas seluruh hasil eksperimen (tanpa duplikasi citra mentah work_p1_p5) ke satu arsip zip."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = ROOT / f"hasil_skripsi_vlm_ocr_{ts}.zip"
    include_dirs = (ROOT / "outputs", ROOT / "runs", ROOT / "configs")
    added = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for base in include_dirs:
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                if p.name == "last.pt":
                    continue
                zf.write(p, p.relative_to(ROOT))
                added += 1
    if added == 0:
        zip_path.unlink(missing_ok=True)
        return None
    size_mb = zip_path.stat().st_size / (1024 ** 2)
    print(f"[bundle] {added} file dikemas -> {zip_path.name} ({size_mb:.1f} MB)", flush=True)
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-runner eksperimen skripsi-vlm-ocr")
    parser.add_argument("--suite", choices=sorted(SUITES.keys()), default="all", help="Kelompok notebook")
    parser.add_argument("--install", action="store_true", help="Install dependensi sebelum eksekusi")
    parser.add_argument("--skip-done", action="store_true", help="Lewati notebook yang sudah ada di outputs/executed/")
    parser.add_argument("--dry-run", action="store_true", help="Tampilkan rencana tanpa menjalankan notebook")
    parser.add_argument("--timeout", type=int, default=0, help="Timeout per sel (detik, 0=tanpa batas)")
    parser.add_argument("--no-bundle", action="store_true", help="Jangan buat arsip zip hasil akhir")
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

    miss = missing_modules(required_modules(args.suite))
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

    rc = ensure_kernelspec()
    if rc != 0:
        return rc

    EXEC_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["SOCIOLLA_DATASET_DIR"] = str(ds_dir)
    env["PYTHONUTF8"] = "1"
    env["JUPYTER_PATH"] = os.pathsep.join(
        [str(Path(sys.prefix) / "share" / "jupyter"), env.get("JUPYTER_PATH", "")]
    ).strip(os.pathsep)

    results_map = load_existing_results()
    failed = False
    for nb_rel in notebooks:
        out_path = EXEC_DIR / Path(nb_rel).name
        if args.skip_done and out_path.exists():
            print(f"[SKIP] {nb_rel} (sudah ada: {out_path.relative_to(ROOT)})", flush=True)
            if results_map.get(nb_rel, {}).get("status") != "PASS":
                results_map[nb_rel] = {
                    "notebook": nb_rel,
                    "status": "SKIP",
                    "elapsed_s": 0.0,
                    "output": str(out_path.relative_to(ROOT)),
                }
            save_summary(args.suite, ds_dir, gpus, results_map)
            continue
        item = run_notebook(nb_rel, args.timeout, env)
        results_map[nb_rel] = item
        save_summary(args.suite, ds_dir, gpus, results_map)
        if item["status"] == "FAIL":
            failed = True
            break

    print(f"\n[summary] Disimpan ke {SUMMARY_PATH.relative_to(ROOT)}")
    if not args.no_bundle:
        bundle_outputs()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
