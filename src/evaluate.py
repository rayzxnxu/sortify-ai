"""Evaluasi model aktif MobileNetV2 (models/cnn/cnn.pt) pada split TEST 80/10/10 yang
direproduksi dari src/train_mobilenet.py (fungsi kumpulkan_data + SEED yang sama).

Split test tidak pernah dipakai untuk training maupun pemilihan model di train_mobilenet.py
(pemilihan model memakai split val), sehingga evaluasi ini bebas kebocoran ASAL split
berhasil direproduksi identik. Skrip ini juga memeriksa: (1) determinisme split, (2) duplikat
persis (SHA-256) antara test vs train/val di dalam dataset itu sendiri.

Hanya MEMBACA model & dataset. Menulis ke reports/:
  - evaluasi_mobilenet_clean.json
  - confusion_mobilenet_clean.png

Jalankan dari root repo:
  .\\venv\\Scripts\\python.exe src\\evaluate.py
"""
import sys
sys.dont_write_bytecode = True  # jangan membuat __pycache__ di src/

import hashlib, json, random, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torchvision import models
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import train_mobilenet as tm  # memakai konfigurasi & fungsi split yang sama persis

BASE = tm.BASE
OUT_DIR = BASE / "reports"
CPU_SAMPEL = 200  # jumlah gambar untuk pengukuran waktu CPU
WARMUP = 10


def split_deterministik():
    random.seed(tm.SEED)
    return tm.kumpulkan_data()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def muat_gambar(p):
    return ImageOps.exif_transpose(Image.open(p)).convert("RGB")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) Split + cek determinisme
    train_a, val_a, test_a = split_deterministik()
    train_b, val_b, test_b = split_deterministik()
    deterministik = (train_a == train_b) and (val_a == val_b) and (test_a == test_b)
    tidak_overlap = not (set(p for p, _ in test_a) & set(p for p, _ in train_a + val_a))
    print(f"split deterministik (2x jalan identik): {deterministik} | test tidak overlap train/val (path): {tidak_overlap}")

    # 2) Model
    ck = torch.load(BASE / "models" / "cnn" / "cnn.pt", map_location="cpu", weights_only=True)
    assert ck.get("arsitektur") == "mobilenet_v2", "cnn.pt bukan MobileNetV2"
    labels = ck["labels"]
    assert labels == tm.KELAS, "urutan label model != KELAS di train_mobilenet.py"
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(labels))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # 3) Evaluasi + waktu (GPU/CUDA bila ada), batch=1
    model.to(device)
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    x0 = tm.tf_eval(muat_gambar(test_a[0][0])).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x0)
    sync()

    y_true, y_pred, t_pre, t_fwd, cache = [], [], [], [], []
    for i, (p, y) in enumerate(test_a):
        t0 = time.perf_counter()
        x = tm.tf_eval(muat_gambar(p)).unsqueeze(0)
        t1 = time.perf_counter()
        xd = x.to(device)
        sync(); t2 = time.perf_counter()
        with torch.no_grad():
            pred = int(model(xd).argmax(1))
        sync(); t3 = time.perf_counter()
        y_true.append(y); y_pred.append(pred)
        t_pre.append((t1 - t0) * 1000); t_fwd.append((t3 - t2) * 1000)
        if i < CPU_SAMPEL:
            cache.append(x)

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    rep = classification_report(y_true, y_pred, target_names=labels, digits=4, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    print(f"\nTest n={len(y_true)} | accuracy={acc:.4f} | macro_f1={mf1:.4f}")
    print(classification_report(y_true, y_pred, target_names=labels, digits=4))
    print("Confusion matrix (baris=aktual, kolom=prediksi):", labels)
    print(cm)

    waktu = {
        "perangkat_utama": device + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""),
        "n_gambar": len(y_true),
        "forward_ms_rata2": float(np.mean(t_fwd)),
        "forward_ms_median": float(np.median(t_fwd)),
        "forward_ms_p95": float(np.percentile(t_fwd, 95)),
        "praproses_ms_rata2_cpu": float(np.mean(t_pre)),
        "ujung_ke_ujung_ms_rata2": float(np.mean(t_pre) + np.mean(t_fwd)),
        "catatan": f"batch=1, warm-up {WARMUP}x, praproses = buka file + EXIF + RGB + Resize256/CenterCrop224/Normalize",
    }

    # 4) Waktu forward di CPU (mensimulasikan server tanpa GPU)
    model.to("cpu")
    with torch.no_grad():
        for _ in range(WARMUP):
            model(cache[0])
        tc = []
        for x in cache:
            t0 = time.perf_counter(); model(x); tc.append((time.perf_counter() - t0) * 1000)
    waktu["cpu"] = {"n_gambar": len(tc), "forward_ms_rata2": float(np.mean(tc)),
                    "forward_ms_median": float(np.median(tc)), "forward_ms_p95": float(np.percentile(tc, 95)),
                    "jumlah_thread_torch": torch.get_num_threads()}
    print("\nWaktu:", json.dumps(waktu, indent=2, ensure_ascii=False))

    # 5) Duplikat persis antar-split di dalam dataset
    h_trval = {sha(p) for p, _ in train_a + val_a}
    dup = [p for p, _ in test_a if sha(p) in h_trval]
    print(f"\nGambar test yang isinya identik (SHA-256) dengan gambar train/val: {len(dup)}/{len(test_a)}")

    # 6) Gambar confusion matrix
    fig, ax = plt.subplots(figsize=(5, 4)); ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Prediksi", ylabel="Aktual", title=f"Confusion matrix MobileNetV2 (test 80/10/10, n={len(y_true)})")
    fig.tight_layout(); fig.savefig(OUT_DIR / "confusion_mobilenet_clean.png", dpi=180); plt.close(fig)

    hasil = {
        "waktu_eksekusi": datetime.now().isoformat(timespec="seconds"),
        "model": "models/cnn/cnn.pt (mobilenet_v2)",
        "sumber_split": f"src/train_mobilenet.py::kumpulkan_data, seed={tm.SEED}, rasio 80/10/10, dataset={tm.DATASET_DIR}",
        "split": {"train": len(train_a), "val": len(val_a), "test": len(test_a),
                  "deterministik_2x_jalan": deterministik, "test_tidak_overlap_path": tidak_overlap,
                  "test_duplikat_persis_dengan_train_val": len(dup)},
        "labels": labels,
        "accuracy": acc, "macro_f1": mf1,
        "classification_report": rep,
        "confusion_matrix": {"urutan_label": labels, "baris": "aktual", "kolom": "prediksi", "nilai": cm.tolist()},
        "waktu_inferensi": waktu,
    }
    (OUT_DIR / "evaluasi_mobilenet_clean.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nTersimpan: reports/evaluasi_mobilenet_clean.json, reports/confusion_mobilenet_clean.png")


if __name__ == "__main__":
    main()
