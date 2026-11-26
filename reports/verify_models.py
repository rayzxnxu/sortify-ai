"""Verifikasi ringan: memastikan bobot di models/ bisa dimuat dan konsisten dengan api/katalog.json.

Skrip ini hanya MEMBACA models/ dan api/, lalu menulis reports/model_verification.json.
Tidak mengimpor api/main.py (agar tidak membuat cache/efek samping di api/).
Jalankan dari root repo:  .\\venv\\Scripts\\python.exe reports\\verify_models.py
"""
import hashlib, json, platform, sys, time
from datetime import datetime
from pathlib import Path

import joblib, numpy as np, sklearn, torch, torchvision
from torch import nn
from torchvision import models

BASE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "model_verification.json"
KATALOG = json.loads((BASE / "api" / "katalog.json").read_text(encoding="utf-8"))
hasil = {"waktu": datetime.now().isoformat(timespec="seconds"), "checks": {}}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cek(nama, fn):
    try:
        hasil["checks"][nama] = {"status": "PASS", **fn()}
    except Exception as e:
        hasil["checks"][nama] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}


class ModelCNN(nn.Module):  # salinan struktur dari src/train_cnn.py & api/main.py
    def __init__(self, n):
        super().__init__()
        def blok(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.fitur = nn.Sequential(blok(3, 32), blok(32, 64), blok(64, 128))
        self.klasifikasi = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n))

    def forward(self, x):
        return self.klasifikasi(self.fitur(x))


def muat_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    labels = ck["labels"]
    if ck.get("arsitektur") == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.last_channel, len(labels))
    else:
        m = ModelCNN(len(labels))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    ukuran = ck["ukuran"]
    with torch.no_grad():
        x = torch.zeros(1, 3, ukuran, ukuran)
        t0 = time.perf_counter(); logit = m(x); ms = (time.perf_counter() - t0) * 1000
    prob = torch.softmax(logit, 1)[0]
    return {
        "arsitektur_di_checkpoint": ck.get("arsitektur", "(tidak ada -> CNN kustom)"),
        "kunci_checkpoint": sorted(ck.keys()),
        "labels": labels, "ukuran_input": ukuran,
        "jumlah_parameter": sum(p.numel() for p in m.parameters()),
        "bentuk_output_dummy": list(logit.shape),
        "jumlah_softmax_dummy": round(float(prob.sum()), 6),
        "waktu_forward_dummy_cpu_ms_sekali_jalan": round(ms, 2),
        "label_cocok_katalog": sorted(labels) == sorted(KATALOG.keys()),
    }


def cek_svm():
    ck = joblib.load(BASE / "models" / "svm" / "svm.pkl")
    u = ck["ukuran"]
    x = np.zeros((1, u * u * 3), dtype=np.float32)
    pred = int(ck["model"].predict(x)[0])
    return {
        "kunci_checkpoint": sorted(ck.keys()), "labels": ck["labels"], "ukuran_input": u,
        "langkah_pipeline": [type(s[1]).__name__ for s in ck["model"].steps],
        "parameter_svc": {k: str(v) for k, v in ck["model"].steps[-1][1].get_params().items()
                          if k in ("kernel", "C", "gamma", "class_weight", "probability")},
        "pca_n_components": int(ck["model"].steps[1][1].n_components),
        "prediksi_dummy_indeks": pred, "prediksi_dummy_label": ck["labels"][pred],
        "label_cocok_katalog": sorted(ck["labels"]) == sorted(KATALOG.keys()),
    }


def cek_katalog():
    wajib = {"nama", "definisi", "contoh", "cara_memilah", "tips"}
    return {"kunci_kategori": list(KATALOG.keys()),
            "kunci_lengkap": all(wajib <= set(v) for v in KATALOG.values())}


hasil["lingkungan"] = {"python": platform.python_version(), "torch": torch.__version__,
                       "torchvision": torchvision.__version__, "scikit-learn": sklearn.__version__,
                       "numpy": np.__version__, "cuda_tersedia": torch.cuda.is_available()}
cek("cnn_aktif (models/cnn/cnn.pt)", lambda: muat_ckpt(BASE / "models/cnn/cnn.pt"))
cek("cnn_lama (models/cnn/cnn_lama.pt)", lambda: muat_ckpt(BASE / "models/cnn/cnn_lama.pt"))
cek("svm (models/svm/svm.pkl)", cek_svm)
cek("katalog (api/katalog.json)", cek_katalog)

hasil["file_model"] = [
    {"path": str(p.relative_to(BASE)).replace("\\", "/"), "ukuran_byte": p.stat().st_size,
     "ukuran_mb": round(p.stat().st_size / 1024 / 1024, 2),
     "sha256": sha256(p) if p.suffix in (".pt", ".pkl") else None}
    for p in sorted((BASE / "models").rglob("*")) if p.is_file()
]
hasil["ringkasan"] = {"semua_lulus": all(c["status"] == "PASS" for c in hasil["checks"].values())}
OUT.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(hasil, indent=2, ensure_ascii=False))
