from pathlib import Path
import json, time
import numpy as np, joblib
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(r"D:\proyek\dataset\sortify")
OUT = Path("models/svm")
UKURAN = 64
EKSTENSI = {".jpg", ".jpeg", ".png"}


def muat(bagian):
    kelas = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())
    X, y = [], []
    for i, k in enumerate(kelas):
        for f in sorted((DATA / bagian / k).iterdir()):
            if f.suffix.lower() in EKSTENSI:
                img = Image.open(f).convert("RGB").resize((UKURAN, UKURAN))
                X.append(np.asarray(img, dtype=np.float32).ravel() / 255.0)
                y.append(i)
    return np.array(X), np.array(y), kelas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr, labels = muat("train")
    X_va, y_va, _ = muat("val")
    X_te, y_te, _ = muat("test")
    print("Kelas:", labels, {"train": len(y_tr), "val": len(y_va), "test": len(y_te)})

    terbaik = (-1, None, None)
    for C in [1, 10, 100]:
        model = make_pipeline(
            StandardScaler(),
            PCA(n_components=150, random_state=42),
            SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced"),
        )
        model.fit(X_tr, y_tr)
        skor = f1_score(y_va, model.predict(X_va), average="macro", zero_division=0)
        print(f"C={C}: val_macro_f1={skor:.4f}")
        if skor > terbaik[0]:
            terbaik = (skor, C, model)
    skor_val, C_terbaik, model = terbaik

    t0 = time.perf_counter()
    y_pred = model.predict(X_te)
    ms = (time.perf_counter() - t0) / len(y_te) * 1000

    metrics = {
        "labels": labels, "C_terbaik": C_terbaik, "val_macro_f1": float(skor_val),
        "test_accuracy": float(accuracy_score(y_te, y_pred)),
        "test_macro_f1": float(f1_score(y_te, y_pred, average="macro", zero_division=0)),
        "waktu_prediksi_ms_per_gambar_kasar": ms,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    laporan = classification_report(y_te, y_pred, target_names=labels,
                                    output_dict=True, zero_division=0)
    (OUT / "classification_report.json").write_text(json.dumps(laporan, indent=2))
    joblib.dump({"model": model, "labels": labels, "ukuran": UKURAN}, OUT / "svm.pkl")

    cm = confusion_matrix(y_te, y_pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(5, 4)); ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Prediksi", ylabel="Aktual", title="Confusion matrix SVM (test)")
    fig.tight_layout(); fig.savefig(OUT / "confusion.png", dpi=180); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()