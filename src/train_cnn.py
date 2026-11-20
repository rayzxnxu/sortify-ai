from pathlib import Path
import json, copy, random, time
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(r"D:\proyek\dataset\sortify")
OUT = Path("models/cnn")
UKURAN, BATCH, EPOCHS, SEED = 128, 32, 20, 42


class ModelCNN(nn.Module):
    def __init__(self, n_kelas):
        super().__init__()
        def blok(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.fitur = nn.Sequential(blok(3, 32), blok(32, 64), blok(64, 128))
        self.klasifikasi = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                         nn.Dropout(0.3), nn.Linear(128, n_kelas))

    def forward(self, x):
        return self.klasifikasi(self.fitur(x))


def evaluasi(model, loader, loss_fn, device):
    model.eval(); total = 0; preds = []; trues = []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total += loss_fn(logits, yb).item() * len(yb)
            preds.append(logits.argmax(1).cpu().numpy())
            trues.append(yb.cpu().numpy())
    return total / len(loader.dataset), np.concatenate(trues), np.concatenate(preds)


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    OUT.mkdir(parents=True, exist_ok=True)

    norm = transforms.Normalize([0.5] * 3, [0.5] * 3)
    tf_train = transforms.Compose([transforms.Resize((UKURAN, UKURAN)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
        transforms.ToTensor(), norm])
    tf_eval = transforms.Compose([transforms.Resize((UKURAN, UKURAN)),
        transforms.ToTensor(), norm])

    ds = {s: datasets.ImageFolder(DATA / s, tf_train if s == "train" else tf_eval)
          for s in ["train", "val", "test"]}
    labels = ds["train"].classes
    loaders = {s: DataLoader(ds[s], batch_size=BATCH, shuffle=(s == "train"), num_workers=2)
               for s in ds}
    print("Kelas:", labels, {s: len(ds[s]) for s in ds})

    model = ModelCNN(len(labels)).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best_score, best_state, best_epoch, history = -1, None, 0, []

    for epoch in range(1, EPOCHS + 1):
        model.train(); running = 0
        for xb, yb in loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad(); loss = loss_fn(model(xb), yb)
            loss.backward(); optim.step(); running += loss.item() * len(yb)
        val_loss, y_val, p_val = evaluasi(model, loaders["val"], loss_fn, device)
        score = f1_score(y_val, p_val, average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": running / len(ds["train"]),
                        "val_loss": val_loss, "val_macro_f1": score})
        print(f"Epoch {epoch}: val_loss={val_loss:.4f} val_macro_f1={score:.4f}")
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    if device == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, y_true, y_pred = evaluasi(model, loaders["test"], loss_fn, device)
    if device == "cuda": torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / len(y_true) * 1000

    metrics = {"labels": labels, "best_epoch": best_epoch, "val_macro_f1": float(best_score),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "waktu_inferensi_ms_per_gambar_kasar": ms}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = classification_report(y_true, y_pred, target_names=labels,
                                   output_dict=True, zero_division=0)
    (OUT / "classification_report.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
    torch.save({"state_dict": best_state, "labels": labels, "ukuran": UKURAN}, OUT / "cnn.pt")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(5, 4)); ax.imshow(cm, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Prediksi", ylabel="Aktual", title="Confusion matrix (test)")
    fig.tight_layout(); fig.savefig(OUT / "confusion.png", dpi=180); plt.close(fig)

    h = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(h.epoch, h.train_loss, label="Train loss")
    ax.plot(h.epoch, h.val_loss, label="Validation loss")
    ax.axvline(best_epoch, ls="--", c="#d88124", label=f"Epoch terpilih {best_epoch}")
    ax.set(xlabel="Epoch", ylabel="Cross entropy"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "curves.png", dpi=180); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()