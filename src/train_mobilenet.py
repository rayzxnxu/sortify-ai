import random
import shutil
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Pengaturan dasar
BASE = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE.parent / "dataset"  # D:\proyek\dataset
MODEL_PATH = BASE / "models" / "cnn" / "cnn.pt"
BACKUP_PATH = BASE / "models" / "cnn" / "cnn_lama.pt"

KELAS = ["anorganik", "kertas", "organik"]
EKSTENSI = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UKURAN = 224
BATCH_SIZE = 32
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


def kumpulkan_data():
    train_data, val_data, test_data = [], [], []
    for idx, nama_kelas in enumerate(KELAS):
        folder = DATASET_DIR / nama_kelas
        if not folder.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {folder}")
        files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EKSTENSI]
        random.shuffle(files)
        n = len(files)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        train_data += [(p, idx) for p in files[:n_train]]
        val_data += [(p, idx) for p in files[n_train : n_train + n_val]]
        test_data += [(p, idx) for p in files[n_train + n_val :]]
        print(f"Kelas '{nama_kelas}': {n} gambar (train={n_train}, val={n_val}, test={n - n_train - n_val})")
    return train_data, val_data, test_data


class SampahDataset(Dataset):
    def __init__(self, items, tf):
        self.items = items
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return self.tf(img), label


tf_train = transforms.Compose([
    transforms.RandomResizedCrop(UKURAN, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

tf_eval = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(UKURAN),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def evaluasi(model, loader, device):
    model.eval()
    benar, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            benar += (pred == y).sum().item()
            total += y.size(0)
    return benar / max(total, 1)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Memakai device:", device)

    train_items, val_items, test_items = kumpulkan_data()
    train_loader = DataLoader(SampahDataset(train_items, tf_train), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(SampahDataset(val_items, tf_eval), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(SampahDataset(test_items, tf_eval), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Muat MobileNetV2 pretrained ImageNet
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, len(KELAS))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    best_val = 0.0
    best_state = None

    # Tahap 1: Latih layer klasifikasi saja (3 epoch)
    for p in model.features.parameters():
        p.requires_grad = False
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

    print("\n--- Tahap 1: Warm-up classifier (3 epoch) ---")
    for epoch in range(1, 4):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        acc = evaluasi(model, val_loader, device)
        print(f"Epoch {epoch}/3 - Val Acc: {acc:.4f}")
        if acc > best_val:
            best_val = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Tahap 2: Buka lapisan akhir MobileNetV2 untuk fine-tuning (7 epoch)
    for p in model.features[10:].parameters():
        p.requires_grad = True
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    print("\n--- Tahap 2: Fine-tuning (7 epoch) ---")
    for epoch in range(1, 8):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        acc = evaluasi(model, val_loader, device)
        print(f"Epoch {epoch}/7 - Val Acc: {acc:.4f}")
        if acc > best_val:
            best_val = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Uji di test set
    model.load_state_dict(best_state)
    test_acc = evaluasi(model, test_loader, device)
    print(f"\nAkurasi Terbaik Val: {best_val:.4f} | Akurasi Test: {test_acc:.4f}")

    # Backup model lama jika belum ada backup
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and not BACKUP_PATH.exists():
        shutil.copy2(MODEL_PATH, BACKUP_PATH)
        print(f"Model lama diamankan ke: {BACKUP_PATH}")

    torch.save(
        {
            "arsitektur": "mobilenet_v2",
            "labels": KELAS,
            "ukuran": UKURAN,
            "state_dict": best_state,
        },
        MODEL_PATH,
    )
    print(f"Model MobileNetV2 tersimpan ke: {MODEL_PATH}")


if __name__ == "__main__":
    main()