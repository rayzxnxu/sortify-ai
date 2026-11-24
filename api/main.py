import io, json, os
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps, UnidentifiedImageError
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from fastapi.middleware.cors import CORSMiddleware

BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_LLM = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
AMBANG_YAKIN = 0.6
MAKS_BYTE = 5 * 1024 * 1024

KATALOG = json.loads((Path(__file__).parent / "katalog.json").read_text(encoding="utf-8"))
gemini = genai.Client(api_key=API_KEY) if API_KEY else None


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


device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(BASE / "models" / "cnn" / "cnn.pt", map_location=device, weights_only=True)
LABELS = ckpt["labels"]

if ckpt.get("arsitektur") == "mobilenet_v2":
    cnn = models.mobilenet_v2(weights=None)
    cnn.classifier[1] = nn.Linear(cnn.last_channel, len(LABELS))
    tf_cnn = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(ckpt["ukuran"]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
else:
    cnn = ModelCNN(len(LABELS))
    tf_cnn = transforms.Compose([
        transforms.Resize((ckpt["ukuran"], ckpt["ukuran"])),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

cnn.load_state_dict(ckpt["state_dict"])
cnn.to(device).eval()
svm_ckpt = joblib.load(BASE / "models" / "svm" / "svm.pkl")

app = FastAPI(title="Sortify AI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def prediksi_cnn(img):
    x = tf_cnn(img).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(cnn(x), dim=1)[0].cpu().numpy()
    i = int(p.argmax())
    return LABELS[i], float(p[i]), {LABELS[j]: round(float(p[j]), 4) for j in range(len(LABELS))}


def prediksi_svm(img):
    u = svm_ckpt["ukuran"]
    arr = np.asarray(img.resize((u, u)), dtype=np.float32).ravel() / 255.0
    i = int(svm_ckpt["model"].predict(arr[None])[0])
    return svm_ckpt["labels"][i], None, None


def susun_penjelasan(kategori):
    k = KATALOG[kategori]
    teks_katalog = (f"{k['definisi']} Contoh: {', '.join(k['contoh'])}. "
                    f"Cara memilah: {k['cara_memilah']} Tips: {k['tips']}")
    if gemini is None:
        return teks_katalog, "katalog"
    materi = json.dumps(k, ensure_ascii=False)
    perintah = (f"Sampah pada foto yang diunggah pengguna diklasifikasikan sebagai "
                f"'{k['nama']}'. Jelaskan kepada pengguna apa artinya dan cara memilahnya.\n\n"
                f"MATERI:\n{materi}")
    try:
        resp = gemini.models.generate_content(
            model=MODEL_LLM,
            contents=perintah,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Kamu asisten edukasi pemilahan sampah. Jawab dalam bahasa Indonesia, "
                    "ramah dan singkat (3 sampai 4 kalimat). Gunakan HANYA informasi dari "
                    "MATERI yang diberikan. Jika sesuatu tidak ada di materi, jangan "
                    "mengarang; katakan bahwa informasinya belum tersedia."
                ),
                temperature=0.3,
            ),
        )
        teks = (resp.text or "").strip()
        if teks:
            return teks, "gemini"
    except Exception as e:
        print("Gemini gagal, memakai teks katalog:", e)
    return teks_katalog, "katalog"


@app.get("/kesehatan")
def kesehatan():
    return {"status": "ok", "device": device, "gemini_aktif": gemini is not None}


@app.get("/katalog")
def katalog():
    return KATALOG


@app.post("/klasifikasi")
def klasifikasi(file: UploadFile = File(...), model: str = "cnn"):
    if model not in ("cnn", "svm"):
        raise HTTPException(400, "Parameter model harus 'cnn' atau 'svm'.")
    data = file.file.read(MAKS_BYTE + 1)
    if len(data) > MAKS_BYTE:
        raise HTTPException(413, "Ukuran gambar maksimal 5 MB.")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File bukan gambar yang valid.")

    if model == "cnn":
        kategori, conf, probabilitas = prediksi_cnn(img)
    else:
        kategori, conf, probabilitas = prediksi_svm(img)
    penjelasan, sumber = susun_penjelasan(kategori)

    return {
        "kategori": kategori,
        "confidence": conf,
        "probabilitas": probabilitas,
        "model": model,
        "perlu_dicek": conf is not None and conf < AMBANG_YAKIN,
        "penjelasan": penjelasan,
        "sumber_penjelasan": sumber,
    }