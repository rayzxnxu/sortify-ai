# 🗂️ Sortify AI — Backend Klasifikasi Sampah

> **Sortify** adalah aplikasi edukasi pemilahan sampah berbasis AI dan Web3 yang dikembangkan sebagai proyek kuliah. Repositori ini merupakan **backend AI** yang bertugas menerima foto sampah dari `sortify-frontend`, mengklasifikasikannya ke dalam 3 kategori, dan menghasilkan penjelasan edukatif menggunakan LLM (Gemini API) sebelum pengguna mencetak kartu edukasi ERC-1155 melalui `sortify-contracts`.

---

## 📐 Arsitektur Sistem Sortify

```
Frontend (sortify-frontend — React + Vite)
        │  multipart/form-data (gambar)
        ▼
┌─────────────────────────────────────────┐
│          sortify-ai  (repo ini)         │
│  FastAPI  ──►  CNN / SVM  ──►  Gemini  │
│               (klasifikasi)   (edukasi) │
└─────────────────────────────────────────┘
        │  JSON response (kategori + penjelasan)
        ▼
  Kurator verifikasi & mint kartu ERC-1155 (sortify-contracts)
```

Frontend berjalan di `localhost:5173` dan berkomunikasi dengan backend ini melalui HTTP (CORS sudah dikonfigurasi).

---

## 🤖 Arsitektur & Model AI

### Dataset

| Properti        | Keterangan                                                          |
| --------------- | ------------------------------------------------------------------- |
| Sumber          | Dataset klasifikasi sampah (disimpan lokal di `D:\proyek\dataset\`) |
| Kelas           | `organik`, `anorganik`, `kertas`                                    |
| Maks. per kelas | 900 gambar (diambil oleh `split_dataset.py`)                        |
| Pembagian       | Train 70% · Validasi 15% · Test 15%                                 |
| Format gambar   | `.jpg`, `.jpeg`, `.png`                                             |

---

### Perbandingan Performa Model (Test Set)

| Model           | Arsitektur / Pipeline                                  | Test Accuracy | Status                              |
| --------------- | ------------------------------------------------------ | ------------: | ----------------------------------- |
| **SVM**         | Flatten + StandardScaler + PCA(150) + SVC (RBF)        |    **74.6 %** | Alternatif ringan                   |
| **CNN Kustom**  | 3-Blok Conv2D (dilatih dari nol, 20 epoch)             |    **82.2 %** | Baseline                            |
| **MobileNetV2** | Transfer Learning ImageNet (3 warm-up + 7 fine-tuning) |   **97.42 %** | **Model produksi aktif (`cnn.pt`)** |

---

### Model 1 — CNN (`models/cnn/cnn.pt`)

File bobot aktif (`cnn.pt`) menyimpan flag `arsitektur` di dalamnya sehingga server secara otomatis memilih arsitektur yang sesuai saat startup.

#### a) CNN Kustom (baseline — `train_cnn.py`)

```
Input (3 × 128 × 128)
  │
  ├─ Blok 1: Conv2d(3→32, 3×3) ▸ BatchNorm2d ▸ ReLU ▸ MaxPool2d(2)
  ├─ Blok 2: Conv2d(32→64, 3×3) ▸ BatchNorm2d ▸ ReLU ▸ MaxPool2d(2)
  ├─ Blok 3: Conv2d(64→128, 3×3) ▸ BatchNorm2d ▸ ReLU ▸ MaxPool2d(2)
  │
  ├─ AdaptiveAvgPool2d(1×1) ▸ Flatten
  ├─ Dropout(0.3)
  └─ Linear(128 → 3)   ← 3 kelas output
```

- **Optimizer:** Adam (`lr=0.001`) · **Loss:** CrossEntropyLoss · **Epochs:** 20 (model terbaik dipilih berdasarkan val Macro-F1).
- **Hasil evaluasi test set:** Test Accuracy **82.2 %**, Test Macro-F1 **82.2 %**, Val Macro-F1 terbaik **81.9 %** (epoch 17), waktu inferensi ~38.8 ms/gambar.

#### b) MobileNetV2 (model produksi aktif — `train_mobilenet.py`)

Proses pelatihan dua tahap menggunakan bobot pretrained ImageNet (`MobileNet_V2_Weights.DEFAULT`):

| Tahap           | Deskripsi                                                           | Epoch | Learning Rate |
| --------------- | ------------------------------------------------------------------- | ----- | ------------- |
| **Warm-up**     | Hanya layer `classifier` yang dilatih; seluruh `features` dibekukan | 3     | `1e-3`        |
| **Fine-tuning** | Layer `features[10:]` dibuka dan dilatih bersama `classifier`       | 7     | `1e-4`        |

- **Input:** 224 × 224 (Resize 256 → CenterCrop 224)
- **Augmentasi training:** RandomResizedCrop, RandomHorizontalFlip, RandomRotation(15°), ColorJitter
- **Normalisasi:** `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`
- **Hasil evaluasi test set:** Test Accuracy **97.42 %**

---

### Model 2 — SVM (`models/svm/svm.pkl`)

Dilatih oleh `train_svm.py` menggunakan pipeline scikit-learn:

```
Flatten gambar (64×64×3 = 12.288 fitur)
  │
  ├─ StandardScaler
  ├─ PCA(n_components=150)
  └─ SVC(kernel='rbf', C=1, gamma='scale', class_weight='balanced')
```

- Hyperparameter `C` dipilih dari pencarian grid `{1, 10, 100}` berdasarkan val Macro-F1 terbaik (`C = 1`).
- **Hasil evaluasi test set:** Test Accuracy **74.6 %**, Test Macro-F1 **74.7 %**, waktu prediksi ~0.17 ms/gambar.

---

### Penanganan EXIF & Preprocessing di Server

Sebelum inferensi, gambar yang diunggah diproses di `api/main.py`:

1. **Validasi ukuran** — ditolak jika melebihi **5 MB**.
2. **Koreksi orientasi EXIF** — `ImageOps.exif_transpose()` memastikan foto dari kamera/HP tetap tegak.
3. **Konversi warna** — `Image.convert("RGB")` untuk menghilangkan kanal alpha atau mode grayscale.
4. **Transform model** — resize, crop, dan normalisasi sesuai arsitektur yang dimuat.

---

### Integrasi LLM — Gemini API

Setelah klasifikasi, fungsi `susun_penjelasan()` menghasilkan teks edukatif:

- **Jika `GEMINI_API_KEY` tersedia:** permintaan dikirim ke Gemini dengan instruksi sistem ramah & singkat (3–4 kalimat) mengacu pada `api/katalog.json`.
- **Jika API Key tidak ada / gagal:** teks fallback dari `api/katalog.json` digunakan secara langsung.
- Response menyertakan field `sumber_penjelasan`: `"gemini"` atau `"katalog"`.
- **Ambang keyakinan:** jika confidence CNN < 0.6, field `perlu_dicek: true` dikirim ke frontend sebagai peringatan bagi kurator.

---

## 📁 Struktur Folder

```
sortify-ai/
│
├── api/
│   ├── main.py            # Server FastAPI — endpoint utama
│   └── katalog.json       # Data edukasi 3 kategori sampah
│
├── models/
│   ├── cnn/
│   │   ├── cnn.pt                    # Bobot model MobileNetV2 aktif
│   │   ├── cnn_lama.pt               # Backup bobot CNN baseline
│   │   ├── metrics.json              # Metrik evaluasi test set
│   │   ├── classification_report.json
│   │   ├── history.csv               # Loss & F1 per epoch
│   │   ├── confusion.png             # Confusion matrix
│   │   └── curves.png                # Kurva loss training
│   └── svm/
│       ├── svm.pkl                   # Pipeline SVM tersimpan
│       ├── metrics.json
│       ├── classification_report.json
│       └── confusion.png
│
├── src/
│   ├── split_dataset.py   # Membagi dataset mentah → train/val/test
│   ├── train_cnn.py       # Melatih CNN kustom (baseline)
│   ├── train_mobilenet.py # Melatih MobileNetV2 dengan fine-tuning
│   ├── train_svm.py       # Melatih pipeline SVM
│   └── evaluate.py        # Skrip evaluasi tambahan
│
├── .env                   # ⚠️ JANGAN di-commit — berisi API Key
├── .env.example           # Template variabel lingkungan
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ✅ Prasyarat

| Kebutuhan           | Versi                                 |
| ------------------- | ------------------------------------- |
| Python              | ≥ 3.10                                |
| pip                 | ≥ 23                                  |
| (Opsional) GPU CUDA | Untuk pelatihan/inferensi lebih cepat |

---

## 🚀 Panduan Instalasi

### 1. Clone repositori

```bash
git clone [https://github.com/rayzxnxu/sortify-ai.git](https://github.com/rayzxnxu/sortify-ai.git)
cd sortify-ai
```

### 2. Buat dan aktifkan virtual environment

```powershell
# Buat virtual environment
python -m venv venv

# Aktifkan di Windows PowerShell
.\venv\Scripts\Activate.ps1
```

> **Catatan:** Jika muncul error _"execution of scripts is disabled"_, jalankan perintah berikut sekali, lalu ulangi aktivasi:
>
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 3. Install dependensi

```powershell
pip install -r requirements.txt
```

> **PyTorch** tidak termasuk dalam `requirements.txt` karena variannya bergantung pada hardware (CPU/CUDA). Install sesuai platform dari [pytorch.org](https://pytorch.org/get-started/locally/).
>
> Contoh untuk CPU:
>
> ```powershell
> pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
> ```

---

## ⚙️ Konfigurasi Environment

Buat file `.env` di root repositori berdasarkan template berikut:

**`.env.example`**

```dotenv
# Kunci API Google Gemini untuk fitur penjelasan edukatif
# Dapatkan di: [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
GEMINI_API_KEY=your_gemini_api_key_here

# Model Gemini yang digunakan (opsional, default sesuai api/main.py)
GEMINI_MODEL=gemini-3.5-flash
```

Salin template ke file `.env` dan isi dengan API Key Anda:

```powershell
Copy-Item .env.example .env
# Edit .env dan isi GEMINI_API_KEY dengan key asli Anda
```

> **Perhatian:** File `.env` sudah masuk `.gitignore`. Jangan pernah meng-commit API Key ke repositori. Jika `GEMINI_API_KEY` tidak diisi, server tetap berjalan menggunakan teks fallback dari `api/katalog.json`.

---

## ▶️ Cara Menjalankan Server

```powershell
uvicorn api.main:app --reload
```

Server akan berjalan di **`http://127.0.0.1:8000`**.

| URL                           | Keterangan                                     |
| ----------------------------- | ---------------------------------------------- |
| `http://127.0.0.1:8000/docs`  | Swagger UI — dokumentasi & uji coba interaktif |
| `http://127.0.0.1:8000/redoc` | ReDoc — dokumentasi alternatif                 |

---

## 📡 Dokumentasi Endpoint API

### `GET /kesehatan`

Memeriksa status server dan komponen yang aktif.

**Response:**

```json
{
  "status": "ok",
  "device": "cpu",
  "gemini_aktif": true
}
```

---

### `GET /katalog`

Mengembalikan seluruh data edukasi 3 kategori sampah dari `api/katalog.json`.

**Response:**

```json
{
  "organik": {
    "nama": "Sampah Organik",
    "definisi": "Sampah yang berasal dari bahan hayati dan dapat terurai secara biologis.",
    "contoh": ["sisa makanan", "kulit buah", "sisa sayur", "daun"],
    "cara_memilah": "Pisahkan dari sampah kering dan tempatkan di wadah tersendiri agar bisa dikomposkan.",
    "tips": "Jangan dicampur dengan plastik atau kertas supaya sampah lain tidak ikut basah dan kotor."
  },
  "anorganik": { "...": "..." },
  "kertas": { "...": "..." }
}
```

---

### `POST /klasifikasi`

Mengklasifikasikan gambar sampah dan mengembalikan kategori beserta penjelasan edukatif.

**Request:** `multipart/form-data`

| Parameter | Tipe                   | Wajib | Keterangan                                                       |
| --------- | ---------------------- | ----- | ---------------------------------------------------------------- |
| `file`    | `UploadFile` (gambar)  | ✅    | File gambar sampah (maks. **5 MB**; format: JPG, PNG, WebP, BMP) |
| `model`   | `string` (query param) | ❌    | Pilih model: `cnn` (default) atau `svm`                          |

**Contoh request dengan `curl`:**

```bash
# Menggunakan model CNN (default)
curl -X POST "[http://127.0.0.1:8000/klasifikasi](http://127.0.0.1:8000/klasifikasi)" \
  -F "file=@/path/ke/gambar.jpg"

# Menggunakan model SVM
curl -X POST "[http://127.0.0.1:8000/klasifikasi?model=svm](http://127.0.0.1:8000/klasifikasi?model=svm)" \
  -F "file=@/path/ke/gambar.jpg"
```

**Contoh Response (sukses — model CNN):**

```json
{
  "kategori": "organik",
  "confidence": 0.9231,
  "probabilitas": {
    "anorganik": 0.0312,
    "kertas": 0.0457,
    "organik": 0.9231
  },
  "model": "cnn",
  "perlu_dicek": false,
  "penjelasan": "Sampah ini termasuk kategori Sampah Organik, yaitu sampah dari bahan hayati yang dapat terurai. Contohnya antara lain sisa makanan, kulit buah, sisa sayur, dan daun. Pisahkan dari sampah kering dan simpan di wadah tersendiri agar bisa dikomposkan. Jangan dicampur dengan plastik atau kertas agar sampah lain tidak ikut basah.",
  "sumber_penjelasan": "gemini"
}
```

**Contoh Response (model SVM):**

```json
{
  "kategori": "anorganik",
  "confidence": null,
  "probabilitas": null,
  "model": "svm",
  "perlu_dicek": false,
  "penjelasan": "...",
  "sumber_penjelasan": "gemini"
}
```

> **Catatan:** Model SVM tidak menghasilkan skor probabilitas, sehingga `confidence` dan `probabilitas` bernilai `null` dan `perlu_dicek` selalu `false`.

**Kode Error:**

| Kode  | Pesan                                     | Penyebab                                             |
| ----- | ----------------------------------------- | ---------------------------------------------------- |
| `400` | `Parameter model harus 'cnn' atau 'svm'.` | Nilai query param `model` tidak valid                |
| `400` | `File bukan gambar yang valid.`           | File yang diunggah bukan format gambar yang dikenali |
| `413` | `Ukuran gambar maksimal 5 MB.`            | File melebihi batas 5 MB                             |

---

## 👥 Tim Pengembang Sortify

| Nama | Peran | Tanggung Jawab |
| --- | --- | --- |
| **Dinda Triamita**<br>(246651028) | Lead AI Engineer, Backend API & Integrasi Frontend Web3 | Kurasi dataset Kaggle (8 sub-kelas menjadi 3 kelas target, 6.571 citra), split bebas kebocoran data (70/15/15 baseline & 80/10/10 produksi), pelatihan & evaluasi MobileNetV2, CNN Kustom, dan SVM, REST API FastAPI (validasi 5 MB, koreksi EXIF, ambang 0.6, grounded prompting Gemini LLM + fallback), antarmuka dasar Frontend Web3 (`sortify-frontend`), serta koordinasi owner/multi-kurator dan saldo gas SepoliaETH |
| **Dika Saputri**<br>(246651013) | Smart Contract ERC-1155, Blockchain Testing & IPFS Engineer | Implementasi `SortifyCards.sol` (ERC-1155 & Ownable), kontrol akses multi-kurator, kuota write-once 100 token/kartu, pola keamanan CEI pada `mintCard`, automated testing & code coverage Hardhat (12 skenario, 95,65%), pinning aset & metadata JSON ke Pinata IPFS, deployment & inisialisasi Sepolia, serta ekspor ABI ke frontend |
| **Dela Saputri**<br>(246651016) | UI/UX Flow Designer, Kurasi Materi & Dokumentasi Laporan | Perancangan diagram arsitektur sistem dan User Flow, kurasi materi edukasi sampah (`api/katalog.json`) serta aset visual 3 kartu edukasi, penyusunan & penyelarasan Proposal dan Laporan Akhir Proyek Terpadu, slide presentasi, dan perapian arsip pengumpulan proyek |
| **Sri Wahyuni**<br>(246651011) | Quality Assurance, Kurator Testnet, Usability Testing & Video Demo | Instalasi mandiri & pengujian fungsional end-to-end lokal (`localhost:5173`), peran akun kurator kedua on-chain di Sepolia, pengujian 6 skenario alur terpadu, koordinasi usability testing (3 responden), serta perekaman video demonstrasi dan pengumpulan bukti transaksi Sepolia |

> **Catatan:** Pembagian peran di atas mencerminkan penyesuaian internal tim selama tahap pengembangan dan integrasi sistem agar selaras dengan Log Kontribusi Kerja Individu.

---

## 📄 Lisensi

Hak Cipta © 2026 Tim Sortify (Kelompok 6 — D4 Teknik Informatika Multimedia, Politeknik Negeri Samarinda).  
Repositori ini disusun untuk keperluan proyek akhir dan audit penilaian akademik. Penggunaan, distribusi, atau publikasi terbuka memerlukan persetujuan seluruh anggota tim.

---

<p align="center">Tim Sortify (Kelompok 6) — Edukasi Pilah Sampah Berbasis AI & Blockchain</p>
