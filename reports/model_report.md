# Laporan Model — Sortify AI

> Dokumen ini dibuat dari pembacaan `README.md`, `src/*.py`, `api/main.py`, `api/katalog.json`, `.gitignore`, dan isi `models/`.
> Verifikasi pemuatan model: [`model_verification.json`](model_verification.json) (dihasilkan oleh [`verify_models.py`](verify_models.py), tanggal 2026-11-26).
> Evaluasi MobileNetV2 dihasilkan oleh [`src/evaluate.py`](../src/evaluate.py) (hasil mentah: [`evaluasi_mobilenet_clean.json`](evaluasi_mobilenet_clean.json)).
> Tidak ada angka yang dikarang. Nilai yang tidak tersedia di workspace ditandai `[ISI_DARI_HASIL_COLAB]`.

---

## 0. Catatan Penting: 3 Kelas Target dari 8 Sub-Kelas Dataset

**Tidak ada model 8 kelas yang hilang.** Model dilatih dan memprediksi **3 kelas target** (`organik`, `anorganik`, `kertas`). Ketiganya dibentuk dari **pengelompokan 8 sub-kelas dataset sampah Kaggle terpilih** (sub-kelas `battery`, `clothes`, `shoes`, dan `trash` dikecualikan), supaya sesuai dengan 3 jenis kartu ERC-1155 di aplikasi Sortify.

| Sumber | Bukti 3 kelas |
|---|---|
| `models/cnn/cnn.pt`, `cnn_lama.pt`, `models/svm/svm.pkl` | Field `labels` = `['anorganik', 'kertas', 'organik']` (dibaca langsung saat verifikasi) |
| `api/katalog.json` | 3 kunci: `organik`, `anorganik`, `kertas` |
| `src/split_dataset.py`, `src/train_*.py` | `KELAS` berisi 3 nama kelas yang sama |

Status verifikasi keterangan dataset:
- **Berasal dari keterangan tim.** Pengelompokan 8 → 3 dan daftar sub-kelas yang dikecualikan tidak tertulis di kode, komentar, maupun `README.md`.
- **Pemetaan sub-kelas ke 3 kelas tidak tertulis di repo** dan tidak dicantumkan di sini agar tidak menebak.
- **Struktur dataset lokal sudah berupa 3 folder hasil pengelompokan.** `D:\proyek\dataset\{anorganik,kertas,organik}` berisi 6.571 file `.jpg` tanpa subfolder (anorganik 3.645, kertas 1.941, organik 985), dengan tanggal file 16 November 2026. Folder 8 sub-kelas aslinya tidak ada di workspace.

Folder `reports/` kosong sebelumnya, dan tidak ada skrip di `src/` atau keterangan di `README.md` yang menetapkan nama/format output untuk folder ini (sudah dicari kata `reports`/`laporan`). Nama file di sini adalah pilihan sendiri.

---

## 1. Pemetaan Label

Indeks kelas diurutkan alfabetis (sama di CNN, SVM, dan API). `api/main.py` memakai label dari model sebagai kunci ke `KATALOG[kategori]`.

| Indeks | Label model | Kunci `katalog.json` | `nama` di katalog | Contoh di katalog |
|---:|---|---|---|---|
| 0 | `anorganik` | `anorganik` | Sampah Anorganik | botol plastik, kantong plastik, kaleng, botol kaca |
| 1 | `kertas` | `kertas` | Daur Ulang / Kertas | kardus, koran, kertas bekas, kemasan karton |
| 2 | `organik` | `organik` | Sampah Organik | sisa makanan, kulit buah, sisa sayur, daun |

Hasil verifikasi: label ketiga model **cocok** dengan kunci katalog, dan setiap entri katalog memuat `nama`, `definisi`, `contoh`, `cara_memilah`, `tips`.

---

## 2. Arsitektur & Konfigurasi Model

### 2.1 CNN aktif — MobileNetV2 (`models/cnn/cnn.pt`, dilatih oleh `src/train_mobilenet.py`)

| Aspek | Nilai (dari kode / checkpoint) |
|---|---|
| Framework | PyTorch / torchvision |
| Arsitektur | `mobilenet_v2`, `classifier[1]` diganti `Linear(1280 → 3)` |
| Bobot awal | `MobileNet_V2_Weights.DEFAULT` (ImageNet) |
| Jumlah parameter | 2.227.715 (diukur saat verifikasi) |
| Ukuran input | 224 × 224 |
| Loss | `CrossEntropyLoss` |
| Optimizer | Adam |
| Tahap 1 (warm-up) | 3 epoch, `lr=1e-3`, hanya `classifier` dilatih (`features` dibekukan) |
| Tahap 2 (fine-tuning) | 7 epoch, `lr=1e-4`, `features[10:]` + `classifier` dilatih |
| Batch size | 32 |
| Seed | 42 |
| Pemilihan model | Val accuracy tertinggi dari 10 epoch |
| Scheduler / early stopping | Tidak ada |
| Augmentasi train | `RandomResizedCrop(224, scale=(0.75, 1.0))`, `RandomHorizontalFlip`, `RandomRotation(15)`, `ColorJitter(0.25, 0.25, 0.2, 0.05)` |
| Preprocessing eval/inferensi | `Resize(256)` → `CenterCrop(224)` → `ToTensor` → `Normalize` ImageNet |
| Pembagian data | 80% / 10% / 10% (acak per kelas dari folder mentah, seed 42) |
| Isi checkpoint | `arsitektur`, `labels`, `state_dict`, `ukuran` |

### 2.2 CNN kustom (baseline) — `models/cnn/cnn_lama.pt` (dilatih oleh `src/train_cnn.py`)

| Aspek | Nilai |
|---|---|
| Struktur | 3 blok `Conv2d(3×3) → BatchNorm → ReLU → MaxPool(2)` dengan 32 → 64 → 128 kanal, lalu `AdaptiveAvgPool2d(1) → Flatten → Dropout(0.3) → Linear(128 → 3)` |
| Jumlah parameter | 94.083 |
| Ukuran input | 128 × 128, normalisasi mean/std 0,5 |
| Optimizer / loss | Adam `lr=0.001` / `CrossEntropyLoss` |
| Batch / epoch | 32 / 20 |
| Augmentasi train | `RandomHorizontalFlip`, `RandomRotation(10)` |
| Pemilihan model | Val macro-F1 tertinggi (epoch 17) |
| Pembagian data | Mengikuti folder `D:\proyek\dataset\sortify\{train,val,test}` |

Catatan: `cnn_lama.pt` adalah cadangan yang dibuat otomatis oleh `train_mobilenet.py` sebelum menimpa `cnn.pt`. Checkpoint-nya tidak punya field `arsitektur`, sehingga `api/main.py` akan memuatnya sebagai CNN kustom.

### 2.3 SVM — `models/svm/svm.pkl` (dilatih oleh `src/train_svm.py`)

| Aspek | Nilai |
|---|---|
| Pipeline | `StandardScaler` → `PCA(n_components=150, random_state=42)` → `SVC` |
| Fitur | Gambar di-resize 64 × 64 RGB, di-flatten (12.288 nilai), dibagi 255 |
| SVC | `kernel='rbf'`, `C=1` (dipilih dari grid `{1, 10, 100}` lewat val macro-F1), `gamma='scale'`, `class_weight='balanced'` |
| Probabilitas | Tidak aktif (`probability` tidak diset), jadi API mengembalikan `confidence`/`probabilitas` = `null` |
| Pembagian data | Folder `D:\proyek\dataset\sortify\{train,val,test}` |
| Isi file | `model`, `labels`, `ukuran` |

---

## 3. File di Folder `models/`

Ukuran dibaca dari disk saat verifikasi. SHA-256 lengkap ada di `model_verification.json`.

| File | Ukuran (byte) | Ukuran (MB) | Keterangan |
|---|---:|---:|---|
| `models/cnn/cnn.pt` | 9.124.614 | 8,70 | Bobot MobileNetV2 aktif |
| `models/cnn/cnn_lama.pt` | 384.805 | 0,37 | Bobot CNN kustom (cadangan) |
| `models/cnn/metrics.json` | 273 | < 0,01 | Metrik CNN kustom (dari `train_cnn.py`) |
| `models/cnn/classification_report.json` | 805 | < 0,01 | Laporan klasifikasi CNN kustom |
| `models/cnn/history.csv` | 1.246 | < 0,01 | Riwayat 20 epoch CNN kustom |
| `models/cnn/confusion.png` | 32.345 | 0,03 | Confusion matrix CNN kustom |
| `models/cnn/confusion_mobilenet.png` | 35.943 | 0,03 | Confusion matrix MobileNetV2 pada `sortify/test` (lihat catatan di bagian 5.3) |
| `models/cnn/curves.png` | 72.599 | 0,07 | Kurva loss CNN kustom |
| `models/svm/svm.pkl` | 9.476.765 | 9,04 | Pipeline SVM |
| `models/svm/metrics.json` | 269 | < 0,01 | Metrik SVM |
| `models/svm/classification_report.json` | 781 | < 0,01 | Laporan klasifikasi SVM |
| `models/svm/confusion.png` | 35.111 | 0,03 | Confusion matrix SVM |

`.gitignore` mengecualikan `*.pt` dan `*.pkl`, jadi bobot **tidak ikut Git** dan harus dibagikan lewat Drive/GitHub Release (sesuai komentar di `.gitignore`).

---

## 4. Alur Inferensi & Integrasi Gemini (`api/main.py`)

```
POST /klasifikasi (file, ?model=cnn|svm)
  1. Validasi model ∈ {cnn, svm}                      → 400 jika lain
  2. Baca maks. 5 MB + 1 byte                         → 413 jika > 5 MB
  3. Image.open → ImageOps.exif_transpose → convert("RGB")
                                                      → 400 jika bukan gambar
  4a. cnn: transform sesuai checkpoint → softmax → kategori, confidence, probabilitas per kelas
  4b. svm: resize ke ukuran svm_ckpt → flatten /255 → predict → kategori (confidence = null)
  5. susun_penjelasan(kategori) → teks + sumber ("gemini" | "katalog")
  6. JSON: kategori, confidence, probabilitas, model, perlu_dicek, penjelasan, sumber_penjelasan
```

- `perlu_dicek = confidence is not None and confidence < 0.6` (`AMBANG_YAKIN = 0.6`).
- Saat startup, `api/main.py` memuat `cnn.pt` (memilih MobileNetV2 bila `ckpt["arsitektur"] == "mobilenet_v2"`, selain itu CNN kustom) dan `svm.pkl`, lalu mengirim ke `cuda` bila tersedia.
- Endpoint lain: `GET /kesehatan` (`status`, `device`, `gemini_aktif`) dan `GET /katalog` (isi `katalog.json`).
- CORS diizinkan untuk `http://localhost:5173` dan `http://127.0.0.1:5173`.

### Integrasi Gemini

| Aspek | Nilai |
|---|---|
| Library | `google.genai` |
| Model | env `GEMINI_MODEL`, default `gemini-3.5-flash` |
| API key | env `GEMINI_API_KEY` (dibaca dari `.env`; nilai tidak dicantumkan di laporan ini) |
| Temperature | 0.3 |
| System instruction | Asisten edukasi pemilahan sampah, bahasa Indonesia, ramah, 3–4 kalimat, hanya memakai MATERI, tidak boleh mengarang |
| Prompt | "Sampah pada foto ... diklasifikasikan sebagai '{nama}'. Jelaskan ... cara memilahnya." + MATERI = entri katalog kategori tersebut dalam JSON |
| Fallback | Teks katalog bila API key kosong, terjadi exception, atau `resp.text` kosong; `sumber_penjelasan` = `"katalog"` |

---

## 5. Ringkasan Evaluasi

### 5.1 Yang tersimpan di repo (`models/`)

Kedua file ini milik **CNN kustom** dan **SVM**, bukan MobileNetV2.

| Metrik (test set, n=405, 135 per kelas) | CNN kustom (`models/cnn/metrics.json`) | SVM (`models/svm/metrics.json`) |
|---|---:|---:|
| Test accuracy | 0,8222 | 0,7457 |
| Test macro-F1 | 0,8216 | 0,7465 |
| Val macro-F1 | 0,8187 (epoch 17) | 0,7328 (`C=1`) |
| Waktu inferensi kasar per gambar | 38,843 ms | 0,172 ms |

Per kelas (dari `classification_report.json`):

| Kelas | CNN kustom P / R / F1 | SVM P / R / F1 |
|---|---|---|
| anorganik | 0,7969 / 0,7556 / 0,7757 | 0,8000 / 0,7407 / 0,7692 |
| kertas | 0,8043 / 0,8222 / 0,8132 | 0,6759 / 0,7259 / 0,7000 |
| organik | 0,8633 / 0,8889 / 0,8759 | 0,7704 / 0,7704 / 0,7704 |

Confusion matrix CNN kustom dan SVM hanya tersedia sebagai gambar (`confusion.png`), tidak sebagai angka di file JSON/CSV.

### 5.2 MobileNetV2 (model aktif) — evaluasi bersih pada split test 80/10/10

Dijalankan 2026-11-26 dengan `src/evaluate.py` (`.\venv\Scripts\python.exe src\evaluate.py`) pada `models/cnn/cnn.pt`. Hasil mentah ada di [`evaluasi_mobilenet_clean.json`](evaluasi_mobilenet_clean.json).

**Cara split direproduksi.** `src/evaluate.py` memanggil `kumpulkan_data()` dari `src/train_mobilenet.py` setelah `random.seed(42)`, jadi pembagian file identik dengan kode training. Dataset: `D:\proyek\dataset\{anorganik,kertas,organik}`, rasio 80/10/10 per kelas.

| Split | anorganik | kertas | organik | Total |
|---|---:|---:|---:|---:|
| train | 2.916 | 1.552 | 788 | 5.256 |
| val | 364 | 194 | 98 | 656 |
| **test** | **365** | **195** | **99** | **659** |

**Mengapa split ini dianggap bersih (tanpa kebocoran test):**
- Test tidak dipakai untuk training maupun pemilihan model. `train_mobilenet.py` memilih model dari split val.
- Split deterministik: dua kali panggilan berturut-turut menghasilkan daftar file identik, dan tidak ada path yang sama antara test dan train/val.
- Akurasi hasil reproduksi (97,42%) **sama** dengan angka di `README.md`.
- File dataset terakhir diubah 16 November 2026, lebih lama dari `train_mobilenet.py` (19 November 2026 23:28) dan `cnn.pt` (20 November 2026 00:38). Dataset tidak berubah sejak training.

**Batasan yang jujur:**
- Tidak ada bukti kriptografis bahwa `cnn.pt` dilatih pada daftar file yang persis sama. Kesimpulan bersih ini didukung oleh empat bukti di atas, bukan dibuktikan mutlak. Urutan `rglob` bergantung pada filesystem, dan split akan berubah bila isi dataset diubah.
- **5 dari 659 gambar test (0,76%) identik isinya (SHA-256) dengan gambar di train/val.** Itu duplikat di dalam dataset itu sendiri. Dampaknya pada akurasi tidak dihitung terpisah, tetapi kecil.

**Metrik (test n = 659):**

| Metrik | Nilai |
|---|---:|
| Test accuracy | **0,9742** |
| Test macro-F1 | **0,9708** |
| Precision macro / Recall macro | 0,9693 / 0,9723 |

**Classification report per kelas:**

| Kelas | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| anorganik | 0,9835 | 0,9781 | 0,9808 | 365 |
| kertas | 0,9643 | 0,9692 | 0,9668 | 195 |
| organik | 0,9600 | 0,9697 | 0,9648 | 99 |
| macro avg | 0,9693 | 0,9723 | 0,9708 | 659 |
| weighted avg | 0,9743 | 0,9742 | 0,9742 | 659 |

**Confusion matrix** (baris = aktual, kolom = prediksi). Gambar: [`confusion_mobilenet_clean.png`](confusion_mobilenet_clean.png).

| Aktual \ Prediksi | anorganik | kertas | organik |
|---|---:|---:|---:|
| anorganik | 357 | 5 | 3 |
| kertas | 5 | 189 | 1 |
| organik | 1 | 2 | 96 |

**Waktu inferensi** (perangkat lokal, batch = 1, warm-up 10×):

| Pengukuran | Rata-rata | Median | P95 |
|---|---:|---:|---:|
| Forward saja, GPU (NVIDIA GeForce RTX 3050 Laptop, n = 659) | **10,998 ms** | 10,127 ms | 15,939 ms |
| Forward saja, CPU (8 thread torch, n = 200 gambar pertama) | **21,541 ms** | 20,270 ms | 26,719 ms |
| Praproses (buka file + EXIF + RGB + Resize 256 / CenterCrop 224 / Normalize), CPU | 13,088 ms | — | — |
| Ujung ke ujung GPU (praproses + forward) | 24,086 ms | — | — |

Angka ini hanya berlaku untuk perangkat lokal tersebut. Waktu inferensi CNN kustom (38,843 ms) dan SVM (0,172 ms) di `metrics.json` diukur dengan cara berbeda pada sesi lain, jadi tidak boleh dibandingkan langsung.

### 5.3 Perbandingan dengan SVM dan skenario yang tidak dipakai (sesi 2026-11-25)

Bagian ini berasal dari evaluasi ulang sesi sebelumnya (skrip sementara, tidak ada di repo). Angka MobileNetV2 baris pertama kini bisa direproduksi lewat `src/evaluate.py`.

| Skenario | n | MobileNetV2 acc / macro-F1 | SVM acc / macro-F1 |
|---|---:|---:|---:|
| Split test 80/10/10 (`train_mobilenet.py`) | 659 | 0,9742 / 0,9708 | 0,7587 / 0,7507 |
| Bagian split di atas yang tidak ada di `sortify/train` & `sortify/val` | 430 | 0,9791 / 0,9643 | 0,7140 / 0,6284 |
| `sortify/test` (split 70/15/15) | 405 | 0,9951 / 0,9951 | — |

Peringatan interpretasi:
- **`sortify/test` bocor untuk MobileNetV2**: 365 dari 405 gambarnya (dicocokkan berdasarkan nama file) ada di data train/val split 80/10/10. Jangan dipakai sebagai hasil uji. `models/cnn/confusion_mobilenet.png` dibuat dari skenario ini, jadi **jangan dipakai**. Gunakan `reports/confusion_mobilenet_clean.png`.
- SVM dilatih pada split 70/15/15 (`sortify/`), sehingga 229 dari 659 gambar test 80/10/10 pernah dilihat SVM. Baris 430 adalah perbandingan MobileNetV2 vs SVM yang paling adil.
- Dua pendekatan split berbeda: `split_dataset.py` memakai 70/15/15 (SVM dan CNN kustom), sedangkan `train_mobilenet.py` memakai 80/10/10 dari folder mentah.
- Kelas di folder mentah tidak seimbang (3.645 / 1.941 / 985), berbeda dengan `split_dataset.py` yang membatasi 900 per kelas.

---

## 6. Hasil Verifikasi Pemuatan Model

Ringkasan dari [`model_verification.json`](model_verification.json) (Python 3.11.0, torch 2.6.0+cu124, torchvision 0.21.0+cu124, scikit-learn 1.9.1, numpy 2.4.6):

| Pemeriksaan | Hasil |
|---|---|
| `cnn.pt` dimuat sebagai MobileNetV2, forward pada tensor nol 1×3×224×224 → output (1, 3), softmax berjumlah 1 | PASS |
| `cnn_lama.pt` dimuat sebagai CNN kustom, forward 1×3×128×128 → output (1, 3) | PASS |
| `svm.pkl` dimuat, pipeline `StandardScaler → PCA(150) → SVC`, `predict` pada vektor nol berhasil | PASS |
| `katalog.json` memuat 3 kategori dengan 5 field lengkap | PASS |
| Label `cnn.pt`, `cnn_lama.pt`, `svm.pkl` cocok dengan kunci katalog | PASS |

Verifikasi ini hanya memastikan bobot dapat dimuat dan konsisten; **bukan** pengukuran akurasi.

Untuk mengulang:

```powershell
.\venv\Scripts\python.exe reports\verify_models.py
```

---

## 7. Temuan Konsistensi (untuk perhatian tim)

- **Jumlah kelas**: 3 kelas target hasil pengelompokan 8 sub-kelas (lihat bagian 0).
- **`src/evaluate.py`** sebelumnya kosong (0 byte). Sekarang berisi skrip evaluasi bersih MobileNetV2, sesuai deskripsi di `README.md`. Kalimat "Skrip evaluasi tambahan" di README tetap akurat.
- **`.env.example`** sebelumnya tidak ada. Sekarang tersedia (hanya `GEMINI_API_KEY` kosong dan `GEMINI_MODEL`, tanpa nilai dari `.env`).
- **`models/cnn/confusion_mobilenet.png`** dibuat dari `sortify/test` yang bocor. Jangan dipakai; pakai `reports/confusion_mobilenet_clean.png`.
- **`api/main.py`** mendaftarkan `CORSMiddleware` dua kali dan mengimpornya dua kali (tidak merusak, tetapi redundan). File ini tidak diubah.
- **Folder dataset** (`D:\proyek\dataset`) berada di luar repo, sehingga skrip training tidak bisa dijalankan dari repo saja.

---

## 8. Bagian yang Masih Belum Tersedia

Metrik, confusion matrix, dan waktu inferensi MobileNetV2 sudah terjawab di bagian 5.2 dari pengukuran lokal, dan model 8 kelas tidak diperlukan (lihat bagian 0). Yang tersisa:

| Item | Status |
|---|---|
| Log training MobileNetV2 per epoch (10 epoch: val accuracy per epoch) | `[ISI_DARI_HASIL_COLAB]` — `train_mobilenet.py` tidak menyimpan riwayat dan tidak bisa direproduksi tanpa melatih ulang (yang akan menimpa `cnn.pt`) |
| Pemetaan 8 sub-kelas Kaggle ke 3 kelas target | `[ISI_DARI_TIM]` — tidak tertulis di repo; folder dataset lokal sudah berupa 3 folder hasil pengelompokan |
