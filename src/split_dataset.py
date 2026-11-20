import random, shutil
from pathlib import Path

SRC = Path(r"D:\proyek\dataset")            # folder yang berisi anorganik, kertas, organik
DST = Path(r"D:\proyek\dataset\sortify")    # folder hasil, dibuat otomatis
KELAS = ["organik", "anorganik", "kertas"]
MAKS_PER_KELAS = 900
RASIO = (0.7, 0.15, 0.15)
EKSTENSI = {".jpg", ".jpeg", ".png"}

random.seed(42)

for kelas in KELAS:
    files = [f for f in (SRC / kelas).iterdir() if f.suffix.lower() in EKSTENSI]
    random.shuffle(files)
    files = files[:MAKS_PER_KELAS]

    n = len(files)
    a = int(n * RASIO[0])
    b = a + int(n * RASIO[1])
    bagian = {"train": files[:a], "val": files[a:b], "test": files[b:]}

    for nama, daftar in bagian.items():
        out = DST / nama / kelas
        out.mkdir(parents=True, exist_ok=True)
        for f in daftar:
            shutil.copy(f, out / f.name)

    print(kelas, n, {k: len(v) for k, v in bagian.items()})