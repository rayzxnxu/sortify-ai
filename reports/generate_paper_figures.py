"""
Script Reproduksi Gambar Artikel Jurnal IJ-AI — Proyek Sortify
==============================================================
Menghasilkan 3 gambar beresolusi tinggi (300 DPI) berbahasa Inggris secara
deterministik langsung dari log pengujian yang sudah ada (tanpa melatih ulang
atau menjalankan eksperimen baru):

  1. fig1_uncertainty_workflow.png : Diagram alur inferensi, ambang keyakinan
                                     (tau = 0.60), grounded LLM + fallback,
                                     kurator HITL, dan trust boundary ERC-1155.
  2. fig2_confusion_matrix_en.png  : Confusion matrix MobileNetV2 (split bersih
                                     80/10/10, n = 659) dibaca langsung dari
                                     evaluasi_mobilenet_clean.json.
  3. fig3_fair_comparison.png      : Grafik perbandingan adil pada sampel uji
                                     identik — Cohort A (n = 430, MobileNetV2
                                     vs SVM) & Cohort B (n = 405, Custom CNN
                                     vs SVM).

Cara menjalankan (dari root repo sortify-ai atau folder reports/):
    python generate_paper_figures.py
    python generate_paper_figures.py --out-dir reports/paper_figures
"""

import argparse
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def find_file(candidates):
    for p in candidates:
        path = Path(p)
        if path.is_file():
            return path
    return None


def load_clean_eval():
    """Membaca confusion matrix asli dari evaluasi_mobilenet_clean.json."""
    path = find_file([
        "reports/evaluasi_mobilenet_clean.json",
        "evaluasi_mobilenet_clean.json",
        "../reports/evaluasi_mobilenet_clean.json",
    ])
    if path is None:
        raise FileNotFoundError(
            "File evaluasi_mobilenet_clean.json tidak ditemukan. "
            "Letakkan skrip ini di root repo sortify-ai atau folder reports/."
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[OK] Memuat evaluasi bersih dari: {path}")
    return data


def load_cohort_b_metrics():
    """
    Membaca metrik Cohort B (split seimbang 70/15/15, n = 405) dari
    models/cnn/metrics.json dan models/svm/metrics.json jika tersedia;
    jika dijalankan di luar repo, memakai nilai tercatat di model_report.md.
    """
    cnn_path = find_file(["models/cnn/metrics.json", "../models/cnn/metrics.json"])
    svm_path = find_file(["models/svm/metrics.json", "../models/svm/metrics.json"])

    if cnn_path and svm_path:
        with cnn_path.open("r", encoding="utf-8") as f:
            cnn_m = json.load(f)
        with svm_path.open("r", encoding="utf-8") as f:
            svm_m = json.load(f)
        # Mendukung variasi nama kunci JSON yang umum dipakai di train_cnn/train_svm
        cnn_acc = float(cnn_m.get("test_accuracy", cnn_m.get("accuracy", 0.8222))) * 100.0
        cnn_f1 = float(cnn_m.get("test_macro_f1", cnn_m.get("macro_f1", 0.8216))) * 100.0
        svm_acc = float(svm_m.get("test_accuracy", svm_m.get("accuracy", 0.7457))) * 100.0
        svm_f1 = float(svm_m.get("test_macro_f1", svm_m.get("macro_f1", 0.7465))) * 100.0
        print(f"[OK] Memuat metrik Cohort B dari: {cnn_path} & {svm_path}")
        return (cnn_acc, cnn_f1), (svm_acc, svm_f1)

    print("[INFO] File models/*/metrics.json tidak ditemukan; memakai angka resmi model_report.md (Bag. 5.1).")
    return (82.22, 82.16), (74.57, 74.65)


def generate_fig1_workflow(out_path: Path):
    """Figure 1: Arsitektur inferensi, penanganan prediksi ragu, dan trust boundary."""
    plt.rcParams["font.family"] = "DejaVu Serif"

    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=300)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#111111", fontsize=7.3):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.15
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h - 0.16, title,
            ha="center", va="top", fontsize=fontsize + 0.5,
            fontweight="bold", color=title_color
        )
        if body:
            ax.text(
                x + w / 2, y + (h - 0.28) / 2, body,
                ha="center", va="center", fontsize=fontsize,
                color="#222222", linespacing=1.28
            )

    # Zona Off-Chain AI
    z1 = patches.FancyBboxPatch(
        (0.12, 0.22), 5.75, 4.42,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#F4F8FB", edgecolor="#4A7FA7", linewidth=1.0, linestyle="--"
    )
    ax.add_patch(z1)
    ax.text(
        0.28, 4.46, "Off-Chain AI Inference & Uncertainty-Handling Zone (FastAPI)",
        fontsize=8.2, fontweight="bold", color="#24527A", va="center"
    )

    # Garis Trust Boundary
    ax.plot([7.88, 7.88], [0.20, 4.68], color="#B83227", linewidth=1.8, linestyle=":")
    ax.text(
        7.88, 4.74, "Trust Boundary\n(MetaMask Signature)",
        ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#B83227"
    )

    # Zona Human-in-the-Loop
    z2 = patches.FancyBboxPatch(
        (6.06, 0.22), 1.65, 4.42,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#FEF9EE", edgecolor="#C98A1C", linewidth=1.0, linestyle="--"
    )
    ax.add_patch(z2)
    ax.text(
        6.885, 4.42, "Human-in-the-Loop\nReview (Web UI)",
        ha="center", fontsize=7.8, fontweight="bold", color="#8C5C08", va="center"
    )

    # Zona Verifikasi Terpisah (On-Chain & IPFS)
    z3 = patches.FancyBboxPatch(
        (8.06, 0.22), 2.02, 4.42,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#F3FAF5", edgecolor="#2E7D4F", linewidth=1.0, linestyle="--"
    )
    ax.add_patch(z3)
    ax.text(
        9.07, 4.42, "Separated Verification\n(ERC-1155 & IPFS)",
        ha="center", fontsize=7.8, fontweight="bold", color="#1D5B37", va="center"
    )

    # Komponen Zona AI (baris atas)
    draw_box(
        0.30, 2.95, 1.52, 1.15, "1. Input Validation",
        "Image ≤ 5 MB\n(HTTP 400 / 413)\nEXIF Transpose\nRGB Conversion",
        "#FFFFFF", "#4A7FA7", "#1B4965", 7.0
    )
    draw_box(
        2.16, 2.95, 1.64, 1.15, "2. AI Classification",
        "MobileNetV2 (224²)\nSoftmax p̂ = max(p)\nor SVM (PCA-150)\n(p̂ = null)",
        "#FFFFFF", "#4A7FA7", "#1B4965", 7.0
    )
    draw_box(
        4.14, 2.95, 1.56, 1.15, "3. Confidence Gate",
        "Threshold τ = 0.60\np̂ < 0.60 →\nperlu_dicek = true\n(Review Warning)",
        "#FFF4E5", "#D97706", "#92400E", 7.0
    )

    # Komponen Zona AI (baris bawah: LLM + Fallback)
    draw_box(
        0.30, 0.45, 2.40, 1.45, "4a. Grounded LLM Guidance",
        "Google Gemini (temp = 0.3)\nConstrained strictly to curated\napi/katalog.json (3–4 sentences)\nSource tag: 'gemini'",
        "#FFFFFF", "#4A7FA7", "#1B4965", 7.0
    )
    draw_box(
        3.22, 0.45, 2.48, 1.45, "4b. Deterministic Fallback",
        "Triggered on missing API key,\nquota/network error, or empty text\nDirect api/katalog.json output\nSource tag: 'katalog'",
        "#EEF2F7", "#5C6F82", "#334155", 7.0
    )

    # Komponen HITL
    draw_box(
        6.20, 1.05, 1.37, 2.75, "5. Curator Audit",
        "Inspect photo,\npredicted label,\nconfidence, flag,\n& guidance text.\n\nAccept AI label\nOR manually\noverride ID\n(#1, #2, or #3)\n+ MetaMask sign",
        "#FFFFFF", "#C98A1C", "#8C5C08", 6.9
    )

    # Komponen Blockchain & IPFS
    draw_box(
        8.21, 2.55, 1.72, 1.48, "6. ERC-1155 Contract",
        "SortifyCards (Sepolia)\nonlyCurator check\nWrite-once quota ≤100\nCEI reentrancy guard\nmintCard(finalID)",
        "#FFFFFF", "#2E7D4F", "#1D5B37", 6.9
    )
    draw_box(
        8.21, 0.45, 1.72, 1.48, "7. Pinata IPFS & UI",
        "Persistent JSON &\nimage CIDs (#1–#3)\nGallery balanceOf &\nSepolia tx history",
        "#FFFFFF", "#2E7D4F", "#1D5B37", 6.9
    )

    # Panah penghubung
    akw = dict(arrowstyle="->", color="#334155", lw=1.15, mutation_scale=11)
    ax.annotate("", xy=(2.11, 3.52), xytext=(1.87, 3.52), arrowprops=akw)
    ax.annotate("", xy=(4.09, 3.52), xytext=(3.85, 3.52), arrowprops=akw)
    ax.annotate("", xy=(6.15, 3.30), xytext=(5.75, 3.30), arrowprops=akw)

    # Jalur ortogonal ke LLM
    ax.plot([4.92, 4.92, 1.50], [2.90, 2.42, 2.42], color="#4A7FA7", lw=1.15)
    ax.annotate(
        "", xy=(1.50, 1.95), xytext=(1.50, 2.43),
        arrowprops=dict(arrowstyle="->", color="#4A7FA7", lw=1.15, mutation_scale=11)
    )
    ax.text(
        3.21, 2.49, "Predicted label + catalog entry",
        ha="center", va="bottom", fontsize=6.8, color="#24527A", style="italic"
    )

    # Jalur Fallback saat Gemini gagal
    ax.annotate(
        "", xy=(3.17, 1.18), xytext=(2.75, 1.18),
        arrowprops=dict(arrowstyle="->", color="#B83227", lw=1.1, linestyle="--", mutation_scale=10)
    )
    ax.text(2.96, 1.30, "Fail", ha="center", fontsize=6.8, color="#B83227", fontweight="bold")

    # Jalur output edukasi ke Kurator
    ax.plot([1.50, 1.50, 5.95, 5.95], [0.40, 0.30, 0.30, 1.55], color="#4A7FA7", lw=1.05)
    ax.plot([4.46, 4.46], [0.40, 0.30], color="#4A7FA7", lw=1.05)
    ax.annotate(
        "", xy=(6.15, 1.55), xytext=(5.94, 1.55),
        arrowprops=dict(arrowstyle="->", color="#4A7FA7", lw=1.05, mutation_scale=10)
    )

    # Jalur melintasi Trust Boundary ke Kontrak & IPFS
    ax.annotate(
        "", xy=(8.16, 3.25), xytext=(7.62, 3.25),
        arrowprops=dict(arrowstyle="->", color="#B83227", lw=1.35, mutation_scale=12)
    )
    ax.annotate("", xy=(9.07, 1.98), xytext=(9.07, 2.50), arrowprops=akw)

    plt.tight_layout(pad=0.25)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[SAVED] {out_path}")


def generate_fig2_confusion_matrix(eval_data: dict, out_path: Path):
    """Figure 2: Confusion matrix MobileNetV2 (n = 659) dari evaluasi_mobilenet_clean.json."""
    plt.rcParams["font.family"] = "DejaVu Serif"

    cm = np.array(eval_data["confusion_matrix"]["nilai"], dtype=int)
    n_total = int(cm.sum())
    row_sums = cm.sum(axis=1, keepdims=True)

    # Pemetaan label Indonesia di JSON -> label Inggris standar jurnal
    label_map = {
        "anorganik": "Inorganic",
        "kertas": "Paper",
        "organik": "Organic",
    }
    raw_labels = eval_data["confusion_matrix"]["urutan_label"]
    labels_short = [label_map.get(lbl, lbl) for lbl in raw_labels]
    labels_with_n = [f"{name}\n(n={int(row_sums[i, 0])})" for i, name in enumerate(labels_short)]

    fig, ax = plt.subplots(figsize=(5.2, 4.3), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sample Count", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xticks(np.arange(len(labels_short)))
    ax.set_yticks(np.arange(len(labels_with_n)))
    ax.set_xticklabels(labels_short, fontsize=9.5)
    ax.set_yticklabels(labels_with_n, fontsize=9.5)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel("Actual Label", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(
        f"MobileNetV2 Confusion Matrix (Clean 80/10/10 Split, n = {n_total})",
        fontsize=9.8, fontweight="bold", pad=10
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = 100.0 * cm[i, j] / row_sums[i, 0]
            color = "white" if cm[i, j] > thresh else "#111111"
            ax.text(
                j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center", va="center", color=color, fontsize=9.5,
                fontweight="bold" if i == j else "normal"
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[SAVED] {out_path}")


def generate_fig3_fair_comparison(cohort_b_cnn, cohort_b_svm, out_path: Path):
    """
    Figure 3: Grafik perbandingan adil pada dua kohort uji identik:
      - Cohort A (n = 430): MobileNetV2 vs SVM (angka resmi model_report.md Bag. 5.3)
      - Cohort B (n = 405): Custom CNN vs SVM (split 70/15/15, 135 citra/kelas)
    """
    plt.rcParams["font.family"] = "DejaVu Serif"

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), dpi=300, sharey=True)
    x = np.arange(2)
    w = 0.34

    # Cohort A (n = 430) — bersumber dari reports/model_report.md Bagian 5.3
    models_a = ["MobileNetV2\n(Production)", "SVM\n(PCA-150, C=1)"]
    acc_a = [97.91, 71.40]
    f1_a = [96.43, 62.84]

    b1 = axes[0].bar(x - w / 2, acc_a, w, label="Accuracy (%)", color="#24527A", edgecolor="#1A3A56", linewidth=0.7)
    b2 = axes[0].bar(x + w / 2, f1_a, w, label="Macro-F1 (%)", color="#68A4C4", edgecolor="#3E718C", linewidth=0.7)
    axes[0].set_title(
        "(a) Fair Shared Test Subset (n = 430)\nZero Train/Val Overlap for Both Models",
        fontsize=9.2, fontweight="bold", pad=8
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_a, fontsize=9)
    axes[0].set_ylabel("Score (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_ylim(0, 112)
    axes[0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0].set_axisbelow(True)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold"
            )

    # Cohort B (n = 405) — bersumber dari models/cnn/metrics.json & models/svm/metrics.json
    models_b = ["Custom CNN\n(Baseline, 128²)", "SVM\n(PCA-150, C=1)"]
    acc_b = [cohort_b_cnn[0], cohort_b_svm[0]]
    f1_b = [cohort_b_cnn[1], cohort_b_svm[1]]

    b3 = axes[1].bar(x - w / 2, acc_b, w, label="Accuracy (%)", color="#2E7D4F", edgecolor="#1D5B37", linewidth=0.7)
    b4 = axes[1].bar(x + w / 2, f1_b, w, label="Macro-F1 (%)", color="#82C09A", edgecolor="#4D8B66", linewidth=0.7)
    axes[1].set_title(
        "(b) Balanced Baseline Split (n = 405)\n70/15/15 Split (135 Images/Class)",
        fontsize=9.2, fontweight="bold", pad=8
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models_b, fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].set_axisbelow(True)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.2f}%",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold"
            )

    axes[0].legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")
    axes[1].legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

    plt.tight_layout(pad=1.0)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[SAVED] {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate IJ-AI manuscript figures for Sortify.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="reports/paper_figures",
        help="Folder tujuan penyimpanan gambar (default: reports/paper_figures)"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_data = load_clean_eval()
    cohort_b_cnn, cohort_b_svm = load_cohort_b_metrics()

    generate_fig1_workflow(out_dir / "fig1_uncertainty_workflow.png")
    generate_fig2_confusion_matrix(eval_data, out_dir / "fig2_confusion_matrix_en.png")
    generate_fig3_fair_comparison(cohort_b_cnn, cohort_b_svm, out_dir / "fig3_fair_comparison.png")
    print("\nSelesai! Seluruh 3 gambar artikel IJ-AI berhasil dibuat.")


if __name__ == "__main__":
    main()
