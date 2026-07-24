# ARN-Lipreading-Jamba

Eksperimen *word-level visual speech recognition* untuk Bahasa Indonesia menggunakan arsitektur hybrid yang menggabungkan **CNN/ResNet dengan attention**, **Bi-GRU**, serta blok **Mamba dan Transformer bergaya Jamba**.

Repositori ini merupakan pengembangan eksperimental dari proyek awal [Megiyanto377/ARN-Lipreading](https://github.com/Megiyanto377/ARN-Lipreading). Kontribusi utama pada repositori ini mencakup integrasi backbone Jamba/Mamba, jalur paralel Bi-GRU, konfigurasi Mixture-of-Experts, pipeline training dan evaluasi berbasis Modal, serta inferensi video tunggal.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Research Prototype](https://img.shields.io/badge/status-research%20prototype-orange.svg)](#status-proyek)

## Ringkasan

ARN-Lipreading-Jamba ditujukan sebagai fondasi riset terbuka untuk pengenalan kata Bahasa Indonesia dari gerakan bibir. Proyek ini berfokus pada skenario bahasa sumber daya rendah, ketika dataset, model pralatih, dan benchmark publik masih terbatas.

Pipeline utamanya terdiri dari:

1. ekstraksi fitur visual menggunakan `VideoCNN` berbasis ResNet dan attention;
2. pemodelan temporal melalui dua jalur paralel:
   - backbone Mamba/Transformer bergaya Jamba;
   - Bi-GRU tiga lapis dan bidirectional;
3. penggabungan representasi kedua jalur;
4. klasifikasi kata pada tingkat video.

Repositori juga menyediakan utilitas persiapan dataset, training, evaluasi, dan inferensi satu video, termasuk eksekusi menggunakan GPU melalui Modal.

## Status proyek

> **Research prototype — belum siap untuk penggunaan produksi.**

Baseline publik saat ini dilatih hanya menggunakan **76 sampel**, sehingga hasilnya belum dapat dianggap sebagai ukuran performa generalisasi yang kuat.

| Metrik | Hasil awal |
|---|---:|
| Accuracy | sekitar 29,7% |
| F1 score | sekitar 16,3% |
| Parameter | sekitar 72,12 juta |
| FLOPs | sekitar 34,38 GFLOPs |

Hasil tersebut dicantumkan secara transparan sebagai baseline awal. Prioritas utama proyek adalah menambah data, memperbaiki protokol evaluasi, dan menjalankan eksperimen yang dapat direproduksi.

## Fitur utama

- Arsitektur hybrid CNN, Mamba/Transformer, dan Bi-GRU.
- Konfigurasi Jamba dengan 32 lapisan dan rasio Mamba terhadap Transformer sebesar 7:1.
- Konfigurasi Mixture-of-Experts dengan 16 expert dan 2 expert aktif per token.
- Pipeline dataset Bahasa Indonesia berbasis IDLRW.
- Training dan evaluasi menggunakan Modal Volume.
- Inferensi video tunggal dengan checkpoint hasil training.
- Struktur kode modular untuk model, dataset, transformasi, training, dan inferensi.

## Arsitektur singkat

```text
Video frames
    │
    ▼
VideoCNN / ResNet + attention
    │
    ├───────────────► ARN-Jamba backbone
    │                  Mamba + Transformer/MoE
    │
    └───────────────► 3-layer bidirectional GRU
                       │
                       ▼
             Temporal mean pooling
                       │
                       ▼
               Feature concatenation
                       │
                       ▼
                  Word classifier
```

## Struktur repositori

```text
.
├── model/
│   ├── model.py              # ARN-Jamba, Mamba/Transformer, Bi-GRU, classifier
│   └── video_cnn.py          # ekstraksi fitur visual
├── utils/
│   ├── dataset_idlrw.py      # loader dataset IDLRW
│   └── cvtransforms.py       # transformasi video
├── scripts/
│   └── prepare_idev1.py      # persiapan data / LIRA-Gen workflow
├── main_visual.py            # training dan evaluasi
├── inference.py              # inferensi satu video
├── run_modal.py              # training dan testing di Modal
├── run_inference.py          # inferensi di Modal
├── label_sorted.txt          # daftar label kelas
├── requirements.txt
└── LICENSE
```

## Instalasi lokal

### 1. Clone repositori

```bash
git clone https://github.com/achmadardanip/ARN-Lipreading-Jamba.git
cd ARN-Lipreading-Jamba
```

### 2. Buat virtual environment

```bash
python -m venv .venv
```

Aktifkan environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependency

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Beberapa dependency Mamba menggunakan kernel CUDA khusus. Untuk eksekusi tanpa GPU CUDA yang kompatibel, penyesuaian dependency atau implementasi fallback mungkin diperlukan.

## Dataset

Proyek menggunakan dataset IDLRW dalam format `.pkl`. Dataset tidak disimpan langsung di GitHub karena ukuran file dan pertimbangan distribusi data.

Dataset dapat diperoleh dari tautan yang dicantumkan oleh pengelola proyek:

- [IDLRW dalam format Pickle](https://drive.google.com/file/d/1A7T4u-la6Ey2gggY6ErSeVnsvi1PdwnT/view?usp=sharing)

Struktur direktori yang diharapkan:

```text
data/
└── idev1_roi_80_116_175_211_npy_gray_pkl_jpeg/
    ├── ada/
    │   ├── train/
    │   └── test/
    ├── dan/
    │   ├── train/
    │   └── test/
    └── ...
```

Sebelum menggunakan atau mendistribusikan dataset, pastikan Anda memiliki hak penggunaan yang sesuai dan mematuhi ketentuan privasi, persetujuan subjek, serta lisensi sumber data.

## Menjalankan training di Modal

Repositori saat ini menggunakan `modal.Volume` dengan nama:

```text
arn-lipreading-volume
```

Dataset diharapkan tersedia pada:

```text
/data_vol/data/idev1_roi_80_116_175_211_npy_gray_pkl_jpeg
```

### 1. Instal dan konfigurasi Modal

```bash
pip install modal
modal setup
```

### 2. Unggah dataset ke Modal Volume

Sesuaikan path lokal berikut:

```bash
modal volume put arn-lipreading-volume \
  /path/local/idev1_roi_80_116_175_211_npy_gray_pkl_jpeg \
  /data/idev1_roi_80_116_175_211_npy_gray_pkl_jpeg
```

### 3. Training

```bash
modal run run_modal.py train
```

Checkpoint disimpan ke direktori `outputs` di dalam Modal Volume.

### 4. Evaluasi

```bash
modal run run_modal.py test \
  --weights jamba_lipreading_model_best_acc_0.2973.pt
```

## Inferensi video tunggal

```bash
modal run run_inference.py \
  video_tes.mp4 \
  --weights jamba_lipreading_model_best_acc_0.2973.pt
```

Video lokal akan dibaca sebagai data biner, dikirim ke fungsi Modal, lalu diproses menggunakan checkpoint di direktori `outputs` pada Modal Volume.

## Keterbatasan

- Baseline masih menggunakan jumlah data yang sangat kecil.
- Belum tersedia evaluasi lintas pembicara yang terdokumentasi secara lengkap.
- Belum tersedia confidence interval atau pengulangan eksperimen dengan beberapa random seed.
- Checkpoint pralatih belum didistribusikan melalui release resmi.
- Pipeline masih bergantung pada dependency CUDA dan Modal tertentu.
- Nama `TransformerMoELayer` mengikuti konfigurasi Jamba, tetapi implementasi aktual perlu terus diaudit agar perilaku routing expert dan penggunaan MoE terdokumentasi dengan tepat.
- Proyek belum ditujukan untuk aplikasi medis, forensik, pengawasan, atau pengambilan keputusan berisiko tinggi.

## Roadmap

- [ ] Memperluas jumlah pembicara dan sampel untuk setiap kelas.
- [ ] Menetapkan split train/validation/test yang speaker-independent.
- [ ] Menambahkan seed tetap dan konfigurasi eksperimen.
- [ ] Menyediakan confusion matrix, per-class F1, dan error analysis.
- [ ] Menambahkan ablation study untuk CNN, Bi-GRU, Mamba, Transformer, dan MoE.
- [ ] Menambahkan validasi dataset, deteksi duplikasi, dan pemeriksaan kualitas crop bibir.
- [ ] Menambahkan unit test dan continuous integration.
- [ ] Menerbitkan model card dan dataset card.
- [ ] Menyediakan checkpoint dan release yang dapat direproduksi.

## Kontribusi

Kontribusi dalam bentuk issue, dokumentasi, eksperimen, perbaikan bug, dan pull request dipersilakan. Baca [CONTRIBUTING.md](CONTRIBUTING.md) sebelum mengirim perubahan.

Area kontribusi yang paling dibutuhkan:

- reproducibility dan experiment tracking;
- evaluasi speaker-independent;
- pengumpulan dan validasi dataset yang etis;
- optimasi model untuk GPU dengan memori terbatas;
- dokumentasi Bahasa Indonesia dan Bahasa Inggris;
- test otomatis untuk preprocessing dan inferensi.

## Acknowledgements dan atribusi

Proyek ini dikembangkan dari basis kode [Megiyanto377/ARN-Lipreading](https://github.com/Megiyanto377/ARN-Lipreading), yang menyediakan implementasi awal ARN-Lipreading dan pipeline visual speech recognition Bahasa Indonesia.

Pengembangan pada repositori ini dilakukan oleh **Achmad Ardani Prasha (`@achmadardanip`)**, terutama untuk eksperimen integrasi Jamba/Mamba, jalur paralel Bi-GRU, konfigurasi MoE, eksekusi Modal, dan inferensi video tunggal.

Penggunaan ulang kode pihak ketiga tetap tunduk pada lisensi masing-masing dependency dan sumber asalnya.

## Referensi

```bibtex
@article{lieber2024jamba,
  title   = {Jamba: A Hybrid Transformer-Mamba Language Model},
  author  = {Lieber, Opher and others},
  journal = {arXiv preprint arXiv:2403.19887},
  year    = {2024}
}
```

```bibtex
@article{rahmatullah2025recognizing,
  title     = {Recognizing Indonesian words based on visual cues of lip movement using deep learning},
  author    = {Rahmatullah, Griffani Megiyanto and Ruan, Shanq-Jang and Li, Lieber Po-Hung},
  journal   = {Measurement},
  volume    = {250},
  pages     = {116968},
  year      = {2025},
  publisher = {Elsevier}
}
```

## Lisensi

Repositori ini didistribusikan menggunakan **MIT License**. Lihat file [LICENSE](LICENSE).

File lisensi mempertahankan atribusi hak cipta dari basis kode awal. Perubahan atau kontribusi baru tidak menghapus kewajiban atribusi terhadap pemilik kode asli.
