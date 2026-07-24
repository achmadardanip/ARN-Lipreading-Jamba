# Contributing to ARN-Lipreading-Jamba

Terima kasih telah mempertimbangkan kontribusi untuk ARN-Lipreading-Jamba. Proyek ini merupakan prototipe riset untuk visual speech recognition Bahasa Indonesia dan masih membutuhkan perbaikan pada data, evaluasi, dokumentasi, serta reproducibility.

## Sebelum berkontribusi

1. Baca `README.md`, terutama bagian status proyek, keterbatasan, atribusi, dan roadmap.
2. Jangan mengunggah dataset, video wajah, checkpoint, atau data pribadi tanpa hak distribusi dan persetujuan yang jelas.
3. Jangan mengklaim peningkatan performa hanya dari satu eksperimen. Sertakan konfigurasi, seed, split data, dan metrik yang dapat diverifikasi.
4. Pertahankan atribusi terhadap proyek awal `Megiyanto377/ARN-Lipreading` dan dependency pihak ketiga.

## Jenis kontribusi

Kontribusi yang diterima antara lain:

- perbaikan bug pada preprocessing, training, evaluasi, dan inferensi;
- unit test dan continuous integration;
- dokumentasi instalasi dan reproducibility;
- konfigurasi eksperimen dan ablation study;
- optimasi penggunaan GPU dan memori;
- evaluasi speaker-independent;
- model card dan dataset card;
- validasi data, deteksi duplikasi, dan pemeriksaan kualitas crop bibir.

## Alur kontribusi

1. Fork repositori.
2. Buat branch yang deskriptif:

```bash
git checkout -b fix/nama-perbaikan
```

3. Buat perubahan kecil dan terfokus.
4. Jalankan pemeriksaan yang relevan secara lokal.
5. Commit dengan pesan yang jelas:

```bash
git commit -m "fix: handle invalid video samples"
```

6. Push branch dan buka pull request.

## Isi pull request

Pull request sebaiknya menjelaskan:

- masalah yang diselesaikan;
- perubahan teknis yang dilakukan;
- cara menguji perubahan;
- dampak terhadap hasil eksperimen;
- keterbatasan yang masih ada;
- asal dataset, checkpoint, atau kode tambahan apabila digunakan.

Untuk perubahan model atau training, sertakan bila memungkinkan:

- versi dependency;
- jenis GPU;
- random seed;
- jumlah sampel dan kelas;
- metode pembagian train/validation/test;
- accuracy, macro-F1, dan per-class metrics;
- perbandingan dengan baseline yang setara.

## Pedoman kode

- Gunakan nama variabel yang jelas.
- Hindari menyimpan path lokal, credential, atau secret dalam kode.
- Jangan commit dataset, video, checkpoint, output eksperimen besar, atau virtual environment.
- Tambahkan komentar hanya ketika membantu menjelaskan keputusan teknis.
- Pertahankan perubahan agar kompatibel dengan Python 3.10+ apabila memungkinkan.

## Etika dan privasi data

Video wajah dan gerakan bibir merupakan data biometrik yang sensitif. Kontributor wajib memastikan:

- subjek memberikan persetujuan yang sesuai;
- tujuan penggunaan data dijelaskan;
- hak distribusi data tersedia;
- identitas dan metadata pribadi dilindungi;
- data dapat dihapus ketika persetujuan ditarik, apabila berlaku;
- evaluasi tidak digunakan untuk klaim medis, forensik, atau pengawasan tanpa validasi dan tata kelola yang memadai.

## Pelaporan masalah keamanan

Jangan memasukkan credential, token, data pribadi, atau detail eksploitasi sensitif ke issue publik. Hubungi maintainer secara privat terlebih dahulu apabila masalah dapat membahayakan pengguna atau pemilik data.

## Lisensi

Dengan mengirim kontribusi, Anda menyetujui bahwa kontribusi tersebut dapat didistribusikan di bawah MIT License yang digunakan repositori ini. Kontribusi tidak boleh menghapus atribusi dan kewajiban lisensi dari kode pihak ketiga atau basis kode awal.
