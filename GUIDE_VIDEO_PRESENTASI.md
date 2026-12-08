# GUIDE VIDEO PRESENTASI TUGAS BESAR UAS - INTELIGENSI BUATAN

## Spesifikasi Video
- **Durasi maksimal:** 15 menit
- **Platform:** YouTube
- **Format judul upload:** `PresentasiTubesAI–SemesterGanjil26/27-NamaKelompok`
- **Persyaratan:** Semua wajah anggota kelompok harus tampil dalam video
- **Upload ke:** e-learning (berikan link YouTube)

## Komponen yang Harus Dijelaskan

| No | Komponen | Waktu Estimasi | Deskripsi |
|----|----------|----------------|-----------|
| 1 | Pendahuluan | 2-3 menit | Latar belakang, tujuan, dan dataset yang digunakan |
| 2 | Landasan Teori | 3-4 menit | Penjelasan ANN, metode, dan skema eksperimen |
| 3 | Simulasi dan Hasil Eksperimen | 5-6 menit | Demo kode, arsitektur model, hasil pelatihan dan pengujian |
| 4 | Kesimpulan | 1-2 menit | Kesimpulan dan rekomendasi |

## Struktur Presentasi yang Direkomendasikan

### 1. Pendahuluan (2-3 menit)
- Perkenalan anggota kelompok
- Latar belakang masalah (obesitas dan diabetes sebagai masalah kesehatan)
- Tujuan proyek
- Dataset yang dipilih (CDC Diabetes + Obesity Levels)
- Alasan memilih kedua dataset tersebut

### 2. Landasan Teori (3-4 menit)
- Penjelasan Artificial Neural Network (ANN)
- Arsitektur ANN yang digunakan untuk masing-masing dataset
- Fungsi aktivasi (ReLU, Sigmoid, Softmax)
- Fungsi loss (Binary Crossentropy, Categorical Crossentropy)
- Optimizer (Adam)
- Skema eksperimen (split data, preprocessing, hyperparameter)

### 3. Simulasi dan Hasil Eksperimen (5-6 menit)
- Demo menjalankan notebook (.ipynb) di Jupyter/Google Colab
- Penjelasan preprocessing data (encoding, scaling, split)
- Tampilan arsitektur model (model.summary())
- Grafik loss dan accuracy selama training
- Confusion matrix dan classification report
- ROC Curve (untuk CDC Diabetes)
- Perbandingan performa kedua model

### 4. Kesimpulan (1-2 menit)
- Kesimpulan dari hasil eksperimen
- Keterbatasan model
- Rekomendasi untuk pengembangan selanjutnya
- Penutupan dan terima kasih

## Tips Presentasi

1. **Semua anggota harus berbicara** - bagi presentasi menjadi bagian-bagian sesuai dengan jumlah anggota
2. **Tampilkan wajah** - gunakan kamera saat presentasi (picture-in-picture atau layar penuh)
3. **Demo langsung** - jalankan kode secara live di Jupyter Notebook atau Google Colab
4. **Visual yang jelas** - gunakan slide yang mudah dibaca, font cukup besar
5. **Latihan sebelumnya** - latihlah presentasi agar tidak melebihi 15 menit
6. **Backup** - siapkan video yang telah direkam sebagai cadangan jika ada masalah teknis

## Langkah Upload ke YouTube

1. Rekam presentasi menggunakan OBS, Zoom, atau aplikasi rekaman layar lainnya
2. Edit video (opsional): tambahkan judul, transisi, dll.
3. Upload ke YouTube (pilih "Tidak Terdaftar"/Unlisted jika tidak ingin publik)
4. Salin link YouTube
5. Masukkan link YouTube ke dalam laporan dan upload bersama laporan PDF ke e-learning

## Checklist Sebelum Pengumpulan

- [ ] Video durasi maksimal 15 menit
- [ ] Semua wajah anggota tampil dalam video
- [ ] Semua 4 komponen presentasi tercakup
- [ ] Video diupload ke YouTube
- [ ] Link YouTube tersedia
- [ ] Laporan PDF selesai ditulis
- [ ] File naming laporan: `NamaKelompok_NIM1_NIM2_NIM3_Laporan.pdf`
- [ ] File naming notebook: `NamaKelompok_NIM1_NIM2_NIM3_ModelANN.pdf` (export dari .ipynb)
- [ ] Semua file diupload ke e-learning sebelum 12 Desember 2026, 23:59 WIB

## Persiapan Tanya Jawab (UAS)

- Setiap kelompok akan mendapat waktu tanya jawab maksimal 15 menit
- Pertanyaan dapat datang dari dosen penguji atau anggota kelompok lain
- Siapkan jawaban untuk:
  - Mengapa memilih arsitektur ANN tersebut?
  - Mengapa menggunakan activation function ReLU/Sigmoid/Softmax?
  - Bagaimana menangani overfitting?
  - Apa arti dari confusion matrix yang dihasilkan?
  - Apa perbedaan antara binary dan multi-class classification dalam proyek ini?