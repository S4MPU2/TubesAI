# TEMPLATE LAPORAN TUGAS BESAR UAS - INTELIGENSI BUATAN

> **Instruksi:** Salin template ini ke file Word/Google Docs, kemudian sesuaikan dengan hasil eksperimen kelompok Anda.  
> **Format:** Font Times New Roman 12, Spasi 1.5, Margin (Top: 2.5cm, Bottom: 2.5cm, Left: 3cm, Right: 2.5cm)  
> **Penamaan file:** `NamaKelompok_NIM1_NIM2_NIM3_Laporan.pdf`

---

## HALAMAN JUDUL

**LAPORAN TUGAS BESAR UAS**  
**Mata Kuliah: Inteligensi Buatan**  
**Institut Teknologi Sumatera**  
**Fakultas Teknologi Industri**  
**Program Studi Teknik Informatika**  
**Semester Ganjil 2026/2027**

---

**Judul:** Estimasi Tingkat Obesitas Berdasarkan Kebiasaan Makan dan Kondisi Fisik serta Indikator Kesehatan Diabetes CDC Menggunakan Jaringan Syaraf Tiruan (ANN)

**Kelompok:**  
1. Nama Anggota 1 – NIM 1  
2. Nama Anggota 2 – NIM 2  
3. Nama Anggota 3 – NIM 3  
4. Nama Anggota 4 – NIM 4 (opsional)

**Dosen Pengajar:** Rahman Indra Kesuma, S.Kom., M.Cs. & Andika Setiawan, S.Kom., M.Cs.

**Tanggal Pengumpulan:** 12 Desember 2026

---

## DAFTAR ISI

1. Pendahuluan ........................................................ 2  
   1.1 Pemahaman Dataset ........................................ 2  
   1.2 Pemrosesan Awal Dataset ................................ 3  
2. Landasan Teori .................................................... 4  
   2.1 Penjelasan Metode dan Model Learning ............ 4  
   2.2 Skema Eksperimen dalam ANN Learning ........... 5  
3. Hasil Eksperimen dan Pembahasan ....................... 6  
   3.1 Hasil Pelatihan Model ANN ............................. 6  
   3.2 Hasil Pengujian Model ANN ........................... 8  
4. Kesimpulan ........................................................ 10  

---

## BAB 1: PENDAHULUAN

### 1.1 Pemahaman Dataset

Tulis penjelasan tentang kedua dataset yang digunakan:

**Dataset 1: CDC Diabetes Health Indicators (Binary Classification)**
- Sumber data: [Link dataset]
- Jumlah sampel: __
- Jumlah fitur: __
- Target: Diabetes_binary (0 = Tidak Diabetes, 1 = Diabetes)
- Deskripsi singkat setiap fitur:
  - HighBP: Tekanan darah tinggi
  - HighChol: Kolesterol tinggi
  - BMI: Body Mass Index
  - Age: Kelompok usia
  - dst.

**Dataset 2: Estimation of Obesity Levels Based On Eating Habits and Physical Condition (Multi-Class Classification)**
- Sumber data: [Link dataset]
- Jumlah sampel: __
- Jumlah fitur: __
- Target: NObeyesdad (7 kelas: Insufficient_Weight, Normal_Weight, Overweight_Level_I, Overweight_Level_II, Obesity_Type_I, Obesity_Type_II, Obesity_Type_III)
- Deskripsi singkat setiap fitur:
  - Gender: Jenis kelamin
  - Age: Usia
  - Height: Tinggi badan
  - Weight: Berat badan
  - FAVC: Konsumsi makanan tinggi kalori
  - dst.

Sertakan:
- Tabel statistik deskriptif (mean, std, min, max, quartile)
- Distribusi kelas target (diagram batang)
- Informasi missing values
- Tipe data setiap fitur

### 1.2 Pemrosesan Awal Dataset

Tulis langkah-langkah preprocessing yang dilakukan:

1. **Pembersihan data**: penanganan missing values, duplicate data, outlier
2. **Encoding variabel kategorikal**: One-Hot Encoding / Label Encoding
3. **Scaling fitur**: StandardScaler / MinMaxScaler
4. **Pembagian data**: Training (70%), Validation (15%), Testing (15%)
5. **Encoding target**: 
   - Binary: tidak perlu encoding tambahan (0/1)
   - Multi-class: Label Encoding + to_categorical

Sertakan cuplikan kode preprocessing dari notebook Anda.

---

## BAB 2: LANSAHAN TEORI

### 2.1 Penjelasan Metode dan Model Learning

Tulis penjelasan tentang:

**Artificial Neural Network (ANN):**
- Definisi ANN
- Struktur ANN (input layer, hidden layer, output layer)
- Fungsi aktivasi: ReLU, Sigmoid, Softmax
- Fungsi loss: Binary Crossentropy, Categorical Crossentropy
- Optimizer: Adam
- Backpropagation dan gradient descent
- Dropout dan Batch Normalisasi

**Model untuk CDC Diabetes (Binary):**
- Arsitektur: Input → Dense(64, ReLU) → Dropout → Dense(32, ReLU) → Dropout → Dense(16, ReLU) → Dense(1, Sigmoid)
- Loss: Binary Crossentropy
- Metrik: Accuracy, Precision, Recall, AUC

**Model untuk Obesity Levels (Multi-Class):**
- Arsitektur: Input → Dense(128, ReLU) → Dropout → Dense(64, ReLU) → Dropout → Dense(32, ReLU) → Dense(7, Softmax)
- Loss: Categorical Crossentropy
- Metrik: Accuracy

Sertakan diagram arsitektur ANN (bisa dibuat dengan draw.io atau secara manual).

### 2.2 Skema Eksperimen dalam ANN Learning

Tulis skema eksperimen secara detail:

1. **Preprocessing pipeline**
2. **Arsitektur model** (layer, neuron, aktivasi)
3. **Hyperparameter**: learning rate, batch size, epochs, optimizer
4. **Callback**: EarlyStopping, ReduceLROnPlateau
5. **Metrik evaluasi**: Accuracy, Confusion Matrix, Classification Report, AUC-ROC (untuk binary)
6. **Split rasio**: 70:15:15 (train:val:test)

Sertakan flowchart skema eksperimen.

---

## BAB 3: HASIL EKSPERIMEN DAN PEMBAHASAN

### 3.1 Hasil Pelatihan Model ANN

Untuk setiap dataset, sertakan:

1. Ringkasan model (model.summary())
2. Grafik loss training vs validation per epoch
3. Grafik accuracy training vs validation per epoch
4. Grafik precision/recall (opsional)
5. Epoch terbaik (karena EarlyStopping)
6. Analisis overfitting/underfitting

**Contoh format:**

| Metrik | Training | Validation |
|--------|----------|------------|
| Loss | 0.xxxx | 0.xxxx |
| Accuracy | 0.xxxx | 0.xxxx |

### 3.2 Hasil Pengujian Model ANN

Untuk setiap dataset, sertakan:

1. Evaluasi pada test set (loss, accuracy, precision, recall, F1, AUC)
2. Confusion Matrix (tabel dan heatmap)
3. Classification Report (precision, recall, f1-score per kelas)
4. ROC Curve dan AUC (untuk binary classification)
5. Analisis hasil prediksi

**Contoh Confusion Matrix:**

| | Prediksi Negatif | Prediksi Positif |
|---|---|---|
| Aktual Negatif | TN | FP |
| Aktual Positif | FN | TP |

**Contoh Classification Report:**

| Kelas | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Kelas 0 | 0.xx | 0.xx | 0.xx | xxx |
| Kelas 1 | 0.xx | 0.xx | 0.xx | xxx |
| Accuracy | | | 0.xx | xxx |
| Macro avg | 0.xx | 0.xx | 0.xx | xxx |
| Weighted avg | 0.xx | 0.xx | 0.xx | xxx |

---

## BAB 4: KESIMPULAN

Tulis kesimpulan dari hasil eksperimen:

1. Kesimpulan untuk model CDC Diabetes (Binary Classification)
2. Kesimpulan untuk model Obesity Levels (Multi-Class Classification)
3. Perbandingan performa kedua model
4. Keterbatasan model dan rekomendasi untuk pengembangan selanjutnya
5. Manfaat model dalam kehidupan nyata

---

## LAMPIRAN

- Link notebook (.ipynb) yang digunakan
- Link video presentasi YouTube
- Cuplikan kode penting (jika diperlukan)

---

**Catatan:**  
- Laporan tidak memiliki formatter tertentu, hanya perlu diperhatikan bahwa laporan harus menggunakan Font Times New Roman berukuran 12, Spasi 1.5, dan Margin Kertas (Top: 2.5cm, Bottom: 2.5cm, Left: 3cm, dan Right: 2.5cm).  
- Format penamaan file: `NamaKelompok_NIM1_NIM2_NIM3_Laporan.pdf`  
- Upload ke e-learning paling lambat Hari Sabtu (12 Desember 2026) pukul 23.59 WIB.