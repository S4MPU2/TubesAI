# TUGAS BESAR UAS - INTELIGENSI BUATAN

**Estimation of Obesity Levels Based On Eating Habits and Physical Condition** +  
**CDC Diabetes Health Indicators**  
**Model: Artificial Neural Network (ANN)**  
**Bahasa: Python**

---

## STRUKTUR FOLDER

```
TubesAI/
├── cdc_diabetes_ann.py          # Kode Python ANN untuk CDC Diabetes (Binary)
├── obesity_levels_ann.py        # Kode Python ANN untuk Obesity Levels (Multi-Class)
├── cdc_diabetes_ann.ipynb       # Jupyter Notebook untuk CDC Diabetes
├── obesity_levels_ann.ipynb     # Jupyter Notebook untuk Obesity Levels
├── create_notebooks.py          # Script konversi .py ke .ipynb
├── requirements.txt             # Dependensi Python
├── TEMPLATE_LAPORAN.md          # Template laporan (bagian isi laporan)
├── GUIDE_VIDEO_PRESENTASI.md    # Panduan video presentasi
└── datasets/                    # Folder untuk menyimpan dataset (unduh manual)
    ├── diabetes_binary_health_indicators_BRFSS2015.csv
    └── ObesityDataSet_raw_and_data_sinthetic.csv
```

---

## CARA INSTALASI

1. **Install Python** (versi 3.8 atau lebih baru)
2. **Install dependensi:**

```bash
pip install -r requirements.txt
```

3. **Unduh dataset** dari link yang diberikan dosen dan simpan di folder `datasets/`:
   - CDC Diabetes Health Indicators → `diabetes_binary_health_indicators_BRFSS2015.csv`
   - Estimation of Obesity Levels → `ObesityDataSet_raw_and_data_sinthetic.csv`

4. **Jalankan kode:**

```bash
# Untuk CDC Diabetes (Binary Classification)
python cdc_diabetes_ann.py

# Untuk Obesity Levels (Multi-Class Classification)
python obesity_levels_ann.py
```

5. **Buka notebook di Jupyter:**

```bash
jupyter notebook
```

Atau buka file `.ipynb` di Google Colab / JupyterLab.

---

## CARA EKSPORT NOTEBOOK KE PDF

Specification mewajibkan ekspor file `.ipynb` ke PDF dengan penamaan:  
`NamaKelompok_NIM1_NIM2_NIM3_ModelANN.pdf`

**Cara export dari Jupyter Notebook:**
1. Buka notebook di Jupyter
2. Pilih menu: `File` → `Download as` → `PDF via HTML` atau `PDF via LaTeX`
3. Simpan dengan nama sesuai format yang ditentukan

**Atau menggunakan nbconvert:**
```bash
jupyter nbconvert --to pdf cdc_diabetes_ann.ipynb
jupyter nbconvert --to pdf obesity_levels_ann.ipynb
```

---

## DELIVERABLES YANG HARUS DIIKUTSERTKAN

| No | Deliverable | Format | Penamaan File | Deadline |
|----|-------------|--------|---------------|----------|
| 1 | Notebook hasil eksperimen (export PDF) | PDF | `NamaKelompok_NIM1_NIM2_NIM3_ModelANN.pdf` | 12 Des 2026, 23:59 WIB |
| 2 | Laporan hasil eksplorasi | PDF | `NamaKelompok_NIM1_NIM2_NIM3_Laporan.pdf` | 12 Des 2026, 23:59 WIB |
| 3 | Video presentasi | YouTube | Judul: `PresentasiTubesAI–SemesterGanjil26/27-NamaKelompok` | 12 Des 2026, 23:59 WIB |

Semua file diupload ke **e-learning** paling lambat **Hari Sabtu (12 Desember 2026) pukul 23.59 WIB**.

---

## LANGKAH-LANGKAK PENYELESAIAN TUGAS

### Langkah 1: Siapkan Kelompok (3-4 orang)
- Tentukan nama kelompok
- Catat NIM semua anggota

### Langkah 2: Unduh Dataset
- CDC Diabetes Health Indicators
- Estimation of Obesity Levels Based On Eating Habits and Physical Condition
- Simpan di folder `datasets/`

### Langkah 3: Jalankan Eksperimen
- Buka `cdc_diabetes_ann.ipynb` dan `obesity_levels_ann.ipynb`
- Jalankan semua cell
- Catat hasil pelatihan dan pengujian (akurasi, loss, confusion matrix, dll.)

### Langkah 4: Buat Laporan
- Gunakan template di `TEMPLATE_LAPORAN.md`
- Format: Times New Roman 12, Spasi 1.5, Margin (Top: 2.5cm, Bottom: 2.5cm, Left: 3cm, Right: 2.5cm)
- Simpan sebagai PDF dengan penamaan yang benar

### Langkah 5: Buat Video Presentasi
- Durasi maksimal 15 menit
- Semua anggota harus tampil
- 4 komponen: Pendahuluan, Landasan Teori, Simulasi & Hasil, Kesimpulan
- Upload ke YouTube dengan judul yang ditentukan

### Langkah 6: Upload ke e-learning
- Upload notebook PDF, laporan PDF, dan link YouTube video
- Sebelum 12 Desember 2026, 23:59 WIB

### Langkah 7: Siapkan Tanya Jawab (UAS)
- Waktu tanya jawab maksimal 15 menit per kelompok
- Siapkan jawaban atas pertanyaan tentang model dan hasil eksperimen

---

## PENJELASAN SINGKAT TENTANG KEDUA DATASET

### 1. CDC Diabetes Health Indicators (Binary Classification)
- **Target:** Diabetes_binary (0 = Tidak Diabetes, 1 = Diabetes)
- **Tipe:** Klasifikasi biner
- **Loss function:** Binary Crossentropy
- **Output activation:** Sigmoid
- **Metrik utama:** Accuracy, Precision, Recall, AUC-ROC

### 2. Estimation of Obesity Levels (Multi-Class Classification)
- **Target:** NObeyesdad (7 kelas: Insufficient_Weight, Normal_Weight, Overweight_Level_I, Overweight_Level_II, Obesity_Type_I, Obesity_Type_II, Obesity_Type_III)
- **Tipe:** Klasifikasi multi-kelas
- **Loss function:** Categorical Crossentropy
- **Output activation:** Softmax
- **Metrik utama:** Accuracy, F1-Score (macro/weighted)

---

## CATATAN PENTING

1. **Setiap kelompok wajib menggunakan Python** dalam pembuatan model machine learning
2. **Model harus menggunakan arsitektur ANN (Artificial Neural Network)**
3. **Pilih 2 dataset**: satu dengan kondisi binary-class dan satu dengan kondisi multi-class
4. **Semua anggota kelompok harus hadir pada jadwal UAS** untuk sesi tanya jawab
5. Anggota yang tidak hadir pada UAS akan diberikan nilai 0 untuk komponen UAS

---

**Selamat mengerjakan!** 🎓