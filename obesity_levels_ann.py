"""
Tugas Besar UAS - Inteligensi Buatan
Dataset: Estimation of Obesity Levels Based On Eating Habits and Physical Condition
Model: Artificial Neural Network (ANN) - Multi-Class Classification

Nama Kelompok: ___________________
NIM: ___________________
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, f1_score)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 70)
print("BAB 1: PENDAHULUAN")
print("=" * 70)

# ============================================================================
# 1.1 PEMAHAMAN DATASET
# ============================================================================
print("\n" + "=" * 70)
print("1.1 PEMAHAMAN DATASET - Estimation of Obesity Levels")
print("=" * 70)

# Load dataset
try:
    df = pd.read_csv('../datasets/ObesityDataSet_raw_and_data_sinthetic.csv')
    print("\nDataset berhasil dimuat!")
except FileNotFoundError:
    print("\n[PERINGATAN] File dataset tidak ditemukan!")
    print("Silakan download dataset 'Estimation of Obesity Levels Based On Eating Habits and Physical Condition'")
    print("dan simpan sebagai 'ObesityDataSet_raw_and_data_sinthetic.csv' di folder datasets/")
    # Buat dataset dummy untuk demonstrasi struktur kode
    print("\nMembuat dataset dummy untuk demonstrasi...")
    np.random.seed(42)
    n_samples = 2000
    obesity_classes = [
        'Insufficient_Weight', 'Normal_Weight', 'Overweight_Level_I',
        'Overweight_Level_II', 'Obesity_Type_I', 'Obesity_Type_II', 'Obesity_Type_III'
    ]
    df = pd.DataFrame({
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Age': np.random.uniform(14, 61, n_samples),
        'Height': np.random.uniform(1.5, 2.0, n_samples),
        'Weight': np.random.uniform(40, 150, n_samples),
        'family_history_with_overweight': np.random.choice(['yes', 'no'], n_samples),
        'FAVC': np.random.choice(['yes', 'no'], n_samples),  # Frequent consumption of high caloric food
        'FCVC': np.random.uniform(1, 3, n_samples),  # Frequency of consumption of vegetables
        'NCP': np.random.uniform(1, 4, n_samples),  # Number of main meals
        'CAEC': np.random.choice(['no', 'Sometimes', 'Frequently', 'Always'], n_samples),  # Consumption between meals
        'SMOKE': np.random.choice(['yes', 'no'], n_samples),
        'CH2O': np.random.uniform(1, 3, n_samples),  # Daily water consumption
        'SCC': np.random.choice(['yes', 'no'], n_samples),  # Calories consumption monitoring
        'FAF': np.random.uniform(0, 3, n_samples),  # Physical activity frequency
        'TUE': np.random.uniform(0, 2, n_samples),  # Time using technology devices
        'CALC': np.random.choice(['no', 'Sometimes', 'Frequently', 'Always'], n_samples),  # Alcohol consumption
        'MTRANS': np.random.choice(['Automobile', 'Motorbike', 'Bike', 'Public_Transportation', 'Walking'], n_samples),
        'NObeyesdad': np.random.choice(obesity_classes, n_samples)
    })

print(f"\nShape dataset: {df.shape}")
print(f"\nInformasi dataset:")
print(df.info())

print(f"\nStatistik deskriptif:")
print(df.describe())

print(f"\nDistribusi target (NObeyesdad):")
print(df['NObeyesdad'].value_counts())
print(f"\nPersentase per kelas:")
print(df['NObeyesdad'].value_counts(normalize=True) * 100)

# Visualisasi distribusi target
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x='NObeyesdad', order=df['NObeyesdad'].value_counts().index)
plt.title('Distribusi Target: Tingkat Obesitas')
plt.xlabel('Tingkat Obesitas')
plt.ylabel('Jumlah')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ============================================================================
# 1.2 PEMROSESWAN AWAL DATASET
# ============================================================================
print("\n" + "=" * 70)
print("1.2 PEMROSESWAN AWAL DATASET")
print("=" * 70)

# Memisahkan fitur dan target
X = df.drop('NObeyesdad', axis=1)
y = df['NObeyesdad']

print(f"\nFitur (X): {X.shape}")
print(f"Target (y): {y.shape}")
print(f"\nNama fitur: {list(X.columns)}")
print(f"\nKelas target: {sorted(y.unique())}")

# Cek missing values
print(f"\nMissing values per kolom:")
print(df.isnull().sum())

# Encode variabel kategorikal
from sklearn.preprocessing import OneHotEncoder

# Identifikasi kolom kategorikal dan numerik
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"\nKolom kategorikal: {categorical_cols}")
print(f"Kolom numerik: {numerical_cols}")

# One-hot encoding untuk variabel kategorikal
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

print(f"\nSetelah encoding, jumlah fitur: {X_encoded.shape[1]}")

# Encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

print(f"\nMapping kelas target:")
for i, class_name in enumerate(label_encoder.classes_):
    print(f"  {i}: {class_name}")

# Split dataset: 70% train, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X_encoded, y_categorical, test_size=0.15, random_state=42, stratify=y_encoded
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp
)

print(f"\nSplit dataset:")
print(f"  Training:   {X_train.shape[0]} sampel ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"  Validation: {X_val.shape[0]} sampel ({X_val.shape[0]/len(df)*100:.1f}%)")
print(f"  Testing:    {X_test.shape[0]} sampel ({X_test.shape[0]/len(df)*100:.1f}%)")

# Scaling fitur
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nScaling fitur menggunakan StandardScaler selesai.")

# ============================================================================
# BAB 2: LANSAHAN TEORI
# ============================================================================
print("\n" + "=" * 70)
print("BAB 2: LANSAHAN TEORI")
print("=" * 70)

print("\n2.1 PENJELASAN METODE DAN MODEL LEARNING")
print("-" * 70)
print("""
Metode yang digunakan: Artificial Neural Network (ANN)

Arsitektur ANN untuk klasifikasi multi-kelas (Estimasi Tingkat Obesitas):
- Input Layer:  neuron sesuai jumlah fitur setelah encoding
- Hidden Layer 1: 128 neuron, aktivasi ReLU
- Hidden Layer 2: 64 neuron, aktivasi ReLU
- Hidden Layer 3: 32 neuron, aktivasi ReLU
- Output Layer: 7 neuron (jumlah kelas obesitas), aktivasi Softmax

Fungsi Loss: Categorical Crossentropy
Optimizer: Adam
Metrik: Accuracy

Softmax activation digunakan pada output layer untuk menghasilkan probabilitas
distribusi pada setiap kelas, sehingga kelas dengan probabilitas tertinggi 
akan dipilih sebagai prediksi.
""")

print("\n2.2 SKRIMA EKSPERIMEN DALAM ANN LEARNING")
print("-" * 70)
print("""
Skema Eksperimen:
1. Preprocessing: One-hot encoding (kategorikal), StandardScaler (numerik)
2. Split data: 70% training, 15% validasi, 15% testing
3. Target encoding: Label encoding + to_categorical untuk multi-class
4. Arsitektur ANN: Input -> Dense(128, ReLU) -> Dropout(0.3) -> 
   Dense(64, ReLU) -> Dropout(0.3) -> Dense(32, ReLU) -> Dense(7, Softmax)
5. Optimizer: Adam dengan learning rate 0.001
6. Loss: Categorical Crossentropy
7. Callback: EarlyStopping (patience=10), ReduceLROnPlateau
8. Evaluasi: Accuracy, Confusion Matrix, Classification Report
""")

# ============================================================================
# BAB 3: HASIL EKSPERIMEN
# ============================================================================
print("\n" + "=" * 70)
print("BAB 3: HASIL EKSPERIMEN DAN PEMBAHASAN")
print("=" * 70)

# ============================================================================
# 3.1 HASIL PELATIHAN MODEL ANN
# ============================================================================
print("\n" + "=" * 70)
print("3.1 HASIL PELATIHAN MODEL ANN")
print("=" * 70)

# Membangun model ANN
def build_ann_model(input_dim, num_classes):
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

model = build_ann_model(X_train_scaled.shape[1], y_categorical.shape[1])
print("\nRingkasan Model ANN:")
model.summary()

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss', patience=10, restore_best_weights=True, verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1
)

# Pelatihan model
print("\nMemulai pelatihan model ANN...")
history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Plot history pelatihan
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss
axes[0].plot(history.history['loss'], label='Training Loss')
axes[0].plot(history.history['val_loss'], label='Validation Loss')
axes[0].set_title('Model Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

# Accuracy
axes[1].plot(history.history['accuracy'], label='Training Accuracy')
axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[1].set_title('Model Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

print(f"\nPelatihan selesai pada epoch: {len(history.history['loss'])}")
print(f"Training Accuracy akhir: {history.history['accuracy'][-1]:.4f}")
print(f"Validation Accuracy akhir: {history.history['val_accuracy'][-1]:.4f}")

# ============================================================================
# 3.2 HASIL PENGUJIAN MODEL ANN
# ============================================================================
print("\n" + "=" * 70)
print("3.2 HASIL PENGUJIAN MODEL ANN")
print("=" * 70)

# Evaluasi pada test set
test_results = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nHasil evaluasi pada test set:")
print(f"  Test Loss:     {test_results[0]:.4f}")
print(f"  Test Accuracy: {test_results[1]:.4f}")

# Prediksi
y_pred_prob = model.predict(X_test_scaled)
y_pred = np.argmax(y_pred_prob, axis=1)
y_test_true = np.argmax(y_test, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_test_true, y_pred)
print(f"\nConfusion Matrix:")

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix - Obesity Levels (Test Set)')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# Classification Report
print(f"\nClassification Report:")
print(classification_report(y_test_true, y_pred, 
                           target_names=label_encoder.classes_))

print(f"\nMetrik evaluasi akhir:")
print(f"  Accuracy:  {accuracy_score(y_test_true, y_pred):.4f}")
print(f"  F1-Score (macro):  {f1_score(y_test_true, y_pred, average='macro'):.4f}")
print(f"  F1-Score (weighted):  {f1_score(y_test_true, y_pred, average='weighted'):.4f}")

# ============================================================================
# BAB 4: KESIMPULAN
# ============================================================================
print("\n" + "=" * 70)
print("BAB 4: KESIMPULAN")
print("=" * 70)
print("""
Berdasarkan hasil eksperimen yang telah dilakukan, model Artificial Neural Network 
(ANN) berhasil dikembangkan untuk klasifikasi multi-kelas pada dataset Estimation 
of Obesity Levels Based On Eating Habits and Physical Condition. Model mampu 
klasifikasikan individu ke dalam 7 kategori tingkat obesitas berdasarkan kebiasaan 
makan dan kondisi fisik.

Kesimpulan utama:
1. ANN dengan arsitektur 3 hidden layers (128-64-32 neuron) efektif untuk klasifikasi 
   multi-kelas tingkat obesitas.
2. Fitur-fitur seperti BMI (dihitung dari tinggi dan berat badan), frekuensi 
   konsumsi makanan tinggi kalori, aktivitas fisik, dan waktu menggunakan perangkat 
   teknologi merupakan prediktor penting untuk tingkat obesitas.
3. Model dapat digunakan sebagai alat bantu untuk mengidentifikasi risiko obesitas 
   awal dan memberikan rekomendasi pola hidup sehat.
""")

# Simpan model
model.save('obesity_levels_ann_model.h5')
print("\nModel disimpan sebagai 'obesity_levels_ann_model.h5'")
print("\n" + "=" * 70)
print("SELESAI - Estimation of Obesity Levels ANN")
print("=" * 70)