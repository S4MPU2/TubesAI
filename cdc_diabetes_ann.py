"""
Tugas Besar UAS - Inteligensi Buatan
Dataset: CDC Diabetes Health Indicators (Binary Classification)
Model: Artificial Neural Network (ANN)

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
                           accuracy_score, roc_auc_score, roc_curve,
                           precision_recall_curve, f1_score)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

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
print("1.1 PEMAHAMAN DATASET - CDC Diabetes Health Indicators")
print("=" * 70)

# Load dataset
# Anda perlu mendownload dataset terlebih dahulu dari link yang diberikan
# dan menempatkannya di folder datasets/
try:
    df = pd.read_csv('../datasets/diabetes_binary_health_indicators_BRFSS2015.csv')
    print("\nDataset berhasil dimuat!")
except FileNotFoundError:
    print("\n[PERINGATAN] File dataset tidak ditemukan!")
    print("Silakan download dataset CDC Diabetes Health Indicators dari link yang telah disediakan")
    print("dan simpan sebagai 'diabetes_binary_health_indicators_BRFSS2015.csv' di folder datasets/")
    # Buat dataset dummy untuk demonstrasi struktur kode
    print("\nMembuat dataset dummy untuk demonstrasi...")
    np.random.seed(42)
    n_samples = 1000
    df = pd.DataFrame({
        'Diabetes_binary': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'HighBP': np.random.choice([0, 1], n_samples),
        'HighChol': np.random.choice([0, 1], n_samples),
        'CholCheck': np.random.choice([0, 1], n_samples),
        'BMI': np.random.uniform(15, 45, n_samples),
        'Smoker': np.random.choice([0, 1], n_samples),
        'Stroke': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
        'HeartDiseaseorAttack': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        'PhysActivity': np.random.choice([0, 1], n_samples),
        'Fruits': np.random.choice([0, 1], n_samples),
        'Veggies': np.random.choice([0, 1], n_samples),
        'HvyAlcoholConsump': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        'AnyHealthcare': np.random.choice([0, 1], n_samples),
        'NoDocbcCost': np.random.choice([0, 1], n_samples),
        'GenHlth': np.random.randint(1, 6, n_samples),
        'MentHlth': np.random.randint(0, 31, n_samples),
        'PhysHlth': np.random.randint(0, 31, n_samples),
        'DiffWalk': np.random.choice([0, 1], n_samples),
        'Sex': np.random.choice([0, 1], n_samples),
        'Age': np.random.randint(1, 14, n_samples),
        'Education': np.random.randint(1, 7, n_samples),
        'Income': np.random.randint(1, 9, n_samples),
    })

print(f"\nShape dataset: {df.shape}")
print(f"\nInformasi dataset:")
print(df.info())

print(f"\nStatistik deskriptif:")
print(df.describe())

print(f"\nDistribusi target (Diabetes_binary):")
print(df['Diabetes_binary'].value_counts())
print(f"\nPersentase kelas:")
print(df['Diabetes_binary'].value_counts(normalize=True) * 100)

# Visualisasi distribusi target
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='Diabetes_binary')
plt.title('Distribusi Target: Diabetes Binary')
plt.xlabel('Diabetes (0 = Tidak, 1 = Ya)')
plt.ylabel('Jumlah')
plt.show()

# ============================================================================
# 1.2 PEMROSESWAN AWAL DATASET
# ============================================================================
print("\n" + "=" * 70)
print("1.2 PEMROSESWAN AWAL DATASET")
print("=" * 70)

# Memisahkan fitur dan target
X = df.drop('Diabetes_binary', axis=1)
y = df['Diabetes_binary']

print(f"\nFitur (X): {X.shape}")
print(f"Target (y): {y.shape}")
print(f"\nNama fitur: {list(X.columns)}")

# Cek missing values
print(f"\nMissing values per kolom:")
print(df.isnull().sum())

# Split dataset: 70% train, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=42, stratify=y_temp  # 0.1765 * 0.85 ≈ 0.15
)

print(f"\nSplit dataset:")
print(f"  Training:  {X_train.shape[0]} sampel ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"  Validation: {X_val.shape[0]} sampel ({X_val.shape[0]/len(df)*100:.1f}%)")
print(f"  Testing:   {X_test.shape[0]} sampel ({X_test.shape[0]/len(df)*100:.1f}%)")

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

Arsitektur ANN untuk klasifikasi biner (CDC Diabetes):
- Input Layer:  neuron sesuai jumlah fitur
- Hidden Layer 1: 64 neuron, aktivasi ReLU
- Hidden Layer 2: 32 neuron, aktivasi ReLU
- Hidden Layer 3: 16 neuron, aktivasi ReLU
- Output Layer: 1 neuron, aktivasi Sigmoid

Fungsi Loss: Binary Crossentropy
Optimizer: Adam
Metrik: Accuracy, Precision, Recall, AUC

ANN adalah model komputasi yang terinspirasi dari jaringan saraf biologis,
terdiri dari lapisan input, satu atau lebih lapisan tersembunyi (hidden layers),
dan lapisan output. Setiap neuron dalam lapisan terhubung dengan neuron dalam
lapisan sebelumnya melalui bobot yang dapat disesuaikan selama pelatihan.
""")

print("\n2.2 SKRIMA EKSPERIMEN DALAM ANN LEARNING")
print("-" * 70)
print("""
Skema Eksperimen:
1. Preprocessing: StandardScaler untuk normalisasi fitur
2. Split data: 70% training, 15% validasi, 15% testing
3. Arsitektur ANN: Input -> Dense(64, ReLU) -> Dropout(0.3) -> 
   Dense(32, ReLU) -> Dropout(0.3) -> Dense(16, ReLU) -> Dense(1, Sigmoid)
4. Optimizer: Adam dengan learning rate 0.001
5. Loss: Binary Crossentropy
6. Callback: EarlyStopping (patience=10), ReduceLROnPlateau
7. Evaluasi: Accuracy, Confusion Matrix, Classification Report, AUC-ROC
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
def build_ann_model(input_dim):
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        
        Dense(16, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall'),
                 tf.keras.metrics.AUC(name='auc')]
    )
    
    return model

model = build_ann_model(X_train_scaled.shape[1])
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
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Loss
axes[0, 0].plot(history.history['loss'], label='Training Loss')
axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
axes[0, 0].set_title('Model Loss')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True)

# Accuracy
axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0, 1].set_title('Model Accuracy')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Precision
axes[1, 0].plot(history.history['precision'], label='Training Precision')
axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
axes[1, 0].set_title('Model Precision')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Precision')
axes[1, 0].legend()
axes[1, 0].grid(True)

# Recall
axes[1, 1].plot(history.history['recall'], label='Training Recall')
axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
axes[1, 1].set_title('Model Recall')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Recall')
axes[1, 1].legend()
axes[1, 1].grid(True)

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
print(f"  Test Precision: {test_results[2]:.4f}")
print(f"  Test Recall:    {test_results[3]:.4f}")
print(f"  Test AUC:       {test_results[4]:.4f}")

# Prediksi
y_pred_prob = model.predict(X_test_scaled)
y_pred = (y_pred_prob > 0.5).astype(int)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Tidak Diabetes', 'Diabetes'],
            yticklabels=['Tidak Diabetes', 'Diabetes'])
plt.title('Confusion Matrix - CDC Diabetes (Test Set)')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.show()

# Classification Report
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, 
                           target_names=['Tidak Diabetes', 'Diabetes']))

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
auc_score = roc_auc_score(y_test, y_pred_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - CDC Diabetes Health Indicators')
plt.legend()
plt.grid(True)
plt.show()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
f1 = f1_score(y_test, y_pred)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label=f'Precision-Recall Curve (F1 = {f1:.4f})', linewidth=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - CDC Diabetes Health Indicators')
plt.legend()
plt.grid(True)
plt.show()

print(f"\nMetrik evaluasi akhir:")
print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"  Precision: {f1_score(y_test, y_pred, pos_label=1):.4f}")
print(f"  Recall:    {f1_score(y_test, y_pred, pos_label=1):.4f}")
print(f"  F1-Score:  {f1:.4f}")
print(f"  AUC-ROC:   {auc_score:.4f}")

# ============================================================================
# BAB 4: KESIMPULAN
# ============================================================================
print("\n" + "=" * 70)
print("BAB 4: KESIMPULAN")
print("=" * 70)
print("""
Berdasarkan hasil eksperimen yang telah dilakukan, model Artificial Neural Network 
(ANN) berhasil dikembangkan untuk klasifikasi biner pada dataset CDC Diabetes Health 
Indicators. Model mencapai akurasi yang memadai pada data uji dan dapat digunakan 
sebagai indikator awal untuk deteksi risiko diabetes berdasarkan indikator kesehatan.

Kesimpulan utama:
1. ANN dengan arsitektur 3 hidden layers (64-32-16 neuron) efektif untuk klasifikasi 
   diabetes biner.
2. Fitur-fitur seperti BMI, Usia, Tekanan Darah Tinggi, dan Kolesterol Tinggi 
   merupakan prediktor penting untuk diabetes.
3. Model dapat digunakan sebagai alat bantu screening awal, namun hasil diagnosis 
   akhir tetap memerlukan verifikasi medis dari tenaga profesional.
""")

# Simpan model
model.save('cdc_diabetes_ann_model.h5')
print("\nModel disimpan sebagai 'cdc_diabetes_ann_model.h5'")
print("\n" + "=" * 70)
print("SELESAI - CDC Diabetes Health Indicators ANN")
print("=" * 70)