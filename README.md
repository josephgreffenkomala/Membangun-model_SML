# Membangun Model Machine Learning dengan MLflow

Repository ini berisi implementasi training model machine learning untuk klasifikasi Iris dataset menggunakan MLflow.

## 📋 Kriteria 2: Membangun Model Machine Learning

### ✅ Basic (2 pts)
- [x] Melatih model Random Forest menggunakan MLflow Autolog
- [x] Menyimpan artefak di MLflow Tracking UI secara lokal
- [x] File: `modelling.py`

### ✅ Skilled (3 pts)
- [x] Hyperparameter tuning menggunakan GridSearchCV
- [x] Manual logging dengan metrics sama seperti autolog
- [x] File: `modelling_tuning.py`

### 📁 Struktur Folder

```
Membangun_model/
├── modelling.py                    # Basic: MLflow Autolog
├── modelling_tuning.py             # Skilled: Manual Logging + Tuning
├── requirements.txt                # Dependencies
├── screenshoot_dashboard.jpg       # Screenshot MLflow UI Dashboard
├── screenshoot_artifak.jpg         # Screenshot MLflow Artifacts
└── mlruns/                         # MLflow tracking directory (auto-generated)
```

## 🚀 Cara Menjalankan

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Jalankan Training (Basic - Autolog)

```bash
python modelling.py
```

### 3. Jalankan Training dengan Tuning (Skilled - Manual Logging)

```bash
python modelling_tuning.py
```

### 4. Lihat Hasil di MLflow UI

```bash
mlflow ui
```

Kemudian buka browser: http://localhost:5000

## 📊 Model Details

**Algorithm**: Random Forest Classifier

**Hyperparameters (Basic)**:
- n_estimators: 100
- max_depth: 10
- min_samples_split: 2
- min_samples_leaf: 1

**Hyperparameters (Skilled - Tuning)**:
- Menggunakan GridSearchCV dengan parameter grid:
  - n_estimators: [50, 100, 200]
  - max_depth: [5, 10, 15, None]
  - min_samples_split: [2, 5, 10]
  - min_samples_leaf: [1, 2, 4]
  - max_features: ['sqrt', 'log2']

## 📈 Metrics yang Dilog

### Basic (Autolog)
MLflow autolog secara otomatis mencatat:
- Model parameters
- Training metrics (accuracy, precision, recall, f1)
- Model signature
- Input example
- Model artifacts

### Skilled (Manual Logging)
Manual logging mencatat semua metrics yang sama dengan autolog:
- **Parameters**: n_estimators, max_depth, min_samples_split, dll
- **Training Metrics**: 
  - training_accuracy_score
  - training_precision_score
  - training_recall_score
  - training_f1_score
- **Test Metrics**:
  - test_accuracy_score
  - test_precision_score
  - test_recall_score
  - test_f1_score
- **Artifacts**:
  - Model
  - Confusion matrix plot
  - Feature importance plot
  - Input example
  - Model signature

## 📸 Screenshot Requirements

Pastikan untuk mengambil screenshot:
1. **screenshoot_dashboard.jpg**: MLflow UI dashboard menampilkan experiments dan runs
2. **screenshoot_artifak.jpg**: MLflow artifacts untuk salah satu run

## 👤 Author

**AsahDicoding**  
Submission: Machine Learning Systems and Operations

## 📅 Created

January 2, 2026
