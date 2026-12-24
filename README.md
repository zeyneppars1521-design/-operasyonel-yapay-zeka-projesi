# Operasyonel Yapay Zekâ Uygulamaları

Bu proje, Python kullanılarak üç farklı veri kümesi üzerinde makine öğrenmesi modellerinin geliştirilmesini, eğitilmesini ve performanslarının karşılaştırılmasını kapsamaktadır.

Proje kapsamında sınıflandırma ve regresyon problemleri ele alınmış, toplam 9 farklı makine öğrenmesi modeli değerlendirilmiştir.

## Proje İçeriği

### 1. Restoran Bahşiş Durumu (O01)
- Problem türü: Sınıflandırma
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

### 2. Firma Yatırım Tutarı (O02)
- Problem türü: Regresyon
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

### 3. Okul Başarı Durumu (O03)
- Problem türü: Sınıflandırma
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

## Kullanılan Teknolojiler

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Uygulanan Yöntemler

- Veri analizi ve ön işleme
- Eğitim ve test veri ayrımı
- StandardScaler
- OneHotEncoder
- Pipeline ve ColumnTransformer
- Model eğitimi ve tahmin
- 5-Kat Çapraz Doğrulama
- Confusion Matrix

## Performans Metrikleri

Sınıflandırma:
- Accuracy
- F1 Score
- ROC-AUC
- Cross Validation Accuracy

Regresyon:
- MAE
- RMSE
- R² Score
- Cross Validation R²

## Model Karşılaştırması

Proje kapsamında geliştirilen modellerin performansları grafikler aracılığıyla karşılaştırılmıştır.

![Model Karşılaştırması](model_karsilastirma.png)

## Nasıl Çalıştırılır?

Projeyi bilgisayarınıza indirin.

Gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

Python dosyasını çalıştırın:

```bash
python main.py
```

Program çalıştırıldığında modeller eğitilir, performans metrikleri terminalde görüntülenir ve model karşılaştırma grafiği oluşturulur.

## Proje Hakkında

Bu çalışma, Operasyonel Yapay Zekâ Uygulamaları dersi kapsamında gerçekleştirilmiştir.

**Alan:** Yapay Zekâ ve Makine Öğrenmesi

**Program:** Yapay Zekâ Operatörlüğü
