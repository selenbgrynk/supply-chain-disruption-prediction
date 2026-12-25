# Supply Chain Disruption Prediction

Bu proje, küresel tedarik zinciri verilerini kullanarak sevkiyatlarda kesinti (disruption) yaşanıp yaşanmayacağını tahmin etmeyi amaçlayan bir makine öğrenmesi (sınıflandırma) çalışmasıdır.

## Kullanılan Yöntemler ve Ön İşleme
- **Veri Ön İşleme:** Eksik değer kontrolü, gereksiz ID/tarih sütunlarının çıkarılması, kategorik değişkenlerin one-hot encoding (`get_dummies`) ile dönüştürülmesi ve mesafe/gradyan tabanlı modeller için `StandardScaler` ile ölçeklendirme.
- **Model Doğrulama:** Stratified train-test split (%80-%20), 5-Fold Cross-Validation ve `GridSearchCV` ile hiperparametre optimizasyonu.

## Sınıflandırma Modelleri Karşılaştırma Tablosu

| Model | Accuracy | F1 Score | ROC-AUC | CV Accuracy (5-Fold) |
| :--- | :---: | :---: | :---: | :---: |
| MLP (Neural Network) | 0.738 | 0.779 | 0.821 | 0.718 |
| Lojistik Regresyon | 0.741 | 0.785 | 0.820 | 0.738 |
| SVM (Linear) | 0.740 | 0.785 | 0.818 | 0.739 |
| SVM (RBF) | 0.743 | 0.784 | 0.817 | 0.738 |
| Gradient Boosting | 0.735 | 0.789 | 0.815 | 0.734 |
| Random Forest | 0.726 | 0.776 | 0.809 | 0.737 |
| Decision Tree (CART) | 0.723 | 0.787 | 0.806 | 0.730 |
| Naive Bayes | 0.687 | 0.683 | 0.769 | 0.696 |
| KNN (k=34) | 0.700 | 0.756 | 0.767 | 0.697 |

## Temel Çıkarım
- Ölçeklendirme (`StandardScaler`) ve çapraz doğrulama adımlarının doğru uygulanmasıyla **MLP (0.821)** ve **Lojistik Regresyon (0.820)** en yüksek ROC-AUC skorlarına ulaşmıştır.
- Doğruluk (Accuracy) bazında **SVM (RBF) (0.743)**, F1 skoru bazında ise **Gradient Boosting (0.789)** öne çıkmıştır.
- Hem yüksek performans hem de yorumlanabilirlik açısından **Lojistik Regresyon** bu problem için en dengeli ve optimum tercihlerden biridir.
