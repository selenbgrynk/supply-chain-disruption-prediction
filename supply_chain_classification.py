import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# 1. Veri Yükleme ve Ön İşleme
df = pd.read_csv("global_supply_chain_risk_2026.csv", sep=",")
print("Eksik değer sayısı:", df.isnull().sum().sum())

# ID ve Date sütunlarını çıkarma
df = df.drop(['Shipment_ID', 'Date'], axis=1)

# Kategorik değişkenleri dummy değişkenlere çevirme
df = pd.get_dummies(df, columns=[
    'Origin_Port',
    'Destination_Port',
    'Transport_Mode',
    'Product_Category',
    'Weather_Condition'
], drop_first=True, dtype=int)

# Sınıf dağılımı görseli
df["Disruption_Occurred"].value_counts().plot.barh(title="Hedef Değişken Dağılımı (Disruption Occurred)")
plt.xlabel("Gözlem Sayısı")
plt.show()

# 2. Bağımlı / Bağımsız Değişkenler ve Train-Test Ayrımı
y = df["Disruption_Occurred"]
X = df.drop("Disruption_Occurred", axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=38, stratify=y
)

# 3. Ölçeklendirme (Scaling) - KNN, SVM, MLP ve Lojistik Regresyon için
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Sonuçları toplayacağımız liste
results = []


def evaluate_model(name, model, X_tr, X_te):
    model.fit(X_tr, y_train)
    preds = model.predict(X_te)
    probs = model.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    cv_acc = cross_val_score(model, X_tr, y_train, cv=5, scoring="accuracy").mean()

    results.append({
        "Model": name,
        "Accuracy": round(acc, 3),
        "F1 Score": round(f1, 3),
        "ROC-AUC": round(auc, 3),
        "CV Accuracy (5-Fold)": round(cv_acc, 3)
    })
    return preds, probs


# --- MODELLER ---

# 1. Lojistik Regresyon (Scaled)
log_model = LogisticRegression(solver="liblinear", random_state=42)
log_preds, log_probs = evaluate_model("Lojistik Regresyon", log_model, X_train_scaled, X_test_scaled)

# 2. Naive Bayes
nb_model = GaussianNB()
evaluate_model("Naive Bayes", nb_model, X_train, X_test)

# 3. KNN (Scaled + GridSearchCV)
knn_params = {"n_neighbors": np.arange(1, 40)}
knn_cv = GridSearchCV(KNeighborsClassifier(), knn_params, cv=5, n_jobs=-1)
knn_cv.fit(X_train_scaled, y_train)
knn_best = knn_cv.best_estimator_
evaluate_model(f"KNN (k={knn_cv.best_params_['n_neighbors']})", knn_best, X_train_scaled, X_test_scaled)

# 4. SVM Linear (Scaled + probability=True)
svm_lin_params = {"C": [0.1, 1, 3, 10]}
svm_lin_cv = GridSearchCV(SVC(kernel="linear", probability=True, random_state=42), svm_lin_params, cv=5, n_jobs=-1)
svm_lin_cv.fit(X_train_scaled, y_train)
evaluate_model("SVM (Linear)", svm_lin_cv.best_estimator_, X_train_scaled, X_test_scaled)

# 5. SVM RBF (Scaled + probability=True)
svm_rbf_params = {"C": [0.1, 1, 10], "gamma": [0.01, 0.1, 1]}
svm_rbf_cv = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=42), svm_rbf_params, cv=5, n_jobs=-1)
svm_rbf_cv.fit(X_train_scaled, y_train)
evaluate_model("SVM (RBF)", svm_rbf_cv.best_estimator_, X_train_scaled, X_test_scaled)

# 6. MLP - Yapay Sinir Ağları (Scaled)
mlp_params = {
    "alpha": [0.01, 0.001],
    "hidden_layer_sizes": [(8, 8), (6, 4)],
    "activation": ["relu", "logistic"]
}
mlp_cv = GridSearchCV(MLPClassifier(max_iter=500, random_state=42), mlp_params, cv=3, n_jobs=-1)
mlp_cv.fit(X_train_scaled, y_train)
evaluate_model("MLP (Neural Network)", mlp_cv.best_estimator_, X_train_scaled, X_test_scaled)

# 7. Decision Tree (CART)
cart_params = {
    "max_depth": [3, 4, 5, 6, 8, 10],
    "min_samples_split": [2, 5, 10, 20]
}
cart_cv = GridSearchCV(DecisionTreeClassifier(random_state=42), cart_params, cv=5, n_jobs=-1)
cart_cv.fit(X_train, y_train)
evaluate_model("Decision Tree (CART)", cart_cv.best_estimator_, X_train, X_test)

# 8. Random Forest
rf_params = {
    "max_depth": [5, 8, 10],
    "n_estimators": [100, 300, 500],
    "min_samples_split": [2, 5]
}
rf_cv = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, n_jobs=-1)
rf_cv.fit(X_train, y_train)
evaluate_model("Random Forest", rf_cv.best_estimator_, X_train, X_test)

# 9. Gradient Boosting
gb_params = {
    "learning_rate": [0.01, 0.05, 0.1],
    "n_estimators": [50, 100, 200],
    "min_samples_split": [2, 7]
}
gb_cv = GridSearchCV(GradientBoostingClassifier(random_state=42), gb_params, cv=5, n_jobs=-1)
gb_cv.fit(X_train, y_train)
evaluate_model("Gradient Boosting", gb_cv.best_estimator_, X_train, X_test)

# --- 4. SINIFLANDIRMA MODELLERİ KARŞILAŞTIRMA TABLOSU ---
results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
print("\n=== SINIFLANDIRMA MODELLERİ KARŞILAŞTIRMA TABLOSU ===")
print(results_df)

# --- 5. En İyi Model İçin ROC Eğrisi (Örnek: Lojistik Regresyon) ---
fpr, tpr, _ = roc_curve(y_test, log_probs)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Lojistik Regresyon (AUC = {roc_auc_score(y_test, log_probs):.3f})")
plt.plot([0, 1], [0, 1], "r--", label="Rastgele Tahmin")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Eğrisi")
plt.legend()
plt.show()
