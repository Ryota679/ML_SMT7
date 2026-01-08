import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

# 1. Load Dataset
df = pd.read_csv('diabetes_012_health_indicators_BRFSS2015.csv')

# 2. Data Preprocessing
# Memisahkan Fitur (X) dan Target (y)
X = df.drop('Diabetes_012', axis=1)
y = df['Diabetes_012']

# Splitting Data (80% Train, 20% Test)
# Stratify=y digunakan agar distribusi kelas di data test sama dengan data train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scaling Fitur (Penting untuk menstandarisasi rentang nilai fitur)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Training Model Random Forest
# Parameter class_weight='balanced' ditambahkan untuk menangani data yang tidak seimbang
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)

# 4. Prediksi & Evaluasi
y_pred = rf_model.predict(X_test_scaled)

print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 5. Visualisasi Confusion Matrix
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()