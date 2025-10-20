import pandas as pd
from sklearn.model_selection import train_test_split
import os 
from sklearn.preprocessing import StandardScaler
import numpy as np
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score


# Environment Setup
# -------------------
env_path = Path(__file__).resolve().parent.parent / ".env"

print("Loading environment variables from:", env_path)
load_dotenv(dotenv_path=env_path, override=True)

db_user = os.getenv("db_user")
db_password = os.getenv("db_password")
db_host = os.getenv("db_host")
db_port = os.getenv("db_port")

print(db_user, db_password, db_host, db_port)
db_name = os.getenv("db_name")


if not all([db_user, db_password, db_host, db_port, db_name]):
        raise ValueError("Variables de entorno incompletas.")

engine = create_engine(f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}")

## Loading and adjusting data
# Read the entire table into a DataFrame
datos_dfnew = pd.read_sql_query("SELECT * FROM modelcleaneddataall;", con=engine)

datos_dfnew = datos_dfnew.dropna()

# Definir las características (X) y la variable objetivo (y)
X = datos_dfnew.drop(columns=['shot_isGoal'])
y = datos_dfnew['shot_isGoal']


# Dividir los datos en conjunto de entrenamiento y prueba (80% entrenamiento, 20% prueba)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Crear el modelo de regresión logística
modelo = LogisticRegression(class_weight = 'balanced', max_iter=9000,  C=1.0, penalty='l2', solver='lbfgs')

# Entrenar el modelo con el conjunto de entrenamiento
modelo.fit(X_train_scaled, y_train)

coefficients = modelo.coef_[0]
features = X_train.columns

feature_importance = pd.DataFrame({
    'Feature': features,
    'Coefficient': coefficients,
    'Absolute Coefficient': np.abs(coefficients)
})

# Sort by absolute value of coefficient
feature_importance = feature_importance.sort_values(by='Absolute Coefficient', ascending=False)

print(feature_importance)

# Hacer predicciones en el conjunto de prueba
y_pred = modelo.predict(X_test)

# Evaluar el rendimiento del modelo
accuracy = accuracy_score(y_test, y_pred)
print(f"Precisión del modelo: {accuracy:.2f}")

# Mostrar un reporte más detallado
print(classification_report(y_test, y_pred))

# Get probabilities for the positive class (goal)
y_proba = modelo.predict_proba(X_test)[:, 1]

# ROC AUC
roc_auc = roc_auc_score(y_test, y_proba)
print("ROC AUC:", roc_auc)

# Brier score
brier = brier_score_loss(y_test, y_proba)
print("Brier score:", brier)

# Precision-Recall AUC
pr_auc = average_precision_score(y_test, y_proba)
print("PR AUC:", pr_auc)

from sklearn.metrics import confusion_matrix
print(confusion_matrix(y_test, y_pred))


from sklearn.model_selection import cross_val_score
scores = cross_val_score(modelo, X, y, cv=5, scoring='accuracy')
print(scores.mean())



results_df = pd.DataFrame({
    'Metric': ['Accuracy', 'ROC AUC', 'Brier Score', 'PR AUC'],
    'Value': [accuracy, roc_auc, brier, pr_auc]
})

results_df.to_csv("model_performance_metrics.csv", index=False)
