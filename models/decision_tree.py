import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn import tree
import matplotlib.pyplot as plt
import os  
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from pathlib import Path
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score


# 1. Cargar los datos
# 📂 Load dataset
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
df = pd.read_sql_query("SELECT * FROM modelcleaneddataall;", con=engine)

# 2. Dividir los datos en características (X) y objetivo (y)
X = df.drop(columns=['shot_isGoal'])  # Características
y = df['shot_isGoal']  # Variable objetivo

# 3. Dividir en conjunto de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Crear el modelo de árbol de decisiones
modelo = DecisionTreeClassifier(random_state=42)

# 5. Entrenar el modelo
modelo.fit(X_train, y_train)

# 6. Hacer predicciones en el conjunto de prueba
y_pred = modelo.predict(X_test)

# 7. Evaluar el modelo
print(f"Precisión: {accuracy_score(y_test, y_pred)}")
print(classification_report(y_test, y_pred))

# 8. Visualizar el árbol de decisiones (opcional)
plt.figure(figsize=(12, 8))
tree.plot_tree(modelo, filled=True, feature_names=X.columns, class_names=['0', '1'])
plt.show()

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

# 9. Matriz de confusión
print("Matriz de Confusión:")
print(confusion_matrix(y_test, y_pred))

# 10. AUC
print(f"AUC: {roc_auc_score(y_test, modelo.predict_proba(X_test)[:, 1])}")

from sklearn.metrics import confusion_matrix

print("Matriz de Confusión:")
print(confusion_matrix(y_test, y_pred))
