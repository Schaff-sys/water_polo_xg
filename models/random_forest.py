from sklearn.ensemble import RandomForestClassifier  # for classification
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from pathlib import Path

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
datos_df = pd.read_sql_query(text("SELECT * FROM modelcleaneddataall;"), con=engine)


# Definir las características (X) y la variable objetivo (y)
X = datos_df.drop(columns=['shot_isGoal'])
y = datos_df['shot_isGoal']

# Dividir los datos en conjunto de entrenamiento y prueba (80% entrenamiento, 20% prueba)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

rf = RandomForestClassifier(n_estimators=500, random_state=42)
calibrated_rf = CalibratedClassifierCV(rf, method='isotonic', cv=5)
calibrated_rf.fit(X_train_scaled, y_train)

y_proba_cal = calibrated_rf.predict_proba(X_test_scaled)[:,1]
from sklearn.metrics import accuracy_score, classification_report

y_pred = (y_proba_cal >= 0.5).astype(int)  # threshold at 0.5

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

# Get probabilities for the positive class (goal)
y_proba = calibrated_rf.predict_proba(X_test)[:, 1]

# ROC AUC
roc_auc = roc_auc_score(y_test, y_proba)
print("ROC AUC:", roc_auc)

# Brier score
brier = brier_score_loss(y_test, y_proba)
print("Brier score:", brier)

# Precision-Recall AUC
pr_auc = average_precision_score(y_test, y_proba)
print("PR AUC:", pr_auc)




