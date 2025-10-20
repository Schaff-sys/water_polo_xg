import os
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, accuracy_score
from xgboost import XGBClassifier
from scipy.stats import randint
import numpy as np
import xgboost as xgb
from dotenv import load_dotenv
from pathlib import Path
from sqlalchemy import create_engine, text
import optuna
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression

# Environment Setup
# -------------------
env_path = Path(__file__).resolve().parent.parent / ".env"

print("Loading environment variables from:", env_path)
load_dotenv(dotenv_path=env_path, override=True)

db_user = os.getenv("db_user")
db_password = os.getenv("db_password")
db_host = os.getenv("db_host")
db_port = os.getenv("db_port")
db_name = os.getenv("db_name")


if not all([db_user, db_password, db_host, db_port, db_name]):
        raise ValueError("Variables de entorno incompletas.")

engine = create_engine(f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}")

## Loading and adjusting data
# Read the entire table into a DataFrame
df = pd.read_sql("SELECT * FROM modelcleaneddataall;", con=engine)

df['shot_angle_sin'] = np.sin(np.radians(df['angulo_disparo']))
df['shot_angle_cos'] = np.cos(np.radians(df['angulo_disparo']))

# Example: split field into 3 horizontal zones (left, center, right)
df['zone_x'] = pd.cut(df['shot_locationX'], bins=[0, 33, 66, 100], labels=['left', 'center', 'right'])

# Similarly, vertical zones if relevant
df['zone_y'] = pd.cut(df['shot_locationY'], bins=[0, 33, 66, 100], labels=['bottom', 'middle', 'top'])
df['dist_angle_interaction'] = df['distance_to_goal'] * df['shot_angle_cos']  # or sin

# Assuming period length in seconds (e.g. 900 for 15 min)
period_length = 480

df['period_number'] = df[['is_firstperiod', 'is_secondperiod', 'is_thirdperiod', 'is_fourthperiod', 'is_overtime']].idxmax(axis=1)
period_map = {
    'is_firstperiod': 1,
    'is_secondperiod': 2,
    'is_thirdperiod': 3,
    'is_fourthperiod': 4,
    'is_overtime': 5
}
df['period_num'] = df['period_number'].map(period_map)

# Normalized shot time within period
df['time_in_period'] = df['timeadjusted'] - (df['period_num'] - 1) * period_length
df['time_norm_period'] = df['time_in_period'] / period_length

clutch_threshold_seconds = 300  # last 5 min
df['is_clutch_time'] = (df['time_in_period'] >= period_length - clutch_threshold_seconds).astype(int)

df['distance_sq'] = df['distance_to_goal'] ** 2
df['log_distance'] = np.log1p(df['distance_to_goal'])
df['log_time_between_shots'] = np.log1p(df['time_between_shots'])


# Convert to categorical
df['lado_derecho'] = df['lado_derecho'].astype('int')

df = pd.get_dummies(df, columns=['zone_x', 'zone_y', 'period_number'], drop_first=True)

# 🎯 Define features and target
X = df.drop(columns=['shot_isGoal'])
y = df['shot_isGoal']

# ✂️ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "gamma": trial.suggest_int("gamma", 0, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 6),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 5.0),
        "eval_metric": "auc",   # importante para clasificación
        "use_label_encoder": False
    }
    model = XGBClassifier(**params)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)

    return np.mean(scores)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)

print("Best hyperparameters:", study.best_params)
print("Best ROC AUC:", study.best_value)

# Define hyperparameter ranges
best_model = XGBClassifier(**study.best_params)
best_model.fit(X_train, y_train)

# 📊 Make predictions on test set
y_probs = best_model.predict_proba(X_test)[:, 1]

# assumes y_shot (0/1), y_pred_proba (array of per-shot probabilities), game_id per shot

calibrator = IsotonicRegression(out_of_bounds='clip')
calibrator.fit(y_probs, y_test)
y_pred_cal = calibrator.transform(y_probs)

# 📈 Performance metrics
roc_auc = roc_auc_score(y_test, y_probs)
score = brier_score_loss(y_test, y_probs)
loss = log_loss(y_test, y_probs)
accuracy = accuracy_score(y_test, y_probs.round())


print(f"XGBoost ROC AUC: {roc_auc:.4f}")
print(f"XGBoost Brier Score: {score}")
print(f"XGBoost Log Loss: {loss}")
print(f"XGBoost Accuracy: {accuracy:.4f}")

# X_entero = todas las columnas que usaste para entrenar tu modelo
X_entero = df.drop(columns=['shot_isGoal'])  # si tu target se llama así
# Predict probabilidades de gol para cada tiro
raw_probs = best_model.predict_proba(X_entero)[:, 1]  # columna 1 = probabilidad de gol
df['xG'] = calibrator.transform(raw_probs)

# observed goals per game
goals_per_game = df.groupby('matchId')["shot_isGoal"].sum()

# predicted xG per game
xg_per_game = df.groupby('matchId')["xG"].sum()

print("Mean observed goals/game:", goals_per_game.mean())
print("Mean predicted xG/game:", xg_per_game.mean())

df['score'] = pd.to_numeric(df['shot_isGoal'], errors='coerce')
df['score_cumulative'] = df.groupby(['matchId', 'team_id'])['score'].cumsum()


df_entire = pd.read_sql("SELECT * FROM mergeddatabasesall;", con=engine)


df_entire = df_entire.merge(
    df[['matchId', 'team_id', 'game_time_seconds', 'xG', 'score_cumulative']],
    on=['matchId', 'team_id', 'game_time_seconds'],
    how='left'
)

# Asegúrate de tener columnas de identificación de partido y equipo
# matchId = partido, team_id = equipo
df_entire['xG_cumulative'] = df_entire.groupby(['matchId', 'team_id'])['xG'].cumsum()

df_entire['xG_difference'] = df_entire['xG_cumulative'] - df_entire['score_cumulative']








df_entire.to_csv('final_model_output_with_xG.csv', index=False)