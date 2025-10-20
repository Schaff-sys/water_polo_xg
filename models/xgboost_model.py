import os
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, accuracy_score
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
from scikeras.wrappers import KerasClassifier
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
from sklearn.linear_model import LogisticRegression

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


# 🎯 Define features and target
X = datos_df.drop(columns=['shot_isGoal'])
y = datos_df['shot_isGoal']


# ✂️ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ⚙️ Define and train XGBoost model
model = XGBClassifier(
    colsample_bytree=0.8,
    learning_rate=0.1,
    max_depth=7,
    n_estimators=50,
    scale_pos_weight=1.5872193436960276,
    subsample=0.8,
    use_label_encoder=False,
    eval_metric='aucpr'
)

model.fit(X_train, y_train)

print(X_train.dtypes)

def build_nn_model():
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        Dropout(0.3),
        Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        Dropout(0.3),
        Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        Dropout(0.3),
        Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=0.0005), 
                  loss='binary_crossentropy', 
                  metrics=['AUC'])
    return model

lr_schedule = ReduceLROnPlateau(monitor='val_loss', 
                                factor=0.5, 
                                patience=5, 
                                verbose=1)

early_stop = EarlyStopping(monitor='val_loss', 
                           patience=10, 
                           restore_best_weights=True, 
                           verbose=1)

nn_clf = KerasClassifier(model=build_nn_model, 
                         validation_split=0.2,
                         epochs=75, 
                         batch_size=32, 
                         callbacks=[early_stop, lr_schedule],
                         verbose=1)


nn_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler()),
    ('nn', nn_clf)
])

nn_pipeline.fit(X_train, y_train)

# 📊 Make predictions on test set
y_probs = model.predict_proba(X_test)[:, 1]
pred_train_1 = nn_pipeline.predict_proba(X_test)[:, 1]

# 📈 Performance metrics
roc_auc = roc_auc_score(y_test, y_probs)
score = brier_score_loss(y_test, y_probs)
loss = log_loss(y_test, y_probs)

roc_auc1 = roc_auc_score(y_test, pred_train_1)
score1 = brier_score_loss(y_test, pred_train_1)
loss1 = log_loss(y_test, pred_train_1)


print(f"XGBoost ROC AUC: {roc_auc:.4f}")
print(f"XGBoost Brier Score: {score}")
print(f"XGBoost Log Loss: {loss}")

print(f"NN ROC AUC: {roc_auc1:.4f}")
print(f"NN Brier Score: {score1}")
print(f"NN Log Loss: {loss1}")

# Get out-of-fold predictions for model_a and model_b on training data
oof_preds_a = cross_val_predict(model, X_train, y_train, cv=5, method='predict_proba')[:, 1]
oof_preds_b = cross_val_predict(nn_pipeline, X_train, y_train, cv=5, method='predict_proba')[:, 1]

# Stack out-of-fold predictions as meta features for training meta model
X_meta_train = np.column_stack((oof_preds_a, oof_preds_b))

# Train meta learner on stacked features
meta_model = LogisticRegression()
meta_model.fit(X_meta_train, y_train)

# Prepare test data for meta model
preds_a_test = model.predict_proba(X_test)[:, 1]
preds_b_test = nn_pipeline.predict_proba(X_test)[:, 1]
X_meta_test = np.column_stack((preds_a_test, preds_b_test))

# Meta model makes final prediction
final_preds = meta_model.predict(X_meta_test)

# Evaluate
print("Accuracy of Model A:", accuracy_score(y_test, model.predict(X_test)))
print("Accuracy of Model B:", accuracy_score(y_test, nn_pipeline.predict(X_test)))
print("Accuracy of Meta Model:", accuracy_score(y_test, final_preds))

roc_aucfinal = roc_auc_score(y_test, final_preds)
scorefinal = brier_score_loss(y_test, final_preds)
lossfinal = log_loss(y_test, final_preds)


print(f"XGBoost ROC AUC: {roc_aucfinal:.4f}")
print(f"XGBoost Brier Score: {scorefinal}")
print(f"XGBoost Log Loss: {lossfinal}")





