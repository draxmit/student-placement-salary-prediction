import mlflow
import mlflow.sklearn
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score,
    mean_absolute_error, mean_squared_error, r2_score
)
import numpy as np


def evaluate_clf(x_test, y_test, run_id):
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/clf_model")
    preds = model.predict(x_test)
    proba = model.predict_proba(x_test)[:, 1]

    acc  = accuracy_score(y_test, preds)
    f1   = f1_score(y_test, preds, average="binary")
    auc  = roc_auc_score(y_test, proba)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1",       f1)
        mlflow.log_metric("roc_auc",  auc)

    print(f"[CLF] Accuracy={acc:.4f} | F1={f1:.4f} | ROC-AUC={auc:.4f}")
    return acc, f1, auc


def evaluate_reg(x_test, y_test, run_id):
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/reg_model")
    preds = model.predict(x_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2",   r2)

    print(f"[REG] MAE={mae:.4f} | RMSE={rmse:.4f} | R²={r2:.4f}")
    return mae, rmse, r2
