import sys
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent

from data_ingestion import ingest_data
from train import train_clf, train_reg, NUM_FEAT, CAT_FEAT
from evaluate import evaluate_clf, evaluate_reg

SEED          = 42
CLF_TARGET    = "placement_status"
REG_TARGET    = "salary_package_lpa"
F_ONE_THRESHOLD = 0.80
REG_THRESHOLD = 5.0


def run_pipeline():
    print("=" * 50)
    print("Step 1: Data Ingestion")
    ingest_data()

    df = pd.read_csv(BASE_DIR / "ingested" / "data/student_placement_salary.csv")
    df.drop(columns=["student_id"], inplace=True, errors="ignore")

    features = NUM_FEAT + CAT_FEAT

    print("\nStep 2a: Classification Training")
    X_clf = df[features]
    y_clf = df[CLF_TARGET]

    X_clf_tr, X_clf_te, y_clf_tr, y_clf_te = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=SEED, stratify=y_clf
    )
    clf_run_id = train_clf(X_clf_tr, y_clf_tr)

    print("Step 3a: Classification Evaluation")
    acc, f1, auc = evaluate_clf(X_clf_te, y_clf_te, clf_run_id)

    if f1 >= F_ONE_THRESHOLD:
        print(f"[CLF] Approved (F1 {f1:.4f} >= {F_ONE_THRESHOLD})")
    else:
        print(f"[CLF] Rejected (F1 {f1:.4f} < {F_ONE_THRESHOLD})")

    print("\nStep 2b: Regression Training")
    X_reg = df[features]
    y_reg = df[REG_TARGET]

    X_reg_tr, X_reg_te, y_reg_tr, y_reg_te = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=SEED
    )
    reg_run_id = train_reg(X_reg_tr, y_reg_tr)

    print("Step 3b: Regression Evaluation")
    mae, rmse, r2 = evaluate_reg(X_reg_te, y_reg_te, reg_run_id)

    if rmse <= REG_THRESHOLD:
        print(f"[REG] Approved (RMSE {rmse:.4f} <= {REG_THRESHOLD})")
    else:
        print(f"[REG] Rejected (RMSE {rmse:.4f} > {REG_THRESHOLD})")

    print("=" * 50)


if __name__ == "__main__":
    run_pipeline()
