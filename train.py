import json
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from lightgbm import LGBMClassifier
from xgboost import XGBRegressor


BASE_DIR  = Path(__file__).parent
PARAMS    = BASE_DIR / "params"
ARTIFACTS = BASE_DIR / "artifacts"

NUM_FEAT = [
    "ssc_percentage", "hsc_percentage", "degree_percentage", "cgpa",
    "entrance_exam_score", "technical_skill_score", "soft_skill_score",
    "internship_count", "live_projects", "work_experience_months",
    "certifications", "attendance_percentage", "backlogs",
]
CAT_FEAT = ["gender", "extracurricular_activities"]


def _build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_FEAT),
        ("cat", cat_pipe, CAT_FEAT),
    ])


def train_clf(x_train, y_train):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment("Student Placement Classification")

    cfg    = json.load(open(PARAMS / "lgbm-best_clf.json"))
    params = cfg["params"]
    model  = LGBMClassifier(**params)

    pipeline = Pipeline([
        ("preprocessing", _build_preprocessor()),
        ("classifier",    model),
    ])

    with mlflow.start_run() as run:
        mlflow.log_param("model_type", cfg["model_type"])
        mlflow.log_params({
            k: v for k, v in params.items()
        })

        pipeline.fit(x_train, y_train)
        
        joblib.dump(pipeline, ARTIFACTS / "clf_pipeline.pkl")
        mlflow.sklearn.log_model(pipeline, artifact_path="clf_model", registered_model_name="StudentPlacementClassifier")

    print(f"[CLF] Model={cfg['model_type']} | Run ID: {run.info.run_id}")
    return run.info.run_id


def train_reg(x_train, y_train):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    mlflow.set_experiment("Student Salary Regression")

    cfg    = json.load(open(PARAMS / "xgb-best_reg.json"))
    params = cfg["params"]
    model  = XGBRegressor(**params)

    pipeline = Pipeline([
        ("preprocessing", _build_preprocessor()),
        ("regressor",     model),
    ])

    with mlflow.start_run() as run:
        mlflow.log_param("model_type", cfg["model_type"])
        mlflow.log_params({
            k: v for k, v in params.items()
        })

        pipeline.fit(x_train, y_train)
        joblib.dump(pipeline, ARTIFACTS / "reg_pipeline.pkl")
        mlflow.sklearn.log_model(pipeline, artifact_path="reg_model", 
    registered_model_name="StudentSalaryRegressor")

    print(f"[REG] Model={cfg['model_type']} | Run ID: {run.info.run_id}")
    return run.info.run_id
