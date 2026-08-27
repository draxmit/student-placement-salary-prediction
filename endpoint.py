from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI()

BASE_DIR = Path(__file__).parent
clf_model = joblib.load(BASE_DIR / 'artifacts/clf_pipeline.pkl')
reg_model = joblib.load(BASE_DIR / 'artifacts/reg_pipeline.pkl')

class Student(BaseModel):
    ssc_percentage: int
    hsc_percentage: int
    degree_percentage: int
    cgpa: float
    entrance_exam_score: int
    technical_skill_score: int
    soft_skill_score: int
    internship_count: int
    live_projects: int
    work_experience_months: int
    certifications: int
    attendance_percentage: int
    backlogs: int
    gender: str
    extracurricular_activities: str

@app.get("/")
def read_root():
    return {"message": "Welcome to the Student Placement & Salary Prediction API"}

@app.post('/predict/placement')
def predict_placement(student: Student):
    data = student.model_dump()
    df_features = pd.DataFrame([data])
    
    prediction = clf_model.predict(df_features)
    probability = clf_model.predict_proba(df_features)[0][1]
    
    pred_class = int(prediction[0])
    label = "Placed" if pred_class == 1 else "Not Placed"
    
    return {
        'placement_status': pred_class,
        'label': label,
        'probability': float(probability)
    }

@app.post('/predict/salary')
def predict_salary(student: Student):
    data = student.model_dump()
    df_features = pd.DataFrame([data])
    
    prediction = reg_model.predict(df_features)
    salary = max(0.0, float(prediction[0]))
    
    return {
        'salary_package_lpa': salary
    }
