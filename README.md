# Student Placement & Salary Prediction

An end-to-end machine learning project that predicts student placement outcomes and estimates salary packages from structured profile data.

## Highlights

- Reproducible data ingestion and preprocessing
- LightGBM classification for placement status
- XGBoost regression for salary estimation
- Evaluation workflow with experiment tracking
- Streamlit and FastAPI interfaces for local inference

## Repository Layout

`data/` contains the sample dataset, `notebooks/` contains the exploratory analysis, and the root Python modules provide ingestion, training, evaluation, pipeline, API, and UI workflows. Generated artifacts are intentionally ignored by Git.

## Run Locally

```bash
pip install -r requirements.txt
python pipeline.py
streamlit run streamlit_app.py
uvicorn endpoint:app --reload
```

The API frontend can be started with `streamlit run api_app.py` after the endpoint is running.
