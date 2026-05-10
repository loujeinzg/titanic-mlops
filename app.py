from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd

from model_pipeline import preprocess_data, load_model

app = FastAPI()

bundle = load_model()
model = bundle["model"]
expected_features = bundle["features"]


class TitanicInput(BaseModel):
    Pclass: int
    Sex: str
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    Embarked: str


@app.get("/")
def home():
    return {"message": "API Titanic fonctionne 🚀"}


@app.post("/predict")
def predict(data: TitanicInput):
    try:
        df = pd.DataFrame([data.dict()])
        df = preprocess_data(df)

        for col in expected_features:
            if col not in df.columns:
                df[col] = 0

        df = df[expected_features]

        prediction = model.predict(df)

        return {
            "prediction": int(prediction[0]),
            "result": "Survived" if int(prediction[0]) == 1 else "Did not survive"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))