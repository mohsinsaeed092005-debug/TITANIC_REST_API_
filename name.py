from __future__ import annotations

import pickle
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn import svm
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

app = FastAPI(title="Titanic Survival Prediction API")

# Allow local frontend dev servers to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------
# Data loading and preprocessing
# -----------------------------
def kaggle_to_lab(
    df: pd.DataFrame,
    survived_col: str = "Survived",
    pclass_col: str = "Pclass",
    sex_col: str = "Sex",
    sibsp_col: str = "SibSp",
    embarked_col: str = "Embarked",
) -> pd.DataFrame:
    pclass_map = {1: "First", 2: "Second", 3: "Third"}
    out = pd.DataFrame()
    out["PClass"] = df[pclass_col].map(pclass_map).fillna("Third")

    sex_series = df[sex_col].astype(str).str.strip()
    if set(sex_series.dropna().unique()).issubset({"0", "1"}):
        out["Gender"] = sex_series.map({"0": "Male", "1": "Female"})
    else:
        out["Gender"] = sex_series.str.title().replace({"M": "Male", "F": "Female"})

    sib = df[sibsp_col].fillna(0).astype(int)
    out["Sibling"] = sib.map({0: "Zero", 1: "One", 2: "Two"}).fillna("Three")

    emb = df[embarked_col].astype(str).str.strip()
    if set(emb.dropna().unique()).issubset({"0", "1", "2"}):
        out["Embarked"] = emb.map(
            {"2": "Southampton", "0": "Cherbourg", "1": "Queenstown"}
        ).fillna("Southampton")
    else:
        out["Embarked"] = emb.map(
            {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
        ).fillna("Southampton")

    if survived_col not in df.columns:
        raise ValueError("Dataset missing 'Survived' column.")

    surv_series = df[survived_col].astype(str).str.strip()
    if set(surv_series.dropna().unique()).issubset({"0", "1"}):
        out["Survived"] = surv_series.map({"1": "Yes", "0": "No"}).fillna("No")
    else:
        out["Survived"] = surv_series.replace({"Yes": "Yes", "No": "No"}).fillna("No")

    return out


def load_dataset() -> tuple[pd.DataFrame, str]:
    candidates = [
        "train.csv",
        "train_and_test2 (1).csv",
        "titanic_train.csv",
        "titanic.csv",
        "sample-data.csv",
    ]

    for p in candidates:
        if Path(p).exists():
            df = pd.read_csv(p)
            if {"PClass", "Gender", "Sibling", "Embarked", "Survived"}.issubset(
                df.columns
            ):
                return df[
                    ["PClass", "Gender", "Sibling", "Embarked", "Survived"]
                ].copy(), p

            cols = {c.lower(): c for c in df.columns}
            surv_col = None
            for key in ("survived", "2urvived"):
                if key in cols:
                    surv_col = cols[key]
                    break

            pclass_col = cols.get("pclass")
            sex_col = cols.get("sex")
            sibsp_col = cols.get("sibsp")
            embarked_col = cols.get("embarked")

            if all([surv_col, pclass_col, sex_col, sibsp_col, embarked_col]):
                return (
                    kaggle_to_lab(
                        df,
                        survived_col=surv_col,
                        pclass_col=pclass_col,
                        sex_col=sex_col,
                        sibsp_col=sibsp_col,
                        embarked_col=embarked_col,
                    ),
                    p,
                )

    raise FileNotFoundError(
        "No dataset found. Put Kaggle train.csv or sample-data.csv in this folder."
    )


# -----------------------------
# Model training and persistence
# -----------------------------
MODEL_FILE = Path("svc_trained_model.pkl")
ENCODER_FILES = {
    "PClass": Path("pclass_encoder.pkl"),
    "Gender": Path("gender_encoder.pkl"),
    "Sibling": Path("sibling_encoder.pkl"),
    "Embarked": Path("embarked_encoder.pkl"),
    "Survived": Path("survived_encoder.pkl"),
}

EXPECTED_CATEGORIES = {
    "PClass": {"First", "Second", "Third"},
    "Gender": {"Male", "Female"},
    "Sibling": {"Zero", "One", "Two", "Three"},
    "Embarked": {"Cherbourg", "Southampton", "Queenstown"},
}


def train_and_save() -> dict:
    data, source = load_dataset()

    # Train label encoders
    pclass_enc = LabelEncoder().fit(data["PClass"].astype(str))
    gender_enc = LabelEncoder().fit(data["Gender"].astype(str))
    sibling_enc = LabelEncoder().fit(data["Sibling"].astype(str))
    embarked_enc = LabelEncoder().fit(data["Embarked"].astype(str))
    survived_enc = LabelEncoder().fit(data["Survived"].astype(str))

    with open(ENCODER_FILES["PClass"], "wb") as f:
        pickle.dump(pclass_enc, f)
    with open(ENCODER_FILES["Gender"], "wb") as f:
        pickle.dump(gender_enc, f)
    with open(ENCODER_FILES["Sibling"], "wb") as f:
        pickle.dump(sibling_enc, f)
    with open(ENCODER_FILES["Embarked"], "wb") as f:
        pickle.dump(embarked_enc, f)
    with open(ENCODER_FILES["Survived"], "wb") as f:
        pickle.dump(survived_enc, f)

    # Encode data
    encoded = data.copy()
    encoded["PClass"] = pclass_enc.transform(encoded["PClass"].astype(str))
    encoded["Gender"] = gender_enc.transform(encoded["Gender"].astype(str))
    encoded["Sibling"] = sibling_enc.transform(encoded["Sibling"].astype(str))
    encoded["Embarked"] = embarked_enc.transform(encoded["Embarked"].astype(str))
    encoded["Survived"] = survived_enc.transform(encoded["Survived"].astype(str))

    train_df, test_df = train_test_split(
        encoded, test_size=0.2, random_state=0, shuffle=True
    )
    x_train = train_df.drop(columns=["Survived"], errors="ignore")
    y_train = train_df["Survived"]
    x_test = test_df.drop(columns=["Survived"], errors="ignore")
    y_test = test_df["Survived"]

    svc_model = svm.SVC(gamma="auto", random_state=0)
    svc_model.fit(x_train, np.ravel(y_train))

    model_predictions = svc_model.predict(x_test)
    acc = float(accuracy_score(y_test, model_predictions))

    pickle.dump(svc_model, open(MODEL_FILE, "wb"))

    return {
        "dataset": source,
        "accuracy": round(acc, 4),
    }


def load_encoders() -> dict:
    encoders = {}
    for key, path in ENCODER_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing encoder file: {path.name}")
        with open(path, "rb") as f:
            encoders[key] = pickle.load(f)
    return encoders


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model file not found.")
    return pickle.load(open(MODEL_FILE, "rb"))


def ensure_model_ready() -> dict:
    if MODEL_FILE.exists() and all(p.exists() for p in ENCODER_FILES.values()):
        try:
            encoders = load_encoders()
            for key, expected in EXPECTED_CATEGORIES.items():
                if key in encoders and not expected.issubset(
                    set(encoders[key].classes_)
                ):
                    raise ValueError(f"Encoder {key} missing labels.")
            return {"status": "ready", "message": "Model and encoders already exist."}
        except Exception:
            pass
    info = train_and_save()
    return {"status": "trained", "message": "Model trained and saved.", **info}


# -----------------------------
# API schema
# -----------------------------
class PredictInput(BaseModel):
    PClass: Literal["First", "Second", "Third"] = Field(...)
    Gender: Literal["Male", "Female"] = Field(...)
    Sibling: Literal["Zero", "One", "Two", "Three"] = Field(...)
    Embarked: Literal["Cherbourg", "Southampton", "Queenstown"] = Field(...)


class PredictOutput(BaseModel):
    prediction: Literal["SURVIVED", "NOT SURVIVED"]
    prediction_label: str


# -----------------------------
# API endpoints
# -----------------------------
@app.get("/health")
def health():
    ready = MODEL_FILE.exists() and all(p.exists() for p in ENCODER_FILES.values())
    return {"ok": True, "model_ready": ready}


@app.post("/train")
def train():
    try:
        info = train_and_save()
        return {"ok": True, **info}
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/predict", response_model=PredictOutput)
def predict(payload: PredictInput):
    try:
        ensure_model_ready()
        encoders = load_encoders()
        model = load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    df = pd.DataFrame([payload.model_dump()])

    try:
        df["PClass"] = encoders["PClass"].transform(df["PClass"].astype(str))
        df["Gender"] = encoders["Gender"].transform(df["Gender"].astype(str))
        df["Sibling"] = encoders["Sibling"].transform(df["Sibling"].astype(str))
        df["Embarked"] = encoders["Embarked"].transform(df["Embarked"].astype(str))
    except ValueError as e:
        allowed = {
            key: list(encoders[key].classes_)
            for key in ("PClass", "Gender", "Sibling", "Embarked")
        }
        raise HTTPException(
            status_code=400,
            detail={"error": str(e), "allowed_labels": allowed},
        ) from e

    pred_numeric = model.predict(df)[0]
    pred_label = encoders["Survived"].inverse_transform([pred_numeric])[0]

    prediction = "SURVIVED" if str(pred_numeric) == "1" or pred_label == "Yes" else "NOT SURVIVED"
    return {"prediction": prediction, "prediction_label": str(pred_label)}
