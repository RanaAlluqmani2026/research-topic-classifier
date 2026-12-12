"""HTTP API for the trained title classifier."""
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from server.train import SERVER, UNCERTAIN_GAP


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = SERVER / "classifier.joblib"
    if not path.is_file():
        raise RuntimeError("Run python server/train.py from the project root before starting the API.")
    app.state.artifact = joblib.load(path)
    yield


app = FastAPI(title="Research Topic Classifier", lifespan=lifespan)


class PredictionInput(BaseModel):
    title: str = Field(min_length=10, max_length=350, pattern=r"\S")


@app.get("/examples")
def examples(request: Request):
    return request.app.state.artifact["examples"]


@app.post("/predict")
def predict(payload: PredictionInput, request: Request):
    model = request.app.state.artifact["model"]
    title = payload.title.strip()
    scores = model.predict_proba([title])[0]
    ranking = sorted(zip(model.classes_.tolist(), scores.tolist()), key=lambda item: item[1], reverse=True)
    gap = ranking[0][1] - ranking[1][1]
    known_terms = int(model.named_steps["tfidfvectorizer"].transform([title]).nnz)
    return {
        "prediction": ranking[0][0] if known_terms else None,
        "scores": [{"topic": topic, "score": score} for topic, score in ranking],
        "gap": gap,
        "limited_evidence": known_terms < 3,
        "close_scores": gap < UNCERTAIN_GAP,
    }
