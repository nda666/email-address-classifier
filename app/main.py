from fastapi import FastAPI
from fastapi import Header
from fastapi import HTTPException

from app.schema import PredictRequest

from app.auth import (
    validate_api_key
)

from app.predictor import (
    predict_batch
)

from app.config import (
    MAX_BATCH_SIZE
)

app = FastAPI()

@app.get("/")
def home():

    return {
        "status": "ok"
    }

@app.post("/predict")
def predict(
    payload: PredictRequest,
    x_api_key: str = Header(None)
):

    validate_api_key(x_api_key)

    emails = payload.emails

    if len(emails) == 0:

        raise HTTPException(
            status_code=400,
            detail="emails empty"
        )

    if len(emails) > MAX_BATCH_SIZE:

        raise HTTPException(
            status_code=400,
            detail=(
                f"max "
                f"{MAX_BATCH_SIZE} emails"
            )
        )

    results = predict_batch(
        emails
    )

    return {
        "count": len(results),
        "results": results
    }