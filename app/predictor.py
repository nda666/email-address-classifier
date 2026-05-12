import torch

from app.model import (
    EmailDetector,
    encode
)

from app.config import MODEL_PATH

device = torch.device("cpu")

model = EmailDetector()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.eval()

def predict_batch(emails):

    encoded = [
        encode(email)
        for email in emails
    ]

    x = torch.tensor(
        encoded,
        dtype=torch.long
    )

    with torch.no_grad():

        pred = model(x)

        probs = torch.sigmoid(pred)

    results = []

    for email, score in zip(
        emails,
        probs.tolist()
    ):

        results.append({
            "email": email,
            "score": round(score, 6),
            "generated": score > 0.5
        })

    return results