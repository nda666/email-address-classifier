import os

from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY")

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "models/email_detector.pth"
)

MAX_BATCH_SIZE = int(
    os.getenv(
        "MAX_BATCH_SIZE",
        "1000"
    )
)