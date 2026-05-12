from pydantic import BaseModel
from typing import List

class PredictRequest(BaseModel):

    emails: List[str]