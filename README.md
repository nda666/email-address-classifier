# Email Address Classifier (Generated vs Human)

This project trains a small PyTorch model to classify email addresses as either **generated** (synthetic / machine-made) or **human** (more realistic).

It also exposes the trained model via a **FastAPI** service.

---

## What the project does

- **Data**: `emails.csv` containing rows of `email,label`.
  - `label = 1` → generated
  - `label = 0` → human
- **Model**: character-level embedding + 1D convolution over the _local-part_ (before `@`).
- **Training**: `train.py`
- **Inference (batch)**: `app/predictor.py`
- **API**: `app/main.py` (`POST /predict`)

---

## Requirements

- Python **3.12+**
- Package manager: `uv`

1. Install uv: https://github.com/astral-sh/uv

2. (Recommended) create a `.env` file in the project root:

```bash
API_KEY=your-secret-api-key
MODEL_PATH=email_detector.pth
# Optional
MAX_BATCH_SIZE=1000
```

Notes:

- The API validates the request header `x-api-key`.
- `MODEL_PATH` defaults to `models/email_detector.pth`, but the repository saves the model as `email_detector.pth`.

---

## Generate synthetic data

### Random “generated” emails

```bash
python generate.py --count 200 --format csv --label 1
```

### Random “human-like” emails

```bash
python generate_human.py --count 200 --format csv --label 0
```

Both scripts print results to stdout.

---

## Training

Train using `emails.csv`:

```bash
python train.py
```

Outputs:

- Saves the trained weights to:
  - `email_detector.pth`

---

## Testing locally (CLI)

Run `test.py` to see predictions on a built-in list of sample emails:

```bash
python test.py
```

---

## Run the FastAPI server

Start the server:

```bash
python run.py
```

Then open:

- `GET /` (health check)

---

## API usage

### Authentication

The API requires a header:

- `x-api-key: <API_KEY>`

If the API key is missing/incorrect, you get `401 Invalid API Key`.

### `POST /predict`

**Request body**

```json
{
  "emails": [
    "andi123@gmail.com",
    "_ima8b@gmail.com",
    "avelin_2001@gmail.com",
    "ksajd71239askk@hotmail.com"
  ]
}
```

**Response**

```json
{
  "count": 4,
  "results": [
    { "email": "andi123@gmail.com", "score": 0.000007, "generated": false },
    { "email": "_ima8b@gmail.com", "score": 0.999975, "generated": true },
    { "email": "avelin_2001@gmail.com", "score": 0.0, "generated": false },
    { "email": "ksajd71239askk@hotmail.com", "score": 1.0, "generated": true }
  ]
}
```

**Behavior**

- Returns `400` if `emails` is empty.
- Returns `400` if `len(emails)` exceeds `MAX_BATCH_SIZE`.

### Example cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -H "x-api-key: your-secret-api-key" \
  -d '{"emails":["andi123@gmail.com","_ima8b@gmail.com"]}'
```

---

## Project structure

- `train.py` — training loop and model definition (local copy)
- `test.py` — quick manual inference sanity check
- `generate.py` / `generate_human.py` — synthetic dataset generators
- `app/`
  - `main.py` — FastAPI routes
  - `schema.py` — request models
  - `auth.py` — API key validation
  - `model.py` — model + encode()
  - `predictor.py` — `predict_batch()`
  - `config.py` — environment configuration

---

## Notes / Caveats

- The encoder uses only the **local-part** (`email.split('@')[0]`), lowercased.
- Characters not in `a-z`, `0-9`, `.`, `_`, `-` are encoded as `0`.
- Output is a sigmoid score; threshold is `0.5` for `generated`.
