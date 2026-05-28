# HTRU2 Pulsar Detector

Binary classification of pulsar candidates using MLP (PyTorch) with FastAPI web service and Docker containerization.

## Project Structure

```
.
├── data/               # Dataset files (HTRU_2.csv)
├── models/             # Model artifacts (weights, scaler params, history)
├── src/                # Source code
│   ├── preprocessing.py  # Data loading, normalization, class weights
│   ├── model.py          # MLP architecture
│   ├── train.py          # Training pipeline with CV and baseline comparison
│   ├── inference.py      # Model inference module
│   ├── baseline.py       # Baseline models (Logistic Regression, Random Forest)
│   └── main.py           # FastAPI web service
├── tests/              # Unit and integration tests
├── config.json         # Hyperparameters and paths configuration
├── Dockerfile          # Docker image definition
├── compose.yaml        # Docker Compose with volume mounting
└── requirements.txt    # Python dependencies
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Train Model

```bash
python src/train.py
```

### Run API Locally

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### Run with Docker

```bash
docker compose build
docker compose up
```

### API Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [140.5625, 55.6838, -0.2346, 0.2299, 5.6832, 7.2500, -0.1144, 2.1418]}'
```

Response:
```json
{"predicted_class":1,"class_name":"Пульсар","description":"Обнаружен пульсар — нейтронная звезда, излучающая периодические радиоимпульсы.","confidence":0.973}
```

### Health Check

```bash
curl http://localhost:8000/health
```
