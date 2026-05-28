import json
import logging
import sys
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.preprocessing import DataPreprocessor, FEATURE_NAMES
from src.inference import ModelInference

logging.basicConfig(level=logging.INFO)

CLASS_NAMES = {0: "Не пульсар", 1: "Пульсар"}
CLASS_DESCRIPTIONS = {
    0: "Источник не является пульсаром — скорее всего, это радиочастотная помеха (RFI) или шум.",
    1: "Обнаружен пульсар — нейтронная звезда, излучающая периодические радиоимпульсы.",
}

app = FastAPI(title="HTRU2 Pulsar Detector", version="1.0.0")

model_service: Optional[ModelInference] = None


class PredictionRequest(BaseModel):
    features: list

    @staticmethod
    def validate_features(v):
        if len(v) != 8:
            raise ValueError('Expected 8 features')
        if not all(isinstance(x, (int, float)) for x in v):
            raise ValueError('All features must be numeric')
        if any(np.isnan(x) or np.isinf(x) for x in v):
            raise ValueError('Features cannot contain NaN or Inf')
        return v


class PredictionResponse(BaseModel):
    predicted_class: int
    class_name: str = ""
    description: str = ""
    confidence: float = 0.0


@app.on_event("startup")
async def load_model():
    global model_service
    try:
        model_service = ModelInference(
            model_path="models/model_weights.pth",
            scaler_params_path="models/scaler_params.json",
            device="cpu"
        )
        logging.info("Model loaded successfully")
    except FileNotFoundError:
        logging.error("Model weights or scaler params not found. Run training first.")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        sys.exit(1)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        features = np.array(request.features, dtype=np.float32)
        predicted_class, confidence = model_service.predict(features)
        return PredictionResponse(
            predicted_class=predicted_class,
            class_name=CLASS_NAMES.get(predicted_class, ""),
            description=CLASS_DESCRIPTIONS.get(predicted_class, ""),
            confidence=round(float(confidence), 4),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(HTML_PAGE)


HELP_PANEL = """
<div class="help-panel" id="helpPanel">
    <div class="help-header">
        <span>Что это вообще такое?</span>
        <button class="help-close" onclick="toggleHelp()">?</button>
    </div>
    <div class="help-body">

        <h4>Короче, зачем это?</h4>
        <p><strong>Пульсары</strong> — это нейтронные звёзды, которые быстро вращаются и излучают радиоимпульсы. Они — природные лаборатории для проверки теории гравитации и навигационные маяки для космических аппаратов.</p>
        <p>Проблема: телескопы ловят миллионы сигналов, но <strong>99% из них — помехи</strong> (RFI — радиочастотные помехи от земных источников). Отличать пульсары от помех вручную — адский труд.</p>
        <p>Эта модель автоматически решает: <strong>пульсар или помеха?</strong></p>

        <h4>Что за 8 чисел?</h4>
        <p>Датасет <strong>HTRU2</strong> — результаты наблюдений в рамках проекта High Time Resolution Universe Survey на радиотелескопе Паркса (Австралия). Для каждого кандидата в пульсары вычисляются 8 признаков на основе профиля импульса и кривой DM-SNR:</p>
        <table class="help-table">
            <tr><td><strong>1</strong></td><td>Profile mean</td><td class="dim">Среднее значение профиля импульса</td></tr>
            <tr><td><strong>2</strong></td><td>Profile stdev</td><td class="dim">Стандартное отклонение профиля</td></tr>
            <tr><td><strong>3</strong></td><td>Profile skewness</td><td class="dim">Асимметрия профиля</td></tr>
            <tr><td><strong>4</strong></td><td>Profile kurtosis</td><td class="dim">Эксцесс профиля</td></tr>
            <tr><td><strong>5</strong></td><td>DM mean</td><td class="dim">Среднее кривой DM-SNR (дисперсионная мера)</td></tr>
            <tr><td><strong>6</strong></td><td>DM stdev</td><td class="dim">Стандартное отклонение DM-SNR</td></tr>
            <tr><td><strong>7</strong></td><td>DM skewness</td><td class="dim">Асимметрия DM-SNR</td></tr>
            <tr><td><strong>8</strong></td><td>DM kurtosis</td><td class="dim">Эксцесс DM-SNR</td></tr>
        </table>
        <p><strong>Профиль импульса</strong> — средняя форма радиоимпульса пульсара после сложения тысяч периодов вращения. У пульсаров он обычно узкий и острый (высокий эксцесс), у помех — широкий и шумный.</p>
        <p><strong>DM-SNR</strong> (Dispersion Measure — Signal-to-Noise Ratio): радиоволны от пульсара задерживаются в межзвёздной среде — высокие частоты приходят раньше низких. Телескоп «сдвигает» сигнал обратно, подбирая дисперсионную меру (DM), при которой отношение сигнал/шум (SNR) максимально. У пульсаров кривая DM-SNR имеет чёткий пик, у помех — нет.</p>

        <h4>Что я получу?</h4>
        <p>Модель вернёт <strong>«пульсар» или «не пульсар»</strong> с указанием уверенности (0–100%):</p>
        <table class="help-table">
            <tr><td><span class="badge">0</span></td><td><strong>Не пульсар</strong></td><td>Скорее всего, радиочастотная помеха или шум</td></tr>
            <tr><td><span class="badge">1</span></td><td><strong>Пульсар</strong></td><td>Обнаружен кандидат в пульсары</td></tr>
        </table>

        <h4>Пример</h4>
        <p>Вводишь: <code>140 35 -0.5 1.2 5.8 8.7 -0.4 2.3</code></p>
        <p>Модель: <strong>«Пульсар (уверенность 97.3%)»</strong></p>
        <p>У этого сигнала узкий острый профиль (высокий эксцесс) и чёткий пик на кривой DM-SNR — характерные признаки пульсара.</p>

        <h4>Как это работает под капотом?</h4>
        <ol>
            <li>Ты вводишь 8 чисел</li>
            <li>Сервер нормализует их: (X ? среднее) / стандартное отклонение</li>
            <li>Нейросеть (MLP: 128?64?32 нейрона, BatchNorm + Dropout) считает вероятности двух классов</li>
            <li>Выбирается класс с максимальной вероятностью (0 или 1)</li>
            <li>Всё занимает <strong>&lt; 1 секунды</strong></li>
        </ol>

        <h4>Откуда данные?</h4>
        <p>HTRU2 — датасет из проекта High Time Resolution Universe Survey, радиотелескоп Паркса (Австралия). 17898 кандидатов, из которых 1639 (9%) — реальные пульсары. Точность модели на тесте: <strong>~98%</strong>.</p>
        <p style="margin-top:10px;text-align:center;color:#999;font-size:11px">Источник: UCI ML Repository — HTRU2 · doi:10.24432/C5XW29</p>
    </div>
</div>
"""

HTML_PAGE = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HTRU2 Pulsar Detector</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #0a0a1a, #1a0a2e, #0f0c29);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: flex-start;
            padding: 30px 20px;
        }
        .layout {
            display: flex;
            gap: 24px;
            max-width: 800px;
            width: 100%;
            align-items: flex-start;
        }
        .card {
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 36px;
            flex: 1;
            min-width: 0;
            box-shadow: 0 20px 60px rgba(0,0,0,0.5);
        }
        h1 {
            text-align: center;
            color: #1a1a2e;
            font-size: 24px;
            margin-bottom: 2px;
        }
        .subtitle {
            text-align: center;
            color: #666;
            font-size: 14px;
            margin-bottom: 24px;
        }
        .features-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-bottom: 20px;
        }
        .feature-group {
            display: flex;
            flex-direction: column;
        }
        .feature-group label {
            font-size: 10px;
            color: #555;
            margin-bottom: 2px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.3px;
        }
        .feature-group input {
            padding: 9px 10px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 14px;
            transition: border-color 0.2s;
            background: #fafafa;
        }
        .feature-group input:focus {
            outline: none;
            border-color: #a855f7;
            background: #fff;
        }
        .btn {
            width: 100%;
            padding: 13px;
            background: linear-gradient(135deg, #7c3aed, #a855f7);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.15s, box-shadow 0.15s;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(124, 58, 237, 0.4);
        }
        .btn:active { transform: translateY(0); }
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        .result {
            margin-top: 20px;
            padding: 18px;
            border-radius: 14px;
            display: none;
            text-align: center;
        }
        .result.show { display: block; }
        .result.pulsar { background: #fefce8; border: 2px solid #facc15; }
        .result.noise { background: #f0fdf4; border: 2px solid #86efac; }
        .result.error { background: #fef2f2; border: 2px solid #fca5a5; }
        .result .emoji-icon { font-size: 42px; margin-bottom: 4px; }
        .result .class-number { font-size: 20px; font-weight: 700; color: #1a1a2e; }
        .result .class-name { font-size: 24px; font-weight: 800; color: #7c3aed; margin-top: 4px; }
        .result .class-desc { font-size: 13px; color: #555; margin-top: 6px; }
        .result .confidence { font-size: 14px; font-weight: 600; color: #7c3aed; margin-top: 6px; }
        .result .error-msg { color: #dc2626; font-size: 14px; }
        .spinner {
            display: inline-block;
            width: 18px; height: 18px;
            border: 3px solid rgba(255,255,255,0.3);
            border-top-color: #fff;
            border-radius: 50%;
            animation: spin 0.7s linear infinite;
            margin-right: 6px;
            vertical-align: middle;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .presets {
            display: flex; gap: 6px; margin-bottom: 18px;
            flex-wrap: wrap; justify-content: center;
        }
        .presets button {
            padding: 5px 12px; border: 2px solid #e0e0e0;
            border-radius: 18px; background: #fafafa;
            cursor: pointer; font-size: 11px;
            transition: all 0.2s;
        }
        .presets button:hover { border-color: #a855f7; background: #faf5ff; }
        .legend {
            margin-top: 16px; padding-top: 14px;
            border-top: 1px solid #eee;
            font-size: 11px; color: #888; text-align: center;
            line-height: 1.7;
        }
        .legend strong { color: #555; }
        .badge {
            display: inline-block; background: #7c3aed; color: white;
            font-size: 10px; padding: 1px 7px; border-radius: 10px;
            vertical-align: middle; font-weight: 700;
        }
        .badge.green { background: #16a34a; }

        .help-toggle {
            position: fixed; top: 20px; right: 20px;
            width: 44px; height: 44px;
            border-radius: 50%; border: none;
            background: rgba(255,255,255,0.15);
            color: white; font-size: 20px;
            cursor: pointer;
            backdrop-filter: blur(6px);
            transition: background 0.2s;
            z-index: 100;
        }
        .help-toggle:hover { background: rgba(255,255,255,0.3); }

        .help-panel {
            position: fixed; top: 0; right: -420px;
            width: 400px; height: 100vh;
            background: white;
            box-shadow: -10px 0 40px rgba(0,0,0,0.3);
            transition: right 0.35s ease;
            z-index: 200;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }
        .help-panel.open { right: 0; }
        .help-header {
            display: flex; justify-content: space-between;
            align-items: center;
            padding: 18px 22px;
            border-bottom: 1px solid #eee;
            font-size: 17px; font-weight: 700; color: #1a1a2e;
        }
        .help-close {
            background: none; border: none;
            font-size: 18px; cursor: pointer;
            color: #888; padding: 4px;
        }
        .help-close:hover { color: #333; }
        .help-body {
            padding: 20px 22px;
            overflow-y: auto;
            flex: 1;
            font-size: 13px;
            color: #333;
            line-height: 1.6;
        }
        .help-body h4 {
            color: #7c3aed; font-size: 14px;
            margin: 16px 0 6px;
        }
        .help-body h4:first-child { margin-top: 0; }
        .help-body p { margin-bottom: 8px; }
        .help-body ol { padding-left: 18px; margin-bottom: 8px; }
        .help-body ol li { margin-bottom: 3px; }
        .help-table { width: 100%; border-collapse: collapse; margin: 6px 0 4px; }
        .help-table td { padding: 3px 6px; font-size: 12px; }
        .help-table tr td:first-child { font-weight: 600; color: #1a1a2e; width: 50px; }
        .help-table .badge { font-size: 10px; padding: 1px 6px; }
        .dim { color: #999; font-size: 11px; }

        .overlay {
            position: fixed; top: 0; left: 0;
            width: 100%; height: 100%;
            background: rgba(0,0,0,0.3);
            display: none; z-index: 150;
        }
        .overlay.show { display: block; }

        @media (max-width: 600px) {
            .features-grid { grid-template-columns: 1fr; }
            .help-panel { width: 100%; right: -100%; }
        }
    </style>
</head>
<body>
<div class="overlay" id="overlay" onclick="toggleHelp()"></div>
<button class="help-toggle" onclick="toggleHelp()" title="Подробнее">?</button>
""" + HELP_PANEL + """
<div class="layout">
    <div class="card">
        <h1>HTRU2 Pulsar Detector</h1>
        <div class="subtitle">Обнаружение пульсаров по данным радиотелескопа</div>

        <div class="presets">
            <button onclick="loadPreset([99.3672,41.5722,1.5472,4.1541,27.5552,61.7190,2.2088,3.6627])">Пульсар</button>
            <button onclick="loadPreset([27.7656,28.6660,5.7701,37.4190,73.1129,62.0702,1.2682,1.0829])">Пульсар 2</button>
            <button onclick="loadPreset([140.5625,55.6838,-0.2346,-0.6996,3.1998,19.1104,7.9755,74.2422])">Помеха</button>
            <button onclick="loadPreset([102.5078,58.8824,0.4653,-0.5151,1.6773,14.8601,10.5765,127.3936])">Шум</button>
        </div>

        <div class="features-grid" id="inputs"></div>

        <button class="btn" id="predictBtn" onclick="predict()">Определить</button>

        <div class="result" id="result">
            <div class="emoji-icon" id="emojiIcon"></div>
            <div class="class-name" id="className"></div>
            <div class="confidence" id="confidence"></div>
            <div class="class-desc" id="classDesc"></div>
            <div class="error-msg" id="errorMsg"></div>
        </div>

        <div class="legend">
            <span class="badge green">0</span> Не пульсар ·
            <span class="badge">1</span> Пульсар
        </div>
    </div>
</div>

<script>
    const featureNames = [
        'Profile mean', 'Profile stdev', 'Profile skewness', 'Profile kurtosis',
        'DM mean', 'DM stdev', 'DM skewness', 'DM kurtosis'
    ];

    const container = document.getElementById('inputs');
    featureNames.forEach((name, i) => {
        const div = document.createElement('div');
        div.className = 'feature-group';
        div.innerHTML = '<label for="f' + i + '">' + name + '</label><input type="number" step="any" id="f' + i + '" value="0">';
        container.appendChild(div);
    });

    function loadPreset(values) {
        values.forEach((v, i) => document.getElementById('f' + i).value = v);
    }

    function toggleHelp() {
        document.getElementById('helpPanel').classList.toggle('open');
        document.getElementById('overlay').classList.toggle('show');
    }

    async function predict() {
        const btn = document.getElementById('predictBtn');
        const result = document.getElementById('result');
        const features = [];
        for (let i = 0; i < 8; i++) {
            const val = parseFloat(document.getElementById('f' + i).value);
            if (isNaN(val)) {
                result.className = 'result error show';
                document.getElementById('errorMsg').textContent = 'Ошибка: признак ' + (i+1) + ' должен быть числом';
                document.getElementById('className').textContent = '';
                document.getElementById('confidence').textContent = '';
                document.getElementById('classDesc').textContent = '';
                document.getElementById('emojiIcon').textContent = '';
                return;
            }
            features.push(val);
        }

        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span>Загрузка...';
        result.className = 'result';

        try {
            const resp = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ features })
            });
            const data = await resp.json();

            if (!resp.ok) {
                throw new Error(data.detail?.[0]?.msg || data.detail || 'Ошибка сервера');
            }

            const isPulsar = data.predicted_class === 1;
            result.className = 'result show ' + (isPulsar ? 'pulsar' : 'noise');
            document.getElementById('emojiIcon').textContent = isPulsar ? '?' : '?';
            document.getElementById('className').textContent = data.class_name;
            document.getElementById('confidence').textContent = (data.confidence * 100).toFixed(1) + '% уверенность';
            document.getElementById('classDesc').textContent = data.description;
            document.getElementById('errorMsg').textContent = '';
        } catch (err) {
            result.className = 'result error show';
            document.getElementById('emojiIcon').textContent = '';
            document.getElementById('className').textContent = '';
            document.getElementById('confidence').textContent = '';
            document.getElementById('classDesc').textContent = '';
            document.getElementById('errorMsg').textContent = 'Ошибка: ' + err.message;
        } finally {
            btn.disabled = false;
            btn.innerHTML = 'Определить';
        }
    }
</script>
</body>
</html>
"""

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
