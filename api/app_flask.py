"""API REST (Flask): expone el agente por HTTP.

Correr (desde proyecto/):  .venv/bin/python api/app_flask.py
Escucha en http://localhost:5000

Endpoints:
  GET  /health        → ¿está viva?
  GET  /metrics       → conteo de peticiones, errores y latencia (monitoreo)
  POST /infer/nlp     → {"texto": "..."}                 solo texto
  POST /infer/vision  → {"imagen_base64": "..."}         solo imagen
  POST /agent/step    → {"texto": "...", "imagen_base64": "..."}  agente completo
"""
import base64
import binascii
import io
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Para que "import agent" funcione aunque corras: python api/app_flask.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

from agent.agente import logger, obtener_agente

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB máx. por petición
INICIO = time.time()
agente = obtener_agente()  # se carga UNA vez al arrancar

# Calentamiento: carga ResNet50 y hace UNA predicción falsa al arrancar.
# Si no, la primera foto del usuario tarda 1–2 s (TF prepara su grafo).
agente.clasificar_imagen(np.zeros((224, 224, 3), dtype=np.uint8))

# Contadores en memoria (se reinician si reinicias la API)
STATS = {"peticiones": 0, "errores": 0, "latencias_ms": []}


class EntradaInvalida(Exception):
    """Error del usuario (→ HTTP 400), no del servidor."""


def leer_imagen(b64: str) -> np.ndarray:
    """base64 → array RGB. Si no es imagen, error claro."""
    try:
        if "," in b64:  # acepta 'data:image/png;base64,....'
            b64 = b64.split(",", 1)[1]
        img = Image.open(io.BytesIO(base64.b64decode(b64, validate=True)))
        return np.array(img.convert("RGB"))
    except (binascii.Error, ValueError, UnidentifiedImageError):
        raise EntradaInvalida("La imagen no es válida (se espera PNG o JPG en base64).")


def responder(resultado: dict, inicio: float):
    """Agrega latencia total, cuenta y responde con el código HTTP correcto."""
    ms = round((time.perf_counter() - inicio) * 1000, 2)
    STATS["peticiones"] += 1
    STATS["latencias_ms"].append(ms)
    resultado["latencia_api_ms"] = ms
    if resultado.get("status") == "error":
        STATS["errores"] += 1
        return jsonify(resultado), 422  # 422 = entendí, pero no se puede procesar
    return jsonify(resultado), 200


def cuerpo_json() -> dict:
    datos = request.get_json(silent=True)
    if not isinstance(datos, dict):
        raise EntradaInvalida("El cuerpo debe ser JSON, por ejemplo {\"texto\": \"hola\"}.")
    return datos


# ---------------- Endpoints ----------------
@app.get("/health")
def health():
    return jsonify({"status": "healthy", "uptime_s": round(time.time() - INICIO, 1)})


@app.get("/metrics")
def metrics():
    lat = STATS["latencias_ms"]
    return jsonify({
        "peticiones": STATS["peticiones"],
        "errores": STATS["errores"],
        "p50_ms": round(float(np.percentile(lat, 50)), 2) if lat else None,
        "p95_ms": round(float(np.percentile(lat, 95)), 2) if lat else None,
    })


@app.post("/infer/nlp")
def infer_nlp():
    inicio = time.perf_counter()
    texto = str(cuerpo_json().get("texto", "")).strip()
    if not texto:
        raise EntradaInvalida("El campo 'texto' es obligatorio.")
    return responder(agente.percibir_y_razonar(texto), inicio)


@app.post("/infer/vision")
def infer_vision():
    inicio = time.perf_counter()
    b64 = cuerpo_json().get("imagen_base64")
    if not b64:
        raise EntradaInvalida("El campo 'imagen_base64' es obligatorio.")
    return responder(agente.percibir_y_razonar("revisar imagen", imagen_rgb=leer_imagen(b64)), inicio)


@app.post("/agent/step")
def agent_step():
    inicio = time.perf_counter()
    datos = cuerpo_json()
    texto = str(datos.get("texto", "")).strip()
    b64 = datos.get("imagen_base64")
    imagen = leer_imagen(b64) if b64 else None  # imagen mala → 400 claro (antes se ignoraba)
    if not texto and imagen is None:
        raise EntradaInvalida("Envía 'texto', 'imagen_base64' o ambos.")
    return responder(agente.percibir_y_razonar(texto, imagen_rgb=imagen), inicio)


# ---------------- Errores: siempre JSON, nunca HTML ni traceback ----------------
@app.errorhandler(EntradaInvalida)
def err_400(e):
    STATS["peticiones"] += 1
    STATS["errores"] += 1
    logger.warning("400 | %s %s | %s", request.method, request.path, e)
    return jsonify({"status": "error", "respuesta": str(e)}), 400


@app.errorhandler(413)
def err_413(e):
    return jsonify({"status": "error", "respuesta": "La imagen pesa más de 8 MB."}), 413


@app.errorhandler(404)
def err_404(e):
    return jsonify({"status": "error", "respuesta": f"No existe la ruta {request.path}."}), 404


@app.errorhandler(Exception)
def err_500(e):
    logger.exception("500 | %s %s", request.method, request.path)
    return jsonify({"status": "error", "respuesta": "Error interno del servidor."}), 500


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=puerto, debug=False)
