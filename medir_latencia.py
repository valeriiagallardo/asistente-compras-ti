"""Mide la latencia de la API ENCENDIDA (paso 14: evidencia para el PDF).

Correr:  ./api.sh   (en otra terminal)
         .venv/bin/python medir_latencia.py

Manda 100 mensajes de texto y 20 con foto a /agent/step.
Guarda cada petición en reports/evidencias/latencias.csv y muestra p50/p95.
"""
import base64
import csv
import os
import time

import numpy as np
import requests

from agent import rutas

API = os.environ.get("API_URL", "http://localhost:5050")

TEXTOS = ["Hola buenos dias", "Estatus de mi PO 4521", "cuando llegan las charolas",
          "cotizar patch cords panduit", "gracias hasta luego"]
FOTOS = sorted(rutas.IMAGENES.glob("*.png"))


def medir(tipo: str, cuerpo: dict) -> dict:
    inicio = time.perf_counter()
    r = requests.post(f"{API}/agent/step", json=cuerpo, timeout=30)
    ms = (time.perf_counter() - inicio) * 1000
    return {"tipo": tipo, "http": r.status_code, "intencion": r.json().get("intencion"), "ms": round(ms, 2)}


filas = [medir("texto", {"texto": TEXTOS[i % len(TEXTOS)]}) for i in range(100)]
for i in range(20):
    foto = FOTOS[i % len(FOTOS)]
    b64 = base64.b64encode(foto.read_bytes()).decode()
    filas.append(medir("foto", {"texto": "revisa la foto", "imagen_base64": b64}))

salida = rutas.EVIDENCIAS / "latencias.csv"
with open(salida, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=filas[0].keys())
    w.writeheader()
    w.writerows(filas)

print(f"{'tipo':6} {'n':>4} {'p50 ms':>8} {'p95 ms':>8} {'máx ms':>8} {'errores':>8}")
for tipo in ("texto", "foto"):
    ms = [f["ms"] for f in filas if f["tipo"] == tipo]
    err = sum(f["http"] != 200 for f in filas if f["tipo"] == tipo)
    print(f"{tipo:6} {len(ms):>4} {np.percentile(ms, 50):>8.1f} {np.percentile(ms, 95):>8.1f} {max(ms):>8.1f} {err:>8}")
print("Guardado en", salida.relative_to(rutas.RAIZ))
