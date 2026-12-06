# 🔌 Asistente Compras TI · Cómo correrlo local

Todo desde la carpeta `proyecto/`.

| # | Qué | Comando |
|---|---|---|
| 1 | Instalar (una vez) | `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` |
| 2 | Entrenar (13 s) | `.venv/bin/python entrenar.py` |
| 3 | Pruebas | `.venv/bin/pytest -q` |
| 4 | API (terminal 1) | `./api.sh` → http://localhost:5050/health |
| 5 | App (terminal 2) | `./app.sh` → http://localhost:8502 |
| 6 | Latencia (con API encendida) | `.venv/bin/python medir_latencia.py` |

## Flujo

```
Usuario → Streamlit (8502) → POST /agent/step → Flask (5050) → Agente
                                                               ├─ NLP: TF-IDF + SVM → intención + entidades
                                                               ├─ Reglas: umbral, SLA, "hay foto → identificar"
                                                               └─ Visión: ResNet50 + cabeza → equipo
```

## Dónde está cada cosa

- `agent/` → `nlp.py`, `vision.py`, `agente.py` (lógica), `rutas.py` (rutas)
- `api/app_flask.py` → API REST · `app/streamlit_app.py` → interfaz
- `models/` → modelos guardados · `reports/` → métricas, figuras, log, latencias
