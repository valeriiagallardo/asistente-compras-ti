#!/usr/bin/env bash
# Enciende la app Streamlit. Uso: ./app.sh   (necesita la API encendida)
cd "$(dirname "$0")"
export API_URL="${API_URL:-http://localhost:5050}"
exec .venv/bin/streamlit run app/streamlit_app.py --server.port 8502 --server.headless true
