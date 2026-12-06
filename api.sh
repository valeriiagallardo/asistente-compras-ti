#!/usr/bin/env bash
# Enciende la API Flask. Uso: ./api.sh   (puerto 5050; cambia con PORT=xxxx ./api.sh)
cd "$(dirname "$0")"
export PORT="${PORT:-5050}"
exec .venv/bin/python api/app_flask.py
