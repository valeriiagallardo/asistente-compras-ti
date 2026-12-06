"""Interfaz web (Streamlit). Habla con la API Flask por HTTP.

Correr (desde proyecto/):  .venv/bin/streamlit run app/streamlit_app.py
La API debe estar arriba en API_URL (por defecto http://localhost:5000).

Flujo:  usuario → Streamlit → HTTP POST /agent/step → Flask → agente → JSON → Streamlit
"""
import base64
import os
import subprocess
import sys
import time
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:5050")
TIMEOUT_S = 30
RAIZ = Path(__file__).resolve().parent.parent  # carpeta del proyecto

st.set_page_config(page_title="Asistente Compras TI", page_icon="🔌", layout="wide")


# ---------- En la nube: Streamlit ENCIENDE la API Flask como proceso hijo ----------
# Streamlit Community Cloud corre UN solo programa (este). Si la API no responde,
# la arrancamos aquí. En tu PC, si ya corriste ./api.sh, se usa esa.
def api_viva() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).ok
    except requests.RequestException:
        return False


@st.cache_resource(show_spinner=False)  # una sola vez por servidor, no por usuario
def asegurar_api():
    if api_viva() or "localhost" not in API_URL:
        return None  # ya hay API (local con ./api.sh, o una remota)
    puerto = API_URL.rsplit(":", 1)[-1]
    proc = subprocess.Popen([sys.executable, str(RAIZ / "api" / "app_flask.py")],
                            env={**os.environ, "PORT": puerto})
    # La 1.ª vez en la nube baja ResNet50 (~100 MB) y carga TensorFlow: hasta ~2 min
    for _ in range(180):
        if api_viva():
            return proc
        if proc.poll() is not None:  # el proceso murió
            return None
        time.sleep(1)
    return proc


with st.spinner("Encendiendo la API y los modelos (la primera vez tarda 1–2 min)..."):
    asegurar_api()
st.title("🔌 Asistente Inteligente Multimodal — Compras TI")
st.caption("NLP (TF-IDF + SVM) · Visión (ResNet50) · Agente híbrido · API REST Flask")


# ---------- Llamadas a la API (todos los errores se convierten en mensaje) ----------
def llamar_api(metodo: str, ruta: str, **kw) -> tuple[dict | None, str | None]:
    """Devuelve (json, None) si va bien, o (None, mensaje_de_error)."""
    try:
        r = requests.request(metodo, f"{API_URL}{ruta}", timeout=TIMEOUT_S, **kw)
    except requests.ConnectionError:
        return None, f"No hay conexión con la API ({API_URL}). ¿Está encendida?"
    except requests.Timeout:
        return None, f"La API no respondió en {TIMEOUT_S} s. Intenta de nuevo."
    try:
        datos = r.json()
    except ValueError:
        return None, f"La API respondió algo inesperado (HTTP {r.status_code})."
    if r.status_code != 200:
        return None, datos.get("respuesta", f"Error HTTP {r.status_code}")
    return datos, None


# ---------- Estado de la sesión ----------
if "historial" not in st.session_state:
    st.session_state.historial = []

# ---------- Barra lateral ----------
with st.sidebar:
    st.header("Panel de control")
    salud, error = llamar_api("GET", "/health")
    if error:
        st.error(f"API: desconectada\n\n{error}")
    else:
        st.success(f"API: en línea ({salud['uptime_s']} s)")
    st.info("Dominio: cableado estructurado (Panduit, Commscope, Charofil · CDC, ERA, SERTRES)")
    st.markdown("**Prueba con:**\n- Estatus de mi PO 4521\n- ¿Cuándo llegan las charolas?\n"
                "- Cotizar patch cords Panduit\n- Revisa este patch panel en la foto (+ imagen)")
    if st.button("Limpiar historial"):
        st.session_state.historial = []
        st.rerun()

col1, col2 = st.columns([1.4, 1])

# ---------- Conversación ----------
with col1:
    st.subheader("Conversación")
    with st.form("consulta", clear_on_submit=True):
        mensaje = st.text_input("Escribe tu consulta:", max_chars=500,
                                placeholder="Ej. Estatus de mi PO 4521 de bobinas")
        archivo = st.file_uploader("Adjunta imagen de hardware (opcional)", type=["png", "jpg", "jpeg"])
        enviado = st.form_submit_button("Enviar consulta", type="primary")

    if enviado:
        if not mensaje.strip() and archivo is None:
            st.warning("Escribe un mensaje o adjunta una imagen.")
        else:
            cuerpo = {"texto": mensaje.strip()}
            if archivo is not None:
                cuerpo["imagen_base64"] = base64.b64encode(archivo.getvalue()).decode()
            with st.spinner("El agente está pensando..."):
                resultado, error = llamar_api("POST", "/agent/step", json=cuerpo)
            if error:
                st.error(f"⚠️ {error}")  # error visible, sin traceback
            else:
                st.session_state.historial.append({
                    "usuario": mensaje.strip() or "[Solo imagen]",
                    "imagen": archivo.getvalue() if archivo else None,
                    "respuesta": resultado["respuesta"],
                    "meta": resultado,
                })

    for turno in reversed(st.session_state.historial):
        with st.chat_message("user"):
            st.write(turno["usuario"])
            if turno["imagen"]:
                st.image(turno["imagen"], width=160)
        with st.chat_message("assistant"):
            st.write(turno["respuesta"])

# ---------- Trazabilidad: qué decidió el agente y por qué ----------
with col2:
    st.subheader("Trazabilidad del agente")
    if st.session_state.historial:
        m = st.session_state.historial[-1]["meta"]
        st.json({k: m.get(k) for k in ("intencion", "confianza_nlp", "entidades", "resultado_visual",
                                        "regla_aplicada", "accion_ejecutada", "latencia_ms",
                                        "latencia_api_ms")})
    else:
        st.write("Envía una consulta para ver el razonamiento del agente.")

    stats, error = llamar_api("GET", "/metrics")
    if stats:
        st.subheader("Monitoreo")
        a, b, c = st.columns(3)
        a.metric("Peticiones", stats["peticiones"])
        b.metric("Errores", stats["errores"])
        c.metric("p95 (ms)", stats["p95_ms"] if stats["p95_ms"] is not None else "—")
