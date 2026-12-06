"""Pruebas funcionales. Correr (desde proyecto/):  .venv/bin/pytest -q

Usa el cliente de pruebas de Flask: no hace falta tener la API encendida.
"""
import base64
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from PIL import Image

from agent.nlp import extraer_entidades_compras, preprocesar_texto
from agent.vision import generar_imagen_sintetica_hardware as generar


def a_base64(arr) -> str:
    """Array de imagen → PNG en base64 (como lo manda Streamlit)."""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture(scope="module")
def cliente():
    from api.app_flask import app
    return app.test_client()


# ---------- NLP (sin modelos) ----------
def test_limpieza_quita_acentos_y_mayusculas():
    assert preprocesar_texto("COTIZACIÓN") == preprocesar_texto("cotizacion")


def test_entidades_po_marca_equipo():
    e = extraer_entidades_compras("Estatus de la PO 4521 de bobinas Panduit")
    assert e == {"numero_po": "4521", "marca_o_proveedor": "PANDUIT", "equipo_ti": "Cable UTP"}


def test_marca_no_sale_de_otra_palabra():
    # "era" está dentro de "cualquiera": no debe detectarse como marca
    assert "marca_o_proveedor" not in extraer_entidades_compras("cualquiera sirve")


# ---------- Los 8 casos del notebook original (CP-01 a CP-08) ----------
CASOS = [
    ("CP-01", "Hola buenos dias", None, "saludo"),
    ("CP-02", "Estatus de mi PO 4521 de bobinas", None, "estado_pedido"),
    ("CP-03", "Cuando llega el cableado utp commscope", None, "fecha_entrega"),
    ("CP-04", "Cotizar patch cords cat 6 panduit", None, "solicitud_cotizacion"),
    ("CP-05", "Revisa este patch panel en la foto", (1, 101), "identificar_equipo"),
    ("CP-06", "Identificar este accesorio de red", None, "identificar_equipo"),
    ("CP-07", "xyz qwerty sin sentido logistico", None, {"fallback", "fuera_de_dominio"}),
]


@pytest.mark.parametrize("cid,texto,img,esperado", CASOS, ids=[c[0] for c in CASOS])
def test_casos_por_api(cliente, cid, texto, img, esperado):
    cuerpo = {"texto": texto}
    if img:
        cuerpo["imagen_base64"] = a_base64(generar(*img))
    r = cliente.post("/agent/step", json=cuerpo)
    assert r.status_code == 200
    obtenido = r.get_json()["intencion"]
    assert obtenido in esperado if isinstance(esperado, set) else obtenido == esperado


# ---------- Fuera de dominio (bug del taco) · frases que NO están en el entrenamiento ----------
@pytest.mark.parametrize("texto", ["cuanto cuesta un taco", "precio de una hamburguesa",
                                   "cuando llega mi pizza", "dame unas quesadillas"])
def test_fuera_de_dominio_no_se_cotiza(cliente, texto):
    r = cliente.post("/infer/nlp", json={"texto": texto}).get_json()
    assert r["intencion"] in {"fuera_de_dominio", "fallback"}
    assert r["accion_ejecutada"] != "iniciar cotización"


@pytest.mark.parametrize("texto,esperado", [("cuanto cuesta el patch panel", "solicitud_cotizacion"),
                                            ("cuando llega mi pedido", "fecha_entrega"),
                                            ("precio de jacks panduit", "solicitud_cotizacion")])
def test_compras_siguen_bien(cliente, texto, esperado):
    assert cliente.post("/infer/nlp", json={"texto": texto}).get_json()["intencion"] == esperado


def test_cp08_mensaje_vacio_es_error_400(cliente):
    r = cliente.post("/agent/step", json={"texto": ""})
    assert r.status_code == 400
    assert "texto" in r.get_json()["respuesta"]


# ---------- Visión ----------
@pytest.mark.parametrize("clase,nombre", [(0, "Cable UTP"), (1, "Patch Panel"), (2, "Charola/Soporteria")])
def test_vision_cada_clase(cliente, clase, nombre):
    r = cliente.post("/infer/vision", json={"imagen_base64": a_base64(generar(clase, 5000 + clase))})
    assert r.status_code == 200
    assert r.get_json()["resultado_visual"]["equipo"] == nombre


def test_solo_imagen_sin_texto(cliente):
    r = cliente.post("/agent/step", json={"imagen_base64": a_base64(generar(2, 777))})
    assert r.status_code == 200
    assert r.get_json()["intencion"] == "identificar_equipo"


def test_pide_imagen_si_falta(cliente):
    r = cliente.post("/agent/step", json={"texto": "que equipo es el de la foto"})
    assert "falta adjuntar" in r.get_json()["respuesta"]


# ---------- Errores controlados ----------
def test_imagen_invalida_400(cliente):
    r = cliente.post("/agent/step", json={"texto": "mira", "imagen_base64": "esto-no-es-imagen"})
    assert r.status_code == 400
    assert "no es válida" in r.get_json()["respuesta"]


def test_cuerpo_no_json_400(cliente):
    r = cliente.post("/agent/step", data="hola", content_type="text/plain")
    assert r.status_code == 400


def test_mensaje_demasiado_largo_422(cliente):
    r = cliente.post("/infer/nlp", json={"texto": "a" * 600})
    assert r.status_code == 422
    assert r.get_json()["status"] == "error"


def test_ruta_inexistente_404_json(cliente):
    r = cliente.get("/no-existe")
    assert r.status_code == 404
    assert r.get_json()["status"] == "error"


# ---------- Bug de "inscripción": 0 palabras conocidas → regla, no SVM ----------
@pytest.mark.parametrize("texto", ["busco inscribirme, inscripcion", "xyz qwerty"])
def test_sin_palabras_conocidas_no_adivina(cliente, texto):
    r = cliente.post("/infer/nlp", json={"texto": texto}).get_json()
    assert r["intencion"] == "fuera_de_dominio"
    assert r["regla_aplicada"] == "ninguna palabra conocida por el modelo"


def test_foto_con_texto_raro_igual_se_identifica(cliente):
    r = cliente.post("/agent/step", json={"texto": "xyz qwerty",
                                          "imagen_base64": a_base64(generar(0, 4242))}).get_json()
    assert r["intencion"] == "identificar_equipo"
    assert r["resultado_visual"]["equipo"] == "Cable UTP"


# ---------- Monitoreo ----------
def test_health_y_metrics(cliente):
    assert cliente.get("/health").get_json()["status"] == "healthy"
    m = cliente.get("/metrics").get_json()
    assert m["peticiones"] > 0 and m["p95_ms"] is not None
