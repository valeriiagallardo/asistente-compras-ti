"""Agente híbrido (neuro-simbólico) de Compras TI.

  NEURO    = modelos que aprenden: SVM (texto) y ResNet50 (imagen).
  SIMBÓLICO = reglas fijas: umbrales, entidades, políticas SLA.

Ciclo de cada mensaje:  PERCIBIR → RAZONAR → ACTUAR → REGISTRAR (log).
Carga los modelos desde models/ (los crea entrenar.py).
"""
import json
import logging
import time

import joblib
import numpy as np

from agent import rutas
from agent.nlp import extraer_entidades_compras, preprocesar_texto, tiene_termino_dominio

# --- Monitoreo: cada decisión queda en un archivo de log ---
LOG = rutas.EVIDENCIAS / "monitoreo.log"
logger = logging.getLogger("agente")
if not logger.handlers:  # evita duplicar líneas si se importa dos veces
    logger.setLevel(logging.INFO)
    h = logging.FileHandler(LOG, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(h)

# --- Reglas del negocio (la parte simbólica) ---
POLITICAS_SLA = {
    "Cable UTP": "SLA estándar 5 a 7 días hábiles (Panduit / Commscope).",
    "Patch Panel": "SLA estándar 7 a 10 días hábiles; validar densidad de puertos en rack.",
    "Charola/Soporteria": "SLA de 10 a 15 días hábiles (Charofil); requiere flete dedicado.",
}
UMBRAL_NLP = 0.40     # menos que esto → "fallback" (no adivinar)
UMBRAL_CV = 0.60      # menos que esto → la foto no es clara
MAX_CARACTERES = 500  # mensajes más largos se rechazan
# Intenciones de negocio: exigen un término de compras TI (ver tiene_termino_dominio)
NEGOCIO = {"solicitud_cotizacion", "estado_pedido", "fecha_entrega"}


class AgenteHibridoComprasTI:
    def __init__(self):
        # Modelos de texto (ligeros)
        self.vectorizer = joblib.load(rutas.VECTORIZER)
        self.svm = joblib.load(rutas.SVM)
        # Modelo de imagen: solo la cabeza; ResNet50 se carga al primer uso
        from tensorflow.keras.models import load_model
        self.cabeza_cv = load_model(rutas.CNN_CABEZA)
        self.clases_cv = json.loads(rutas.CLASES_CV.read_text(encoding="utf-8"))
        logger.info("Agente listo | intenciones=%s", list(self.svm.classes_))

    # ---------- PERCIBIR ----------
    def clasificar_texto(self, mensaje: str) -> tuple[str, float, str]:
        """Texto → (intención, confianza, regla)."""
        limpio = preprocesar_texto(mensaje)
        if not limpio:  # solo stopwords o signos
            return "fallback", 0.0, "mensaje sin palabras útiles"
        x = self.vectorizer.transform([limpio])
        # Ninguna palabra está en el vocabulario → el vector es puro cero.
        # El SVM daría SIEMPRE la misma respuesta (≈0.40): sería adivinar.
        if x.nnz == 0:
            return "fuera_de_dominio", 0.0, "ninguna palabra conocida por el modelo"
        probs = self.svm.predict_proba(x)[0]
        i = int(np.argmax(probs))
        return str(self.svm.classes_[i]), float(probs[i]), "intención del SVM"

    def clasificar_imagen(self, imagen) -> tuple[str, float]:
        """Imagen → (equipo, confianza)."""
        from agent.vision import rasgos
        probs = self.cabeza_cv.predict(rasgos([imagen]), verbose=0)[0]
        i = int(np.argmax(probs))
        return self.clases_cv[i], float(probs[i])

    # ---------- CICLO COMPLETO ----------
    def percibir_y_razonar(self, mensaje: str, imagen_rgb=None,
                           umbral_confianza: float = UMBRAL_NLP) -> dict:
        inicio = time.perf_counter()
        try:
            # 0) Validar entrada
            mensaje = (mensaje or "").strip()
            if not mensaje and imagen_rgb is None:
                raise ValueError("El mensaje de entrada está vacío.")
            if len(mensaje) > MAX_CARACTERES:
                raise ValueError(f"El mensaje pasa de {MAX_CARACTERES} caracteres.")

            # 1) PERCIBIR: texto → intención + entidades
            if mensaje:
                intencion, conf_nlp, regla = self.clasificar_texto(mensaje)
            else:
                intencion, conf_nlp, regla = "identificar_equipo", 1.0, "solo imagen"
            entidades = extraer_entidades_compras(mensaje)

            # 2) RAZONAR: reglas sobre lo que dijo el modelo
            if regla != "intención del SVM":
                pass  # ya decidió una regla (vacío / sin palabras conocidas)
            elif conf_nlp < umbral_confianza:
                intencion, regla = "fallback", f"confianza {conf_nlp:.2f} < umbral {umbral_confianza}"
            # Regla de dominio: "cuánto cuesta un taco" NO es una cotización de TI
            elif intencion in NEGOCIO and not tiene_termino_dominio(mensaje):
                intencion, regla = "fuera_de_dominio", f"SVM dijo {intencion}, pero no hay término de compras TI"
            # Regla: si mandó foto y el texto no es claro → asumir que quiere identificarla
            if imagen_rgb is not None and intencion in ("fallback", "fuera_de_dominio"):
                intencion, regla = "identificar_equipo", "hay imagen adjunta → identificar"

            # 3) ACTUAR: cada intención tiene su acción
            resultado_visual = None
            if intencion == "identificar_equipo":
                if imagen_rgb is None:
                    accion = "pedir imagen"
                    respuesta = "Detecté que quieres identificar un equipo, pero falta adjuntar la imagen."
                else:
                    equipo, conf_cv = self.clasificar_imagen(imagen_rgb)
                    resultado_visual = {"equipo": equipo, "confianza": round(conf_cv, 4)}
                    if conf_cv < UMBRAL_CV:
                        accion = "imagen dudosa"
                        respuesta = (f"No estoy segura del componente (quizá {equipo}, {conf_cv:.0%}). "
                                     "Envía una foto más clara y de frente.")
                    else:
                        accion = "identificar + SLA"
                        respuesta = f"Componente identificado: {equipo} ({conf_cv:.1%}). {POLITICAS_SLA[equipo]}"
            elif intencion == "estado_pedido":
                accion = "consultar PO (simulado)"
                po = f"PO #{entidades['numero_po']}" if "numero_po" in entidades else "tu PO"
                respuesta = f"Consultando {po}: en validación de recepción y facturación en ERP."
                if "numero_po" not in entidades:
                    respuesta += " Si me das el número de PO, la busco directo."
            elif intencion == "fecha_entrega":
                accion = "aplicar política SLA"
                equipo = entidades.get("equipo_ti")
                respuesta = POLITICAS_SLA.get(equipo) or (
                    "¿De qué material? Cable UTP: 5–7 días · Patch Panel: 7–10 · Charola: 10–15 días hábiles.")
            elif intencion == "solicitud_cotizacion":
                accion = "iniciar cotización"
                faltan = [x for x in ("marca_o_proveedor", "equipo_ti") if x not in entidades]
                respuesta = "Flujo de cotización iniciado."
                if faltan:
                    respuesta += " Indica marca (Panduit/Commscope/Charofil), material y cantidad."
            elif intencion == "saludo":
                accion = "saludar"
                respuesta = "¡Hola! Soy el Asistente de Compras TI. Consulta POs, SLAs, cotizaciones o sube una foto."
            elif intencion == "fuera_de_dominio":
                accion = "rechazar fuera de dominio"
                respuesta = ("Solo atiendo compras de TI (cableado estructurado): estatus de PO, "
                             "fechas/SLA, cotizaciones de cable, patch panels o charolas, o fotos de equipo.")
            elif intencion == "despedida":
                accion = "despedir"
                respuesta = "¡Hasta luego! Gracias por usar el Asistente de Compras TI."
            else:
                accion = "fallback"
                respuesta = "No identifiqué con certeza tu solicitud. Pregunta por estatus de PO, fecha/SLA, cotización o sube una foto."

            salida = {
                "status": "ok", "intencion": intencion, "confianza_nlp": round(conf_nlp, 4),
                "entidades": entidades, "resultado_visual": resultado_visual,
                "regla_aplicada": regla, "accion_ejecutada": accion, "respuesta": respuesta,
                "latencia_ms": round((time.perf_counter() - inicio) * 1000, 2),
            }
            # 4) REGISTRAR
            logger.info("ok | intencion=%s conf=%.2f accion=%s imagen=%s ms=%.1f",
                        intencion, conf_nlp, accion, imagen_rgb is not None, salida["latencia_ms"])
            return salida

        except Exception as exc:
            # Error controlado: nunca un traceback al usuario
            ms = round((time.perf_counter() - inicio) * 1000, 2)
            logger.warning("error | %s | ms=%.1f", exc, ms)
            return {"status": "error", "error_detalle": str(exc),
                    "respuesta": f"No pude procesar la solicitud: {exc}", "latencia_ms": ms}


# Una sola instancia por proceso (cargar modelos es lento)
_agente = None


def obtener_agente() -> AgenteHibridoComprasTI:
    global _agente
    if _agente is None:
        _agente = AgenteHibridoComprasTI()
    return _agente
