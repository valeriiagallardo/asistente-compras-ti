"""Módulo NLP: limpieza de texto y extracción de entidades.

Lo usan DOS lados:
  - entrenar.py  → para entrenar el SVM.
  - agente.py    → para predecir.
Si los dos limpian igual, el modelo ve lo mismo al entrenar y al predecir.
"""
import re
import unicodedata

from nltk.stem import SnowballStemmer
from nltk.tokenize import NLTKWordTokenizer

from agent.rutas import STOPWORDS

# --- NLTK SIN descargas ---
# - SnowballStemmer y NLTKWordTokenizer traen sus reglas en el código.
# - Las stopwords vienen de NLTK, pero copiadas UNA vez a data/stopwords_es.txt.
# Así nada se baja al correr (más rápido y seguro en la nube).
stemmer = SnowballStemmer("spanish")      # "cotizaciones" → "cotizacion"
tokenizador = NLTKWordTokenizer()         # separa palabras con reglas fijas


def quitar_acentos(texto: str) -> str:
    """'cotización' → 'cotizacion'. El usuario escribe con o sin acento."""
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


# Stopwords sin acentos (para que coincidan con el texto limpio).
# Quitamos "no" y "nunca": cambian el sentido de la frase.
STOP_ES = {quitar_acentos(w) for w in STOPWORDS.read_text(encoding="utf-8").split()} - {"no", "nunca"}


def preprocesar_texto(texto: str) -> str:
    """Texto crudo → raíces limpias separadas por espacio."""
    if not isinstance(texto, str) or not texto.strip():
        return ""
    t = quitar_acentos(texto.lower())                # minúsculas, sin acentos
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)  # links → 'url'
    t = re.sub(r"\b\d+\b", " num ", t)                # números → 'num'
    t = re.sub(r"[^\w\s]", " ", t)                    # quita signos
    t = re.sub(r"\s+", " ", t).strip()                # espacios dobles
    tokens = tokenizador.tokenize(t)
    # Quita stopwords y letras sueltas; deja la raíz (stem)
    return " ".join(stemmer.stem(w) for w in tokens if w not in STOP_ES and len(w) > 1)


# --- Entidades del dominio (reglas, no ML) ---
MARCAS = ["panduit", "commscope", "charofil", "north", "cdc", "era", "sertres"]

EQUIPOS = {
    "Cable UTP": ["utp", "bobina", "patch cord", "cable", "cat 6", "cat6"],
    "Patch Panel": ["patch panel", "panel de parcheo", "jack", "rack"],
    "Charola/Soporteria": ["charola", "soporteria", "canalizacion", "escalerilla"],
}


# Palabras que "anclan" un mensaje al dominio de compras TI.
# \w* = cualquier terminación: pedido/pedidos, cotizar/cotización...
ANCLAS_DOMINIO = re.compile(
    r"\b(po|oc|orden\w*|pedido\w*|requisici\w*|compra\w*|cotiz\w*|presupuest\w*|"
    r"factur\w*|proveedor\w*|almacen\w*|entrega\w*|sla|material\w*|equipo\w*|"
    r"site|cableado|puertos?)\b")


def tiene_termino_dominio(texto: str) -> bool:
    """¿El mensaje habla de compras TI? (ancla o entidad: PO, marca, equipo).

    Sirve para frenar falsos positivos del SVM:
    'cuánto cuesta un taco' → el SVM dice cotización (90 %), pero no hay ancla.
    """
    t = quitar_acentos(texto.lower()) if isinstance(texto, str) else ""
    return bool(ANCLAS_DOMINIO.search(t) or extraer_entidades_compras(t))


def extraer_entidades_compras(texto: str) -> dict:
    """Busca número de PO, marca y tipo de equipo con regex/palabras clave."""
    t = quitar_acentos(texto.lower()) if isinstance(texto, str) else ""
    entidades = {}

    # PO / OC / orden + 3 a 8 dígitos → "PO 4521"
    po = re.search(r"\b(?:po|oc|orden(?: de compra)?)[-\s#]*(\d{3,8})\b", t)
    if po:
        entidades["numero_po"] = po.group(1)

    # \b = palabra completa: "era" no debe salir de "cualquiera"
    for marca in MARCAS:
        if re.search(rf"\b{marca}\b", t):
            entidades["marca_o_proveedor"] = marca.upper()
            break

    # El primer equipo que coincida
    for equipo, claves in EQUIPOS.items():
        if any(k in t for k in claves):
            entidades["equipo_ti"] = equipo
            break

    return entidades
