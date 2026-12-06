"""Rutas del proyecto en UN solo lugar.

Todo se calcula desde este archivo, no desde /content (Colab).
Así el código corre igual en tu PC, en Flask o en la nube.
"""
from pathlib import Path

# proyecto/  (este archivo vive en proyecto/agent/)
RAIZ = Path(__file__).resolve().parent.parent

MODELOS = RAIZ / "models"            # svm, vectorizer, cabeza de la CNN
REPORTES = RAIZ / "reports"          # métricas y figuras
FIGURAS = REPORTES / "figures"
EVIDENCIAS = REPORTES / "evidencias"  # logs, CSV de pruebas
IMAGENES = RAIZ / "data" / "synthetic_images"
STOPWORDS = RAIZ / "data" / "stopwords_es.txt"  # copia fija de NLTK

# Archivos de modelos (los crea entrenar.py)
VECTORIZER = MODELOS / "vectorizer.joblib"
SVM = MODELOS / "svm_nlp.joblib"
CNN_CABEZA = MODELOS / "cnn_cabeza.keras"
CLASES_CV = MODELOS / "clases_cv.json"

# Crear carpetas si faltan
for carpeta in (MODELOS, FIGURAS, EVIDENCIAS, IMAGENES):
    carpeta.mkdir(parents=True, exist_ok=True)
