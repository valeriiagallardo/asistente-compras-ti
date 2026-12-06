"""Entrena los DOS modelos y los guarda en models/.

Correr:  .venv/bin/python entrenar.py

Sale:
  models/vectorizer.joblib, models/svm_nlp.joblib   ← NLP
  models/cnn_cabeza.keras, models/clases_cv.json    ← visión
  reports/metricas_consolidadas.json                ← todas las métricas
  reports/figures/*.png                             ← matrices de confusión
"""
import json
import os
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # menos ruido de TensorFlow

import joblib
import matplotlib
matplotlib.use("Agg")  # dibuja a archivo, sin ventana
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from agent import rutas
from agent.nlp import preprocesar_texto
from agent.vision import CLASES_IMG, generar_imagen_sintetica_hardware, rasgos

SEMILLA = 42


def metricas(y_real, y_pred) -> dict:
    """Las 4 métricas que pide el curso (promedio ponderado)."""
    kw = dict(average="weighted", zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_real, y_pred)), 4),
        "precision_weighted": round(float(precision_score(y_real, y_pred, **kw)), 4),
        "recall_weighted": round(float(recall_score(y_real, y_pred, **kw)), 4),
        "f1_weighted": round(float(f1_score(y_real, y_pred, **kw)), 4),
    }


def guardar_matriz(y_real, y_pred, etiquetas, titulo, archivo, color):
    """Matriz de confusión → PNG."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(confusion_matrix(y_real, y_pred, labels=etiquetas), annot=True, fmt="d",
                cmap=color, xticklabels=etiquetas, yticklabels=etiquetas, ax=ax)
    ax.set_title(titulo)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(rutas.FIGURAS / archivo, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
# 1) NLP: TF-IDF + SVM
# ------------------------------------------------------------------
def entrenar_nlp() -> dict:
    print("\n=== 1) NLP: TF-IDF + SVM ===")
    df = pd.read_csv(rutas.RAIZ / "data" / "intenciones.csv")
    df["limpio"] = df["texto"].apply(preprocesar_texto)
    print(f"Frases: {len(df)} | intenciones: {df['intencion'].nunique()}")

    # 75 % entrenar / 25 % probar; 'stratify' = misma proporción por clase
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["limpio"], df["intencion"], test_size=0.25,
        random_state=SEMILLA, stratify=df["intencion"])

    vec = TfidfVectorizer(ngram_range=(1, 2))   # palabras sueltas y pares
    svm = SVC(kernel="linear", probability=True, random_state=SEMILLA)
    svm.fit(vec.fit_transform(X_tr), y_tr)

    y_pred = svm.predict(vec.transform(X_te))
    m = metricas(y_te, y_pred)
    print("Prueba (25 %):", m)
    print(classification_report(y_te, y_pred, zero_division=0))

    # Validación cruzada 5 partes: métrica más estable con pocos datos
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), SVC(kernel="linear"))
    cv = cross_val_score(pipe, df["limpio"], df["intencion"],
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA))
    m["cv5_accuracy_media"] = round(float(cv.mean()), 4)
    m["cv5_accuracy_std"] = round(float(cv.std()), 4)
    print(f"Validación cruzada 5: {cv.mean():.3f} ± {cv.std():.3f}")

    guardar_matriz(y_te, y_pred, sorted(df["intencion"].unique()),
                   "Matriz de confusión - NLP (SVM)", "matriz_confusion_nlp.png", "Blues")

    # Modelo FINAL: se entrena con TODAS las frases (las métricas ya se midieron arriba)
    vec_final = TfidfVectorizer(ngram_range=(1, 2))
    svm_final = SVC(kernel="linear", probability=True, random_state=SEMILLA)
    svm_final.fit(vec_final.fit_transform(df["limpio"]), df["intencion"])
    joblib.dump(vec_final, rutas.VECTORIZER)
    joblib.dump(svm_final, rutas.SVM)
    print("Guardado:", rutas.VECTORIZER.name, rutas.SVM.name)

    m["n_frases"] = int(len(df))
    m["n_prueba"] = int(len(y_te))
    return m


# ------------------------------------------------------------------
# 2) Visión: ResNet50 congelada + cabeza densa
# ------------------------------------------------------------------
def entrenar_vision() -> dict:
    print("\n=== 2) Visión: ResNet50 + cabeza ===")
    import tensorflow as tf
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.layers import Dense, Dropout

    tf.keras.utils.set_random_seed(SEMILLA)  # resultados repetibles

    POR_CLASE = 40
    imagenes, y = [], []
    for c in range(len(CLASES_IMG)):
        for n in range(POR_CLASE):
            img = generar_imagen_sintetica_hardware(c, seed=100 * c + n)
            if n < 5:  # guarda 5 ejemplos por clase (para probar la app)
                nombre = f"{CLASES_IMG[c].replace('/', '_')}_{n}.png"
                Image.fromarray(img).save(rutas.IMAGENES / nombre)
            imagenes.append(img)
            y.append(c)
    y = np.array(y)
    print(f"Imágenes: {len(imagenes)} ({POR_CLASE} por clase)")

    # ResNet50 convierte cada imagen en 2048 números (se hace una sola vez)
    X = rasgos(imagenes)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=SEMILLA, stratify=y)

    # La cabeza: lo único que se entrena
    cabeza = Sequential([
        Input(shape=(X.shape[1],)),
        Dense(128, activation="relu"),
        Dropout(0.25),
        Dense(len(CLASES_IMG), activation="softmax"),
    ])
    cabeza.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cabeza.fit(X_tr, y_tr, epochs=15, batch_size=16, verbose=0)

    y_pred = np.argmax(cabeza.predict(X_te, verbose=0), axis=1)
    m = metricas(y_te, y_pred)
    print("Prueba (25 %):", m)
    print(classification_report(y_te, y_pred, target_names=CLASES_IMG, zero_division=0))

    guardar_matriz([CLASES_IMG[i] for i in y_te], [CLASES_IMG[i] for i in y_pred], CLASES_IMG,
                   "Matriz de confusión - Visión (ResNet50)", "matriz_confusion_cv.png", "Greens")

    cabeza.save(rutas.CNN_CABEZA)
    rutas.CLASES_CV.write_text(json.dumps(CLASES_IMG, ensure_ascii=False))
    print("Guardado:", rutas.CNN_CABEZA.name, rutas.CLASES_CV.name)

    m["n_imagenes"] = len(imagenes)
    m["n_prueba"] = int(len(y_te))
    return m


if __name__ == "__main__":
    resumen = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "metricas_nlp": entrenar_nlp(),
        "metricas_cv": entrenar_vision(),
    }
    ruta = rutas.REPORTES / "metricas_consolidadas.json"
    ruta.write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print("\nResumen guardado en", ruta.relative_to(rutas.RAIZ))
