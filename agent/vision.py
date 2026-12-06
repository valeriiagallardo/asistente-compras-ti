"""Módulo de visión: imágenes sintéticas y extractor ResNet50.

Truco para que pese poco:
  - ResNet50 (congelada) = extractor de rasgos → vector de 2048 números.
  - Solo ENTRENAMOS una "cabeza" chiquita: 2048 → 128 → 3 clases.
  - Guardamos solo la cabeza (~1 MB). ResNet50 se baja sola de Keras.
Es lo mismo que el notebook (base congelada), pero el modelo cabe en GitHub.
"""
import numpy as np
from PIL import Image, ImageDraw

CLASES_IMG = ["Cable UTP", "Patch Panel", "Charola/Soporteria"]
TAMANO = (224, 224)  # entrada de ResNet50

_extractor = None  # se crea una sola vez (es pesado)


def generar_imagen_sintetica_hardware(clase_idx: int, seed: int) -> np.ndarray:
    """Dibuja una imagen falsa de la clase pedida (igual que el notebook)."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", TAMANO, color=(35, 40, 48))
    draw = ImageDraw.Draw(img)

    if clase_idx == 0:      # Cable UTP: arcos azules
        for i in range(6):
            y0 = 35 + i * 24
            draw.arc([25, y0, 199, y0 + 45], start=0, end=180, fill=(40, 130, 220), width=7)
    elif clase_idx == 1:    # Patch Panel: placa gris con puertos negros
        draw.rectangle([20, 65, 204, 159], fill=(175, 182, 190), outline=(40, 40, 40), width=3)
        for row in range(2):
            for col in range(10):
                px, py = 32 + col * 16, 80 + row * 32
                draw.rectangle([px, py, px + 11, py + 16], fill=(25, 25, 25))
    else:                   # Charola: rejilla
        for y in range(30, 195, 28):
            draw.line([(20, y), (204, y)], fill=(210, 215, 220), width=5)
        for x in range(30, 200, 24):
            draw.line([(x, 25), (x, 199)], fill=(150, 158, 168), width=3)

    # Aumento de datos: brillo, ruido y giro al azar
    arr = np.array(img, dtype=np.float32)
    arr = np.clip(arr * rng.uniform(0.75, 1.25) + rng.normal(0, 8.0, size=arr.shape), 0, 255)
    pil = Image.fromarray(arr.astype(np.uint8)).rotate(float(rng.uniform(-12, 12)), fillcolor=(30, 30, 30))
    return np.array(pil, dtype=np.uint8)


def a_rgb_224(imagen) -> np.ndarray:
    """Cualquier imagen (array o PIL) → array RGB 224x224 float32."""
    if isinstance(imagen, np.ndarray):
        imagen = Image.fromarray(imagen.astype(np.uint8))
    return np.array(imagen.convert("RGB").resize(TAMANO), dtype=np.float32)


def extractor():
    """ResNet50 sin la capa final + promedio global → 2048 rasgos."""
    global _extractor
    if _extractor is None:
        from tensorflow.keras.applications import ResNet50  # import tardío: TF es lento
        _extractor = ResNet50(weights="imagenet", include_top=False,
                              pooling="avg", input_shape=(*TAMANO, 3))
        _extractor.trainable = False
    return _extractor


def rasgos(imagenes: list) -> np.ndarray:
    """Lista de imágenes → matriz (n, 2048)."""
    from tensorflow.keras.applications.resnet50 import preprocess_input
    lote = np.stack([a_rgb_224(im) for im in imagenes])
    return extractor().predict(preprocess_input(lote), verbose=0)
