"""Carregamento das imagens e componentes comuns dos modelos SignLearn."""

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


def preparar_lotes(registos, pasta_imagens, img_size, batch_size):
    def carregar_imagem(caminho):
        imagem = tf.io.decode_image(tf.io.read_file(caminho), channels=3, expand_animations=False)
        return tf.image.resize(imagem, img_size)

    caminhos = [str(pasta_imagens / registo["path"]) for registo in registos]
    etiquetas = np.array([registo["label"] for registo in registos], dtype=np.int32)
    imagens = tf.data.Dataset.from_tensor_slices(caminhos)
    imagens = imagens.map(carregar_imagem, num_parallel_calls=tf.data.AUTOTUNE)
    imagens = imagens.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return imagens, etiquetas


def carregar_fotos_proprias(pasta_fotos, classes, img_size):
    fotos, etiquetas, caminhos = [], [], []
    for indice, classe in enumerate(classes):
        ficheiros = sorted(p for p in (pasta_fotos / classe).iterdir()
                           if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(ficheiros) != 10:
            raise ValueError(f"Esperavam-se 10 fotos de {classe}, encontraram-se {len(ficheiros)}.")
        for caminho in ficheiros:
            with Image.open(caminho) as foto:
                imagem = ImageOps.exif_transpose(foto).convert("RGB")
                largura, altura = imagem.size
                lado = min(largura, altura)
                x, y = (largura - lado) // 2, (altura - lado) // 2
                quadrado = imagem.crop((x, y, x + lado, y + lado))
                fotos.append(np.array(quadrado.resize(img_size, Image.Resampling.BILINEAR)))
            etiquetas.append(indice)
            caminhos.append(caminho.relative_to(pasta_fotos).as_posix())
    return np.array(fotos), np.array(etiquetas), caminhos


def criar_extrator(nome, arquitetura, img_size):
    base = arquitetura(weights="imagenet", include_top=False, input_shape=(*img_size, 3),
                        pooling="avg")
    base.trainable = False

    entrada = keras.Input(shape=(*img_size, 3))
    imagens = entrada
    if nome == "MobileNetV2":
        imagens = keras.layers.Rescaling(1 / 127.5, offset=-1)(entrada)
    # EfficientNetB0 incorpora a normalização e recebe píxeis entre 0 e 255.
    caracteristicas = base(imagens, training=False)
    return keras.Model(entrada, caracteristicas)


def criar_topo(n_caracteristicas, n_classes, neuronios, dropout, learning_rate):
    topo = keras.Sequential([
        keras.Input(shape=(n_caracteristicas,)),
        keras.layers.Dense(neuronios, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(n_classes, activation="softmax"),
    ])
    topo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return topo
