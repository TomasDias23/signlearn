# %% 1. Configuração do piloto

import json
import sys
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

PASTA_EXPERIENCIAS = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_EXPERIENCIAS.parent
for pasta in (PASTA_PROJETO, PASTA_EXPERIENCIAS):
    if str(pasta) not in sys.path:
        sys.path.insert(0, str(pasta))

from graficos import guardar_exemplos_aumento
from modelo_signlearn import criar_extrator, criar_topo, preparar_lotes

PASTA_IMAGENS = Path(r"C:\datasets\asl\asl_alphabet_train\asl_alphabet_train")
SEED = 42
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCAS = 10
NEURONIOS = 128
DROPOUT = 0.2
LEARNING_RATE = 0.001

BRILHO = 0.08
CONTRASTE = 0.10
DESLOCAMENTO = 0.02
PREENCHIMENTO = "reflect"


# %% 2. Ler os 25% de treino e escolher metade de cada classe para transformar

with open(PASTA_PROJETO / "dataset.json", encoding="utf-8") as f:
    manifesto = json.load(f)

classes = manifesto["classes"]
treino = [manifesto["splits"]["train"][i] for i in manifesto["train_subsets"]["25"]]
validacao = manifesto["splits"]["val"]
imagens_train, y_train = preparar_lotes(treino, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
imagens_val, y_val = preparar_lotes(validacao, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)

rng = np.random.default_rng(SEED)
indices_aumentar = []
for classe in range(len(classes)):
    indices_classe = np.flatnonzero(y_train == classe)
    escolhidos = rng.choice(indices_classe, size=len(indices_classe) // 2, replace=False)
    indices_aumentar.extend(escolhidos)

indices_aumentar = np.sort(indices_aumentar)
selecionadas = [treino[i] for i in indices_aumentar]
lotes_selecionados, _ = preparar_lotes(selecionadas, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
print(f"{len(selecionadas)} de {len(treino)} imagens selecionadas para aumento.")


# %% 3. Extrair as características das imagens originais

with tf.device("/CPU:0"):
    extrator = criar_extrator("EfficientNetB0", keras.applications.EfficientNetB0, IMG_SIZE)
    print("A extrair as características originais de treino e validação.", flush=True)
    X_original = extrator.predict(imagens_train, verbose=0)
    X_val = extrator.predict(imagens_val, verbose=0)


# %% 4. Substituir apenas as características das imagens selecionadas

# Cada imagem escolhida recebe uma transformação fixa para as dez épocas.
aumento = keras.Sequential([
    keras.layers.RandomBrightness(factor=BRILHO, seed=SEED),
    keras.layers.RandomContrast(factor=(CONTRASTE, CONTRASTE), seed=SEED + 1),
    keras.layers.RandomTranslation(
        height_factor=DESLOCAMENTO, width_factor=DESLOCAMENTO,
        fill_mode=PREENCHIMENTO, seed=SEED + 2,
    ),
])

X_com_aumento = X_original.copy()
with tf.device("/CPU:0"):
    for numero, originais in enumerate(lotes_selecionados):
        inicio = numero * BATCH_SIZE
        indices = indices_aumentar[inicio:inicio + len(originais)]
        transformadas = aumento(originais, training=True)
        X_com_aumento[indices] = extrator.predict_on_batch(transformadas)

        if numero == 0:
            nomes = [classes[y_train[i]] for i in indices[:4]]
            guardar_exemplos_aumento(
                originais[:4], transformadas[:4], nomes, PASTA_EXPERIENCIAS / "exemplos_aumento.png"
            )


# %% 5. Treinar e avaliar os dois topos nas mesmas condições

resultados = {}
pasta_topos = PASTA_EXPERIENCIAS / "modelos_aumento"
pasta_topos.mkdir(exist_ok=True)
with tf.device("/CPU:0"):
    for nome, X_train in [("original", X_original), ("com_aumento", X_com_aumento)]:
        keras.utils.set_random_seed(SEED)
        topo = criar_topo(X_train.shape[1], len(classes), NEURONIOS, DROPOUT, LEARNING_RATE)
        melhor_epoca = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EPOCAS, restore_best_weights=True
        )
        print(f"\nTreino: {nome}", flush=True)
        historico = topo.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            batch_size=BATCH_SIZE, epochs=EPOCAS, callbacks=[melhor_epoca], verbose=2,
        )
        probabilidades = topo.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
        previsoes = np.argmax(probabilidades, axis=1)
        resultados[nome] = {
            "melhor_epoca": int(np.argmin(historico.history["val_loss"])) + 1,
            "acertos": int(np.sum(y_val == previsoes)),
            "accuracy_val": float(accuracy_score(y_val, previsoes)),
            "f1_macro_val": float(f1_score(y_val, previsoes, average="macro", zero_division=0)),
        }
        topo.save(pasta_topos / f"topo_{nome}.keras")
        print(nome, resultados[nome])


# %% 6. Guardar os resultados do ensaio

ensaio = {
    "arquitetura": "EfficientNetB0",
    "seed": SEED,
    "resolucao": IMG_SIZE,
    "batch_size": BATCH_SIZE,
    "epocas": EPOCAS,
    "neuronios": NEURONIOS,
    "dropout": DROPOUT,
    "learning_rate": LEARNING_RATE,
    "imagens_treino": len(treino),
    "imagens_transformadas_no_segundo_treino": len(indices_aumentar),
    "imagens_validacao": len(validacao),
    "brilho": BRILHO,
    "contraste": CONTRASTE,
    "deslocamento": DESLOCAMENTO,
    "preenchimento": PREENCHIMENTO,
    "resultados": resultados,
}
with open(PASTA_EXPERIENCIAS / "resultados_aumento.json", "w", encoding="utf-8") as f:
    json.dump(ensaio, f, indent=2, ensure_ascii=False)
    f.write("\n")
