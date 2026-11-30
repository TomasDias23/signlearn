# %% 1. Imports, configuração e caminhos

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

PASTA_EXPERIENCIAS = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_EXPERIENCIAS.parent
# No Spyder, executar uma célula pode manter o diretório de trabalho atual.
if str(PASTA_EXPERIENCIAS) not in sys.path:
    sys.path.insert(0, str(PASTA_EXPERIENCIAS))

from modelo_signlearn import criar_extrator, criar_topo, preparar_lotes

SEED = 42
PERCENTAGEM_TREINO = "25"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCAS = 10
NEURONIOS = 128
DROPOUT = 0.2
LEARNING_RATE = 0.001

PASTA_IMAGENS = Path(r"C:\datasets\asl\asl_alphabet_train\asl_alphabet_train")
MANIFESTO = PASTA_PROJETO / "dataset.json"
FICHEIRO_RESULTADOS = PASTA_EXPERIENCIAS / "resultados_piloto.json"


# %% 2. Carregar o subconjunto de treino e a validação fixa

with open(MANIFESTO, encoding="utf-8") as f:
    manifesto = json.load(f)

classes = manifesto["classes"]
treino = [manifesto["splits"]["train"][i]
          for i in manifesto["train_subsets"][PERCENTAGEM_TREINO]]
validacao = manifesto["splits"]["val"]
print(f"Treino: {len(treino)} imagens | Validação: {len(validacao)} imagens", flush=True)


imagens_train, y_train = preparar_lotes(treino, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
imagens_val, y_val = preparar_lotes(validacao, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)


# %% 3. Selecionar as arquiteturas pré-treinadas

arquiteturas = {
    "MobileNetV2": keras.applications.MobileNetV2,
    "EfficientNetB0": keras.applications.EfficientNetB0,
}


# %% 4. Medir a latência do modelo para uma imagem

def medir_latencia(modelo, imagens):
    @tf.function(input_signature=[tf.TensorSpec((1, *IMG_SIZE, 3), tf.float32)])
    def classificar(imagem):
        return modelo(imagem, training=False)

    # Aquecer o modelo antes de cronometrar. A leitura e o resize ficam fora da medição.
    for _ in range(5):
        classificar(imagens[0:1]).numpy()

    tempos = []
    for i in range(len(imagens)):
        imagem = imagens[i:i + 1]
        inicio = perf_counter()
        classificar(imagem).numpy()
        tempos.append((perf_counter() - inicio) * 1000)
    return float(np.median(tempos)), float(np.percentile(tempos, 95))


amostra_latencia = tf.concat(list(imagens_val.take(2)), axis=0)[:40]


# %% 5. Executar o mesmo piloto nas duas arquiteturas

resultados = {}

with tf.device("/CPU:0"):
    for nome, arquitetura in arquiteturas.items():
        keras.backend.clear_session()
        print(f"\n{nome} | A extrair características de treino", flush=True)
        extrator = criar_extrator(nome, arquitetura, IMG_SIZE)
        inicio = perf_counter()
        X_train = extrator.predict(imagens_train, verbose=0)
        tempo_extracao_train = perf_counter() - inicio

        print(f"{nome} | A extrair características de validação", flush=True)
        inicio = perf_counter()
        X_val = extrator.predict(imagens_val, verbose=0)
        tempo_extracao_val = perf_counter() - inicio

        # A base fica congelada. Calculamos as características uma vez e treinamos
        # o topo durante as mesmas dez épocas nas duas arquiteturas.
        keras.utils.set_random_seed(SEED)
        topo = criar_topo(X_train.shape[1], len(classes), NEURONIOS, DROPOUT, LEARNING_RATE)
        melhor_checkpoint = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EPOCAS, restore_best_weights=True
        )
        inicio = perf_counter()
        historico = topo.fit(
            X_train, y_train, validation_data=(X_val, y_val),
            batch_size=BATCH_SIZE, epochs=EPOCAS,
            callbacks=[melhor_checkpoint], verbose=2,
        )
        tempo_treino_topo = perf_counter() - inicio
        previsoes = np.argmax(topo.predict(X_val, batch_size=BATCH_SIZE, verbose=0), axis=1)

        modelo = keras.Model(extrator.input, topo(extrator.output))
        latencia_mediana, latencia_p95 = medir_latencia(modelo, amostra_latencia)
        resultados[nome] = {
            "accuracy_val": float(accuracy_score(y_val, previsoes)),
            "f1_macro_val": float(f1_score(y_val, previsoes, average="macro", zero_division=0)),
            "melhor_epoca": int(np.argmin(historico.history["val_loss"])) + 1,
            "parametros_totais": modelo.count_params(),
            "parametros_treinaveis": topo.count_params(),
            "tempo_extracao_train_s": tempo_extracao_train,
            "tempo_extracao_val_s": tempo_extracao_val,
            "tempo_treino_topo_s": tempo_treino_topo,
            "tempo_piloto_s": tempo_extracao_train + tempo_extracao_val + tempo_treino_topo,
            "latencia_mediana_ms": latencia_mediana,
            "latencia_p95_ms": latencia_p95,
        }
        print(json.dumps(resultados[nome], indent=2), flush=True)


# %% 6. Guardar a configuração e os resultados do piloto

piloto = {
    "configuracao": {
        "seed": SEED,
        "imagens_treino": len(treino),
        "imagens_validacao": len(validacao),
        "resolucao": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "epocas": EPOCAS,
        "neuronios": NEURONIOS,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "threads_intra_op": os.environ.get("TF_NUM_INTRAOP_THREADS"),
        "threads_inter_op": os.environ.get("TF_NUM_INTEROP_THREADS"),
    },
    "resultados": resultados,
}
with open(FICHEIRO_RESULTADOS, "w", encoding="utf-8") as f:
    json.dump(piloto, f, indent=2, ensure_ascii=False)
    f.write("\n")

print(f"Resultados guardados em {FICHEIRO_RESULTADOS}")
