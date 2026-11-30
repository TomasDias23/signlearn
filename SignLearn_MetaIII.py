# %% 1. Configuração da Meta III

import gc
import json
import sys
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from SwarmPackagePy import gwo

PASTA = Path(__file__).resolve().parent
if str(PASTA) not in sys.path:
    sys.path.insert(0, str(PASTA))

from experiencias.modelo_signlearn import (carregar_fotos_proprias, criar_extrator,
                                          criar_topo, preparar_lotes)

PASTA_IMAGENS = Path(r"C:\datasets\asl\asl_alphabet_train\asl_alphabet_train")
PASTA_FOTOS = PASTA.parent / "TP-Meta1" / "asl_proprio"
SAIDA = PASTA / "resultados_meta3"
SAIDA.mkdir(exist_ok=True)

SEED = 42
SEEDS_FINALISTAS = (42, 43, 44)
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCAS = 10
DROPOUT = 0.2
PERCENTAGENS = (25, 50, 75, 100)

with open(PASTA / "dataset.json", encoding="utf-8") as f:
    manifesto = json.load(f)
classes = manifesto["classes"]
treino = manifesto["splits"]["train"]
validacao = manifesto["splits"]["val"]
indices_treino = {p: np.array(manifesto["train_subsets"][str(p)]) for p in PERCENTAGENS}
indices_25 = indices_treino[25]
y_train = np.array([foto["label"] for foto in treino])


# %% 2. Extrair as características e aplicar o aumento apenas ao treino

# Cada bloco acrescenta 175 fotos por classe. As imagens dos blocos anteriores
# conservam a mesma transformação em todas as experiências.
extrator = criar_extrator("EfficientNetB0", keras.applications.EfficientNetB0, IMG_SIZE)
aumento = keras.Sequential([
    keras.layers.RandomBrightness(factor=0.08, seed=SEED),
    keras.layers.RandomContrast(factor=(0.10, 0.10), seed=SEED + 1),
    keras.layers.RandomTranslation(0.02, 0.02, fill_mode="reflect", seed=SEED + 2),
])

rng_aumento = np.random.default_rng(SEED)
X_train = np.empty((len(treino), extrator.output_shape[-1]), dtype=np.float32)
anteriores = np.array([], dtype=int)
aumentadas = np.zeros(len(treino), dtype=bool)

for percentagem in PERCENTAGENS:
    indices = indices_treino[percentagem]
    novos = np.setdiff1d(indices, anteriores)
    for classe in range(len(classes)):
        candidatos = novos[y_train[novos] == classe]
        # Atingir metade da classe (arredondada para baixo), mantendo os blocos anteriores.
        alvo = np.count_nonzero(y_train[indices] == classe) // 2
        faltam = alvo - np.count_nonzero(aumentadas & (y_train == classe))
        escolhidos = rng_aumento.choice(candidatos, size=faltam, replace=False)
        aumentadas[escolhidos] = True

    for transformar in (False, True):
        posicoes = novos[aumentadas[novos] == transformar]
        registos = [treino[i] for i in posicoes]
        lotes, _ = preparar_lotes(registos, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
        for n, imagens in enumerate(lotes):
            if transformar:
                imagens = aumento(imagens, training=True)
            inicio = n * BATCH_SIZE
            X_train[posicoes[inicio:inicio + len(imagens)]] = extrator.predict_on_batch(imagens)
    anteriores = indices
    print(f"Treino {percentagem}% preparado: {len(indices)} fotos, "
          f"{aumentadas[indices].sum()} transformadas.", flush=True)

lotes_val, y_val = preparar_lotes(validacao, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
X_val = extrator.predict(lotes_val, verbose=0)


# %% 3. Treinar o topo e medir o F1 macro de validação (procedimento comum)

def treinar_topo(indices, lr, unidades, seed):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    topo = criar_topo(X_train.shape[1], len(classes), unidades, DROPOUT, lr)
    checkpoint = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=EPOCAS, restore_best_weights=True
    )
    inicio = time.perf_counter()
    historico = topo.fit(
        X_train[indices], y_train[indices], validation_data=(X_val, y_val),
        epochs=EPOCAS, batch_size=BATCH_SIZE, callbacks=[checkpoint], verbose=0,
    )
    tempo = time.perf_counter() - inicio
    previsto = topo.predict(X_val, batch_size=BATCH_SIZE, verbose=0).argmax(axis=1)
    metricas = {
        "accuracy": float(accuracy_score(y_val, previsto)),
        "f1_macro": float(f1_score(y_val, previsto, average="macro", zero_division=0)),
        "melhor_epoca": int(np.argmin(historico.history["val_loss"])) + 1,
        "tempo_s": tempo,
    }
    return topo, metricas


def avaliar_configuracao(indices, lr, unidades, seed):
    topo, metricas = treinar_topo(indices, lr, unidades, seed)
    del topo
    gc.collect()
    return metricas


# %% 4. Pesquisa com a mesma função objetivo, no treino de 25%

LR_MIN, LR_MAX = 0.0003, 0.003
ORCAMENTO = 20
N_AGENTES, N_ITERACOES = 5, 8


def decodificar(posicao):
    x_lr, x_dense = np.clip(posicao, 0.0, 1.0)
    log_lr = np.log10(LR_MIN) + x_lr * (np.log10(LR_MAX) - np.log10(LR_MIN))
    lr = round(float(10 ** log_lr), 6)
    unidades = 64 + 32 * round(float(x_dense) * 6)
    return lr, unidades


class FimDoOrcamento(Exception):
    """O GWO pediu um novo treino depois de esgotar o orçamento."""


def executar_pesquisa(nome, limite):
    registo = []
    cache = {}
    chamadas = 0

    def objetivo(posicao):
        nonlocal chamadas
        lr, unidades = decodificar(posicao)
        chave = (lr, unidades)
        if chave not in cache and len(registo) >= limite:
            raise FimDoOrcamento
        chamadas += 1
        if chave in cache:
            return cache[chave]

        # O treino reinicia a seed. O enxame deve prosseguir na sua própria sequência.
        estado_numpy = np.random.get_state()
        try:
            metricas = avaliar_configuracao(indices_25, lr, unidades, SEED)
        finally:
            np.random.set_state(estado_numpy)
        fitness = 1.0 - metricas["f1_macro"]
        cache[chave] = fitness
        registo.append({
            "metodo": nome, "ordem": len(registo) + 1, "seed": SEED,
            "learning_rate": lr, "unidades": unidades, **metricas,
            "fitness": fitness, "melhor_f1_ate_agora": 1.0 - min(cache.values()),
        })
        print(f"{nome} {len(registo)}/{limite} | lr={lr} | Dense={unidades} | "
              f"F1={metricas['f1_macro']:.4f}", flush=True)
        return fitness

    inicio = time.perf_counter()
    if nome == "GWO":
        np.random.seed(SEED)
        try:
            gwo(N_AGENTES, objetivo, 0, 1, 2, N_ITERACOES)
        except FimDoOrcamento:
            pass
    else:
        rng = np.random.default_rng(SEED)
        while len(registo) < limite:
            objetivo(rng.random(2))

    melhor = max(registo, key=lambda r: (r["f1_macro"], r["accuracy"], -r["unidades"]))
    resumo = {
        "metodo": nome, "treinos": len(registo), "chamadas_avaliadas": chamadas,
        "tempo_total_s": time.perf_counter() - inicio, "learning_rate": melhor["learning_rate"],
        "unidades": melhor["unidades"], "melhor_f1_validacao": melhor["f1_macro"],
    }
    return registo, resumo


gwo_ensaios, resumo_gwo = executar_pesquisa("GWO", ORCAMENTO)
rs_ensaios, resumo_rs = executar_pesquisa("Random Search", len(gwo_ensaios))
pesquisa = gwo_ensaios + rs_ensaios
metodos = [resumo_gwo, resumo_rs]


# %% 5. Comparar a referência e os dois finalistas em três seeds

candidatos = [("Referência", 0.001, 128)]
for metodo in metodos:
    candidatos.append((metodo["metodo"], metodo["learning_rate"], metodo["unidades"]))

# Reaproveitar ensaios já executados com a mesma configuração, dados e seed.
campos = ("accuracy", "f1_macro", "melhor_epoca", "tempo_s")
avaliadas = {
    (r["learning_rate"], r["unidades"], r["seed"]): {c: r[c] for c in campos}
    for r in pesquisa
}
finalistas = []
medias = []
for nome, lr, unidades in candidatos:
    valores = []
    for seed in SEEDS_FINALISTAS:
        chave = (lr, unidades, seed)
        if chave not in avaliadas:
            avaliadas[chave] = avaliar_configuracao(indices_25, lr, unidades, seed)
        metricas = avaliadas[chave]
        valores.append(metricas["f1_macro"])
        finalistas.append({"metodo": nome, "learning_rate": lr, "unidades": unidades,
                           "seed": seed, **metricas})
    medias.append({"metodo": nome, "learning_rate": lr, "unidades": unidades,
                   "f1_medio": float(np.mean(valores)), "f1_desvio": float(np.std(valores, ddof=1))})
    print(nome, "F1 médio em três seeds:", medias[-1]["f1_medio"], flush=True)

escolhido = max(medias, key=lambda r: (r["f1_medio"], -r["unidades"]))
lr_final = escolhido["learning_rate"]
dense_final = escolhido["unidades"]
print(f"Configuração escolhida: {escolhido['metodo']} | lr={lr_final} | Dense={dense_final}")


# %% 6. Medir o efeito do tamanho do treino e guardar o modelo de 100%

tamanhos = []
for percentagem in PERCENTAGENS:
    indices = indices_treino[percentagem]
    if percentagem == 25:
        metricas = avaliadas[(lr_final, dense_final, SEED)]
    else:
        topo, metricas = treinar_topo(indices, lr_final, dense_final, SEED)
    tamanhos.append({
        "percentagem": percentagem, "imagens_treino": len(indices),
        "imagens_aumentadas": int(aumentadas[indices].sum()), "seed": SEED, **metricas,
    })
    print(f"Treino {percentagem}% | F1 de validação {metricas['f1_macro']:.4f}", flush=True)

# O último topo foi treinado com todas as 20 300 imagens e a seed 42.
entrada = keras.Input(shape=(*IMG_SIZE, 3), name="imagem_rgb")
saida = topo(extrator(entrada, training=False), training=False)
modelo_final = keras.Model(entrada, saida, name="SignLearn")
modelo_final.save(SAIDA / "modelo_final.keras")

inferencia = {
    "modelo": "modelo_final.keras", "classes": classes, "resolucao": IMG_SIZE,
    "formato": "RGB", "intervalo_pixeis": [0, 255],
    "fotografias": "Corrigir EXIF, converter para RGB, recortar o quadrado central e redimensionar com interpolação bilinear.",
    "saida": "Softmax na ordem de classes indicada.",
}
with open(SAIDA / "inferencia.json", "w", encoding="utf-8") as f:
    json.dump(inferencia, f, indent=2, ensure_ascii=False)


# %% 7a. Testar limiares nas fotos próprias (basta executar a célula 1 antes)

modelo_final = keras.models.load_model(SAIDA / "modelo_final.keras", compile=False)
fotos, y_fotos, caminhos = carregar_fotos_proprias(PASTA_FOTOS, classes, IMG_SIZE)
prob_fotos = modelo_final.predict(fotos, batch_size=BATCH_SIZE, verbose=0)
previstas = prob_fotos.argmax(axis=1)
confiancas = prob_fotos.max(axis=1)
acertos = previstas == y_fotos

limiares = []
for minimo in (0.0, 0.70, 0.80, 0.90, 0.95):
    aceites = confiancas >= minimo
    corretas = int((aceites & acertos).sum())
    erradas = int((aceites & ~acertos).sum())
    rejeitadas = int((~aceites).sum())
    total_aceites = corretas + erradas
    limiares.append({
        "limiar": minimo, "corretas_aceites": corretas, "erradas_aceites": erradas,
        "rejeitadas": rejeitadas, "cobertura": total_aceites / len(fotos),
        "accuracy_aceites": corretas / total_aceites if total_aceites else None,
    })
    print(f"{minimo:.0%} | {corretas} corretas aceites | {erradas} erradas aceites | "
          f"{rejeitadas} rejeitadas")

por_foto = [
    {"foto": caminho, "classe_real": classes[real], "classe_prevista": classes[prevista],
     "confianca": float(valor)}
    for caminho, real, prevista, valor in zip(caminhos, y_fotos, previstas, confiancas)
]
with open(SAIDA / "limiares_confianca.json", "w", encoding="utf-8") as f:
    json.dump({"modelo": "modelo_final.keras", "numero_fotos": len(fotos),
               "limiares": limiares, "previsoes_por_foto": por_foto}, f, indent=2, ensure_ascii=False)


# %% 7b. Calcular as métricas finais do teste Kaggle e das fotos próprias

lotes_teste, y_teste = preparar_lotes(manifesto["splits"]["test"], PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
prob_teste = modelo_final.predict(lotes_teste, verbose=0)

avaliacao, matrizes = [], {}
for nome, probabilidades, etiquetas in [
    ("Teste Kaggle", prob_teste, y_teste),
    ("Fotos próprias", prob_fotos, y_fotos),
]:
    previsoes = probabilidades.argmax(axis=1)
    corretas = previsoes == etiquetas
    confianca = probabilidades.max(axis=1)
    metricas = {
        "conjunto": nome, "imagens": len(etiquetas), "acertos": int(corretas.sum()),
        "accuracy": float(accuracy_score(etiquetas, previsoes)),
        "precision_macro": float(precision_score(etiquetas, previsoes, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(etiquetas, previsoes, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(etiquetas, previsoes, average="macro", zero_division=0)),
        "confianca_media_acertos": float(confianca[corretas].mean()) if corretas.any() else None,
        "confianca_media_erros": float(confianca[~corretas].mean()) if (~corretas).any() else None,
    }
    avaliacao.append(metricas)
    matrizes[nome] = confusion_matrix(etiquetas, previsoes, labels=range(len(classes))).tolist()
    print(nome, metricas, flush=True)


# %% 8. Guardar os ensaios, as métricas finais e as matrizes de confusão

configuracao = {
    "arquitetura": "EfficientNetB0 congelada, ImageNet", "seed": SEED,
    "seeds_finalistas": SEEDS_FINALISTAS, "resolucao": IMG_SIZE, "epocas": EPOCAS,
    "batch_size": BATCH_SIZE, "dropout": DROPOUT, "learning_rate_min": LR_MIN,
    "learning_rate_max": LR_MAX, "unidades_dense": list(range(64, 257, 32)),
    "orcamento_por_metodo": ORCAMENTO, "agentes_gwo": N_AGENTES, "max_iteracoes_gwo": N_ITERACOES,
    "objetivo": "1 - F1 macro de validação, nos pesos da época com menor val_loss",
    "brilho": 0.08, "contraste": 0.10, "deslocamento": 0.02, "preenchimento": "reflect",
    "criterio_final": "Maior F1 médio em três seeds nos 25%; em empate, menor Dense.",
    "modelo_final": escolhido, "tensorflow": tf.__version__, "keras": keras.__version__,
}
relatorio = {
    "configuracao": configuracao, "pesquisa": pesquisa, "metodos": metodos,
    "finalistas": finalistas, "medias_finalistas": medias, "tamanhos": tamanhos,
    "avaliacao": avaliacao, "classes": classes, "matrizes": matrizes,
}
with open(SAIDA / "resultados_meta3.json", "w", encoding="utf-8") as f:
    json.dump(relatorio, f, indent=2, ensure_ascii=False)


# %% 9. Gerar o Excel e os gráficos a partir dos resultados guardados

from graficos import exportar_resultados

with open(SAIDA / "resultados_meta3.json", encoding="utf-8") as f:
    relatorio = json.load(f)
exportar_resultados(SAIDA, relatorio)
print(f"Resultados guardados em {SAIDA}")


# %% 10. Comparar o recorte central com o MediaPipe (executar 1 e 7a antes)

import mediapipe as mp
from PIL import Image, ImageOps

def recortar_mao(imagem, pontos, margem):
    largura, altura = imagem.size
    xs = [p.x * largura for p in pontos]
    ys = [p.y * altura for p in pontos]
    centro_x = (min(xs) + max(xs)) / 2
    centro_y = (min(ys) + max(ys)) / 2
    tamanho_mao = max(max(xs) - min(xs), max(ys) - min(ys))
    lado = min(largura, altura, max(1, round(tamanho_mao * (1 + 2 * margem))))
    # Perto de uma borda, deslocar o quadrado para dentro da fotografia.
    x = max(0, min(largura - lado, round(centro_x - lado / 2)))
    y = max(0, min(altura - lado, round(centro_y - lado / 2)))
    return imagem.crop((x, y, x + lado, y + lado))


MARGEM = 0.20  # Mais 20% da dimensão maior da mão em cada extremidade.
pasta_exp = PASTA / "experiencias"
opcoes = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(pasta_exp / "hand_landmarker.task")),
    num_hands=1,
)
fotos_mao = fotos.copy()  # Sem deteção, fica o recorte central da célula 7a.
detetadas = []
with mp.tasks.vision.HandLandmarker.create_from_options(opcoes) as detetor:
    for i, caminho in enumerate(caminhos):
        with Image.open(PASTA_FOTOS / caminho) as foto:
            imagem = ImageOps.exif_transpose(foto).convert("RGB")
            entrada = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(imagem))
            maos = detetor.detect(entrada).hand_landmarks
            detetadas.append(bool(maos))
            if maos:
                recorte = recortar_mao(imagem, maos[0], MARGEM)
                fotos_mao[i] = recorte.resize(IMG_SIZE, Image.Resampling.BILINEAR)

prob_mao = modelo_final.predict(fotos_mao, batch_size=BATCH_SIZE, verbose=0)
resumo = {}
for nome, probs in [("central", prob_fotos), ("mediapipe", prob_mao)]:
    previsto = probs.argmax(axis=1)
    correto = previsto == y_fotos
    alta_confianca = probs.max(axis=1) >= 0.95
    resumo[nome] = {
        "acertos": int(correto.sum()), "accuracy": float(correto.mean()),
        "f1_macro": float(f1_score(y_fotos, previsto, average="macro", zero_division=0)),
        "acertos_confianca_95": int((correto & alta_confianca).sum()),
        "erros_confianca_95": int((~correto & alta_confianca).sum()),
    }
    print(nome, resumo[nome])

comparacao = {
    "modelo": "modelo_final.keras", "versao_mediapipe": mp.__version__, "margem": MARGEM,
    "numero_fotos": len(fotos), "com_detecao": sum(detetadas),
    "sem_detecao": len(fotos) - sum(detetadas), "resultados": resumo,
    "previsoes_por_foto": [
        {"foto": caminho, "classe_real": classes[y_fotos[i]], "mao_detetada": detetadas[i],
         "central": classes[previstas[i]], "confianca_central": float(confiancas[i]),
         "mediapipe": classes[prob_mao[i].argmax()], "confianca_mediapipe": float(prob_mao[i].max())}
        for i, caminho in enumerate(caminhos)
    ],
}
with open(pasta_exp / "resultados_mediapipe.json", "w", encoding="utf-8") as f:
    json.dump(comparacao, f, indent=2, ensure_ascii=False)
print(f"Mão detetada em {sum(detetadas)} de {len(fotos)} fotos.")


# %% 11. Fine-tuning da EfficientNetB0 (executar apenas a célula 1 antes)

keras.utils.set_random_seed(SEED)
LR_AJUSTE = 0.00001
EPOCAS_AJUSTE = 2
ficheiro_original = SAIDA / "modelo_final.keras"
ficheiro_ajustado = SAIDA / "modelo_fine_tuning.keras"
original = keras.models.load_model(ficheiro_original, compile=False)
extrator_ft, topo_ft = original.layers[1:]
extrator_ft.trainable = True
base_ft = extrator_ft.get_layer("efficientnetb0")
for camada in base_ft.layers:
    ultima_convolucao = camada.name.startswith("block7a_") or camada.name == "top_conv"
    camada.trainable = ultima_convolucao and isinstance(
        camada, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D))
camadas_ft = [camada.name for camada in base_ft.layers if camada.trainable]
print("Convoluções a ajustar:", camadas_ft, flush=True)

# Reutilizar o extrator e o topo com os pesos guardados. A normalização fica
# em inferência e o Dropout do topo volta a estar ativo durante o treino.
entrada_ft = keras.Input(shape=(*IMG_SIZE, 3), name="imagem_rgb")
saida_ft = topo_ft(extrator_ft(entrada_ft, training=False))
ajustado = keras.Model(entrada_ft, saida_ft, name="SignLearn")
ajustado.compile(optimizer=keras.optimizers.Adam(LR_AJUSTE),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# O manifesto já mistura as classes. Aplicar o aumento a metade de cada lote.
aumento_ft = keras.Sequential([
    keras.layers.RandomBrightness(0.08, seed=SEED),
    keras.layers.RandomContrast(0.10, seed=SEED + 1),
    keras.layers.RandomTranslation(0.02, 0.02, fill_mode="reflect", seed=SEED + 2),
])

def aumentar_metade(imagens, etiquetas):
    meio = tf.shape(imagens)[0] // 2
    transformadas = aumento_ft(imagens[:meio], training=True)
    return tf.concat([transformadas, imagens[meio:]], axis=0), etiquetas

lotes_ft, y_ft = preparar_lotes(treino, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
lotes_val_ft, y_val_ft = preparar_lotes(validacao, PASTA_IMAGENS, IMG_SIZE, BATCH_SIZE)
dados_ft = tf.data.Dataset.zip((lotes_ft, tf.data.Dataset.from_tensor_slices(y_ft).batch(BATCH_SIZE)))
dados_val_ft = tf.data.Dataset.zip((lotes_val_ft, tf.data.Dataset.from_tensor_slices(y_val_ft).batch(BATCH_SIZE)))
dados_ft = dados_ft.map(aumentar_metade).prefetch(tf.data.AUTOTUNE)

# Guardar diretamente a época com menor perda de validação.
guardar_melhor = keras.callbacks.ModelCheckpoint(ficheiro_ajustado, monitor="val_loss",
                                               save_best_only=True, verbose=1)
hist_ft = ajustado.fit(dados_ft, validation_data=dados_val_ft, epochs=EPOCAS_AJUSTE,
                      callbacks=[guardar_melhor], verbose=2)

# Comparar os dois ficheiros nas mesmas imagens depois da escolha da época.
fotos_ft, y_fotos_ft, _ = carregar_fotos_proprias(PASTA_FOTOS, classes, IMG_SIZE)
comparacao_ft = []
for ficheiro in (ficheiro_original, ficheiro_ajustado):
    modelo = keras.models.load_model(ficheiro, compile=False)
    for nome, imagens, etiquetas in [("Validação Kaggle", lotes_val_ft, y_val_ft),
                                     ("Fotos próprias", fotos_ft, y_fotos_ft)]:
        probs = modelo.predict(imagens, verbose=0)
        previsto = probs.argmax(axis=1)
        correto = previsto == etiquetas
        alta = probs.max(axis=1) >= 0.95
        metricas = {
            "modelo": ficheiro.name, "conjunto": nome, "imagens": len(etiquetas),
            "acertos": int(correto.sum()), "accuracy": float(correto.mean()),
            "f1_macro": float(f1_score(etiquetas, previsto, average="macro", zero_division=0)),
            "acertos_confianca_95": int((correto & alta).sum()),
            "erros_confianca_95": int((~correto & alta).sum()),
        }
        comparacao_ft.append(metricas)
        print(metricas, flush=True)

with open(SAIDA / "resultados_fine_tuning.json", "w", encoding="utf-8") as f:
    json.dump({"learning_rate": LR_AJUSTE, "seed": SEED, "imagens_treino": len(treino),
               "camadas_base_ajustadas": camadas_ft, "historico": hist_ft.history,
               "melhor_epoca": int(np.argmin(hist_ft.history["val_loss"])) + 1,
               "comparacao": comparacao_ft}, f, indent=2, ensure_ascii=False)
