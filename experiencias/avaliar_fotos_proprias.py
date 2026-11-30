# %% 1. Caminhos e configuração da experiência

import json
import sys
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

PASTA_EXPERIENCIAS = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_EXPERIENCIAS.parent
if str(PASTA_EXPERIENCIAS) not in sys.path:
    sys.path.insert(0, str(PASTA_EXPERIENCIAS))

from modelo_signlearn import carregar_fotos_proprias, criar_extrator

PASTA_FOTOS = PASTA_PROJETO.parent / "TP-Meta1" / "asl_proprio"
PASTA_TOPOS = PASTA_EXPERIENCIAS / "modelos_aumento"
FICHEIRO_RESULTADOS = PASTA_EXPERIENCIAS / "resultados_fotos_proprias.json"

with open(PASTA_PROJETO / "dataset.json", encoding="utf-8") as f:
    classes = json.load(f)["classes"]

with open(PASTA_EXPERIENCIAS / "resultados_aumento.json", encoding="utf-8") as f:
    ensaio = json.load(f)

IMG_SIZE = tuple(ensaio["resolucao"])
BATCH_SIZE = ensaio["batch_size"]


# %% 2. Preparar as 10 fotos por classe como na Meta I, à resolução do piloto

fotos, y_real, caminhos = carregar_fotos_proprias(PASTA_FOTOS, classes, IMG_SIZE)
print(f"{len(fotos)} fotos próprias, {len(classes)} classes.", flush=True)


# %% 3. Extrair as características uma vez e avaliar os dois topos guardados

extrator = criar_extrator("EfficientNetB0", keras.applications.EfficientNetB0, IMG_SIZE)
caracteristicas = extrator.predict(fotos, batch_size=BATCH_SIZE, verbose=0)
resultados = {}
previsoes_por_foto = {}

for nome in ("original", "com_aumento"):
    topo = keras.models.load_model(PASTA_TOPOS / f"topo_{nome}.keras", compile=False)
    probabilidades = topo.predict(caracteristicas, batch_size=BATCH_SIZE, verbose=0)
    y_previsto = np.argmax(probabilidades, axis=1)
    confianca = np.max(probabilidades, axis=1)
    corretas = y_previsto == y_real

    resumo = {
        "acertos": int(corretas.sum()),
        "erros": int((~corretas).sum()),
        "accuracy": float(accuracy_score(y_real, y_previsto)),
        "f1_macro": float(f1_score(y_real, y_previsto, average="macro", zero_division=0)),
    }
    for grupo, valores in [("confianca_acertos", confianca[corretas]),
                           ("confianca_erros", confianca[~corretas])]:
        resumo[grupo] = {
            "media": float(np.mean(valores)) if len(valores) else None,
            "mediana": float(np.median(valores)) if len(valores) else None,
        }
    resultados[nome] = resumo
    print(nome, json.dumps(resumo, indent=2), flush=True)

    previsoes_por_foto[nome] = [
        {"foto": caminho, "classe_real": classes[real], "classe_prevista": classes[prevista],
         "confianca": float(valor)}
        for caminho, real, prevista, valor in zip(caminhos, y_real, y_previsto, confianca, strict=True)
    ]


# %% 4. Guardar as métricas e as previsões para consulta

with open(FICHEIRO_RESULTADOS, "w", encoding="utf-8") as f:
    json.dump({
        "numero_fotos": len(fotos),
        "classes": classes,
        "resolucao": IMG_SIZE,
        "resultados": resultados,
        "previsoes_por_foto": previsoes_por_foto,
    }, f, indent=2, ensure_ascii=False)
    f.write("\n")

print(f"Resultados guardados em {FICHEIRO_RESULTADOS}")
