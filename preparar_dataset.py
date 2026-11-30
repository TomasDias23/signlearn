# %% 1. Imports, configuração e caminhos

import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
IMAGENS_POR_CLASSE = 1000
IMG_SIZE_META1 = 64
PERCENTAGENS_TREINO = (25, 50, 75, 100)
EXTENSOES = {".jpg", ".jpeg", ".png"}

PASTA_IMAGENS = Path(r"C:\datasets\asl\asl_alphabet_train\asl_alphabet_train")
CACHE_META1 = Path(r"C:\datasets\asl_spyder\max_1000_64x64_seed42")
MANIFESTO = Path(__file__).resolve().with_name("dataset.json")


# %% 2. Selecionar as mesmas 1000 imagens por classe da Meta I

classes = np.load(CACHE_META1 / "classes.npy").tolist()
pastas = sorted(pasta.name for pasta in PASTA_IMAGENS.iterdir() if pasta.is_dir())
if len(classes) != 29 or pastas != classes:
    raise ValueError("As pastas de imagens não correspondem às 29 classes da Meta I.")

# A ordem das pastas e dos ficheiros faz parte da amostragem original.
rng_selecao = np.random.default_rng(SEED)
caminhos_selecionados = []
etiquetas_selecionadas = []

for indice_classe, classe in enumerate(classes):
    imagens = sorted([
        ficheiro
        for ficheiro in (PASTA_IMAGENS / classe).iterdir()
        if ficheiro.is_file() and ficheiro.suffix.lower() in EXTENSOES
    ])
    if len(imagens) < IMAGENS_POR_CLASSE:
        raise ValueError(f"A classe {classe} tem apenas {len(imagens)} imagens.")

    indices = rng_selecao.choice(len(imagens), size=IMAGENS_POR_CLASSE, replace=False)
    caminhos_selecionados.extend(imagens[i] for i in indices)
    etiquetas_selecionadas.extend([indice_classe] * IMAGENS_POR_CLASSE)

caminhos_selecionados = np.array(caminhos_selecionados, dtype=object)
etiquetas_selecionadas = np.array(etiquetas_selecionadas, dtype=np.int32)


# %% 3. Reproduzir a divisão estratificada de 70% / 15% / 15%

caminhos_train, caminhos_temp, y_train, y_temp = train_test_split(
    caminhos_selecionados, etiquetas_selecionadas,
    test_size=0.30, random_state=SEED, stratify=etiquetas_selecionadas
)
caminhos_val, caminhos_test, y_val, y_test = train_test_split(
    caminhos_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

divisao = {
    "train": (caminhos_train, y_train),
    "val": (caminhos_val, y_val),
    "test": (caminhos_test, y_test),
}


# %% 4. Criar os quatro subconjuntos equilibrados de treino

# Baralhar uma vez por classe. Cada subconjunto usa o início da mesma lista,
# por isso as amostras dos 25% também pertencem aos 50%, 75% e 100%.
rng_subconjuntos = np.random.default_rng(SEED)
ordem_por_classe = []
for indice_classe in range(len(classes)):
    indices_classe = np.flatnonzero(y_train == indice_classe)
    ordem_por_classe.append(rng_subconjuntos.permutation(indices_classe))

subconjuntos = {}
for percentagem in PERCENTAGENS_TREINO:
    indices_treino = []
    for ordem in ordem_por_classe:
        quantidade = len(ordem) * percentagem // 100
        indices_treino.extend(ordem[:quantidade].tolist())

    # Manter a ordem do treino original no manifesto.
    subconjuntos[str(percentagem)] = sorted(indices_treino)


# %% 5. Verificar a divisão original e guardar o manifesto

# Verificar e guardar na mesma célula para só escrever o JSON após os testes.
caminhos_usados = set()
por_classe_esperado = {"train": 700, "val": 150, "test": 150}

for nome, (caminhos, etiquetas) in divisao.items():
    esperado = por_classe_esperado[nome]
    contagens = np.bincount(etiquetas, minlength=len(classes))
    if not np.all(contagens == esperado):
        raise ValueError(f"Distribuição inesperada no conjunto {nome}.")

    caminhos_conjunto = set(caminhos)
    if len(caminhos_conjunto) != len(caminhos) or caminhos_usados & caminhos_conjunto:
        raise ValueError(f"Há caminhos repetidos no conjunto {nome} ou entre conjuntos.")
    caminhos_usados.update(caminhos_conjunto)

    etiquetas_antigas = np.load(CACHE_META1 / f"y_{nome}.npy")
    imagens_antigas = np.load(CACHE_META1 / f"X_{nome}.npy", mmap_mode="r")
    if not np.array_equal(etiquetas, etiquetas_antigas):
        raise ValueError(f"As etiquetas de {nome} diferem da cache da Meta I.")
    if imagens_antigas.shape != (len(caminhos), IMG_SIZE_META1, IMG_SIZE_META1, 3):
        raise ValueError(f"Dimensões inesperadas na cache de {nome}.")

    # Os píxeis confirmam a identidade e a ordem de imagens da mesma classe.
    for indice, caminho in enumerate(caminhos):
        with Image.open(caminho) as imagem:
            rgb = imagem.convert("RGB")
            redimensionada = rgb.resize((IMG_SIZE_META1, IMG_SIZE_META1), Image.Resampling.BILINEAR)
            if not np.array_equal(np.asarray(redimensionada), imagens_antigas[indice]):
                raise ValueError(
                    f"A imagem {indice} de {nome} difere da cache da Meta I: {caminho}"
                )
    print(f"{nome}: {len(caminhos):,} imagens verificadas, {esperado} por classe.", flush=True)

registos = {}
for nome, (caminhos, etiquetas) in divisao.items():
    registos[nome] = []
    for caminho, etiqueta in zip(caminhos, etiquetas, strict=True):
        registos[nome].append({
            "path": caminho.relative_to(PASTA_IMAGENS).as_posix(),
            "label": int(etiqueta),
        })

manifesto = {
    "seed": SEED,
    "classes": classes,
    "splits": registos,
    "train_subsets": subconjuntos,
}
MANIFESTO.parent.mkdir(parents=True, exist_ok=True)
with open(MANIFESTO, "w", encoding="utf-8") as f:
    json.dump(manifesto, f, indent=2, ensure_ascii=False)
    f.write("\n")

for percentagem, indices in subconjuntos.items():
    por_classe = len(indices) // len(classes)
    print(f"Treino {percentagem}%: {len(indices):,} imagens, {por_classe} por classe.")
print(f"Manifesto guardado em {MANIFESTO}")
