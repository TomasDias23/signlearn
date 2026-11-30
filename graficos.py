import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def guardar_exemplos_aumento(originais, aumentadas, nomes, destino):
    """Guarda quatro pares de imagens originais e transformadas em PNG."""
    figura = Figure(figsize=(9, 5), layout="constrained")
    eixos = figura.subplots(2, 4)
    figura.suptitle("Exemplos de aumento de dados")

    for coluna, (original, aumentada, nome) in enumerate(
        zip(originais, aumentadas, nomes, strict=True)
    ):
        for linha, imagem, legenda in (
            (0, original, "Original"),
            (1, aumentada, "Transformada"),
        ):
            eixo = eixos[linha, coluna]
            eixo.imshow(np.clip(imagem, 0, 255).astype(np.uint8))
            eixo.set_title(f"{nome} · {legenda}", fontsize=10)
            eixo.set_axis_off()

    figura.savefig(destino, dpi=160)


def _guardar_graficos(pasta, relatorio):
    pasta.mkdir(parents=True, exist_ok=True)
    pesquisa = relatorio["pesquisa"]
    metodos = list(dict.fromkeys(registo["metodo"] for registo in pesquisa))

    figura_progresso = Figure(figsize=(8, 4.5), layout="constrained")
    progresso = figura_progresso.subplots()
    figura_sensibilidade = Figure(figsize=(9, 4.5), layout="constrained")
    eixos = figura_sensibilidade.subplots(1, 2, sharey=True)

    for metodo in metodos:
        ensaios = sorted(
            (registo for registo in pesquisa if registo["metodo"] == metodo),
            key=lambda registo: registo["ordem"],
        )
        valores = [registo["f1_macro"] for registo in ensaios]
        progresso.step(
            range(1, len(ensaios) + 1), np.maximum.accumulate(valores),
            where="post", label=metodo,
        )
        for eixo, parametro in zip(eixos, ("learning_rate", "unidades")):
            eixo.scatter(
                [registo[parametro] for registo in ensaios], valores,
                alpha=0.72, label=metodo,
            )

    progresso.set(
        title="Evolução da pesquisa de hiperparâmetros",
        xlabel="Treinos efetivamente realizados",
        ylabel="Melhor F1 macro na validação",
    )
    progresso.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    progresso.grid(alpha=0.2)
    progresso.legend()

    figura_sensibilidade.suptitle("Sensibilidade aos hiperparâmetros do topo")
    eixos[0].set(xlabel="Learning rate", xscale="log", ylabel="F1 macro na validação")
    eixos[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    eixos[1].set_xlabel("Neurónios da camada densa")
    eixos[1].legend()
    for eixo in eixos:
        eixo.grid(alpha=0.2)

    tamanhos = sorted(relatorio["tamanhos"], key=lambda registo: registo["percentagem"])
    percentagens = [registo["percentagem"] for registo in tamanhos]
    figura_tamanho = Figure(figsize=(8, 4.5), layout="constrained")
    eixo = figura_tamanho.subplots()
    valores = [registo["f1_macro"] for registo in tamanhos]
    eixo.plot(percentagens, valores, "o-")
    for percentagem, valor in zip(percentagens, valores):
        eixo.annotate(f"{100 * valor:.2f}%", (percentagem, valor), xytext=(0, 8),
                      textcoords="offset points", ha="center")
    eixo.margins(x=0.08, y=0.15)
    eixo.set(
        title="Impacto do tamanho do conjunto de treino",
        xlabel="Proporção dos exemplos de treino",
        ylabel="F1 macro na validação",
    )
    eixo.set_xticks(percentagens, [f"{percentagem}%" for percentagem in percentagens])
    eixo.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    eixo.grid(alpha=0.2)

    graficos = []
    for nome, figura in (
        ("evolucao_pesquisa", figura_progresso),
        ("sensibilidade_hiperparametros", figura_sensibilidade),
        ("tamanho_treino", figura_tamanho),
    ):
        caminho = pasta / f"{nome}.png"
        figura.savefig(caminho, dpi=160)
        graficos.append(caminho)

    classes = relatorio["classes"]
    for indice, (conjunto, matriz) in enumerate(relatorio["matrizes"].items(), start=1):
        figura = Figure(figsize=(9, 8), layout="constrained")
        eixo = figura.subplots()
        imagem = eixo.imshow(matriz, cmap="Blues", vmin=0)
        eixo.set(title=f"Matriz de confusão · {conjunto}", xlabel="Classe prevista", ylabel="Classe real")
        eixo.set_xticks(range(len(classes)), classes, rotation=50, ha="right", fontsize=8)
        eixo.set_yticks(range(len(classes)), classes, fontsize=8)
        figura.colorbar(imagem, ax=eixo, shrink=0.8, label="Imagens")
        figura.savefig(pasta / f"matriz_confusao_{indice}.png", dpi=180)

    return graficos


def exportar_resultados(pasta, relatorio):
    """Guarda as experiências, as matrizes de confusão e os gráficos da Meta III."""
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    pasta = Path(pasta)
    graficos = _guardar_graficos(pasta / "graficos", relatorio)
    livro = Workbook()
    livro.remove(livro.active)
    cabecalho = PatternFill("solid", fgColor="243B53")
    letra = Font(bold=True, color="FFFFFF")

    anteriores = []
    for ficheiro, conjunto in (
        ("resultados_piloto.json", "Validação Kaggle"),
        ("resultados_aumento_5pct.json", "Validação Kaggle"),
        ("resultados_aumento.json", "Validação Kaggle"),
        ("resultados_fotos_proprias.json", "Fotos próprias"),
    ):
        caminho = pasta.parent / "experiencias" / ficheiro
        if caminho.is_file():
            with open(caminho, encoding="utf-8") as f:
                experiencia = json.load(f)
            for modelo, metricas in experiencia["resultados"].items():
                anteriores.append({"ficheiro": ficheiro, "modelo": modelo,
                                   "conjunto": conjunto, **metricas})

    tabelas = {
        "Avaliação final": relatorio["avaliacao"],
        "Métodos de pesquisa": relatorio["metodos"],
        "Finalistas": relatorio["finalistas"],
        "Média dos finalistas": relatorio["medias_finalistas"],
        "Tamanho do treino": relatorio["tamanhos"],
        "Ensaios de pesquisa": relatorio["pesquisa"],
        "Experiências anteriores": anteriores,
        "Configuração": [
            {"opção": chave, "valor": valor}
            for chave, valor in relatorio["configuracao"].items()
        ],
    }
    for nome, registos in tabelas.items():
        if not registos:
            continue
        folha = livro.create_sheet(nome)
        chaves = list(dict.fromkeys(chave for registo in registos for chave in registo))
        folha.append([chave.replace("_", " ") for chave in chaves])
        for registo in registos:
            valores = [registo.get(chave) for chave in chaves]
            folha.append([
                json.dumps(valor, ensure_ascii=False) if isinstance(valor, (dict, list, tuple)) else valor
                for valor in valores
            ])
        for coluna, chave in enumerate(chaves, start=1):
            titulo = folha.cell(1, coluna)
            titulo.fill = cabecalho
            titulo.font = letra
            largura = len(titulo.value)
            for linha in range(2, folha.max_row + 1):
                celula = folha.cell(linha, coluna)
                valor = celula.value
                if isinstance(valor, float):
                    if chave.startswith(("f1", "accuracy", "precision", "recall", "melhor_f1")):
                        celula.number_format = "0.00%"
                    elif chave == "learning_rate":
                        celula.number_format = "0.000000"
                    else:
                        celula.number_format = "0.0000"
                    largura = max(largura, 10)
                elif valor is not None:
                    largura = max(largura, len(str(valor)))
            folha.column_dimensions[get_column_letter(coluna)].width = min(max(largura + 3, 11), 65)
        folha.freeze_panes = "A2"
        folha.auto_filter.ref = folha.dimensions

    folha = livro.create_sheet("Matrizes de confusão")
    classes = relatorio["classes"]
    folha.column_dimensions["A"].width = 26
    for coluna in range(2, len(classes) + 2):
        folha.column_dimensions[get_column_letter(coluna)].width = 9
    for conjunto, matriz in relatorio["matrizes"].items():
        folha.append([conjunto])
        folha.cell(folha.max_row, 1).font = Font(bold=True)
        folha.append(["Real / Prevista", *classes])
        for celula in folha[folha.max_row]:
            celula.fill = cabecalho
            celula.font = letra
        for classe, previsoes in zip(classes, matriz, strict=True):
            folha.append([classe, *previsoes])
        folha.append([None])
    folha.freeze_panes = "B3"

    folha = livro.create_sheet("Gráficos")
    linha = 1
    for caminho in graficos:
        imagem = Image(caminho)
        imagem.height = round(imagem.height * 740 / imagem.width)
        imagem.width = 740
        folha.add_image(imagem, f"A{linha}")
        linha += imagem.height // 20 + 3

    livro.save(pasta / "resultados_meta3.xlsx")
