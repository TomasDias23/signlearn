# SignLearn · Meta III

## Aplicação web (link público)

**https://signlearn-ic.streamlit.app/**

A aplicação está publicada no Streamlit Community Cloud e abre sem login.
Se estiver em suspensão por inatividade (acontece após 12 horas sem visitas),
carregar em **Yes, get this app back up!** e esperar cerca de um minuto.

## Abrir a aplicação localmente

Na pasta do projeto, com o ambiente Python ativo, executar:

```sh
python -m streamlit run app.py
```

Num ambiente novo, instalar primeiro as dependências da aplicação com
`python -m pip install -r requirements.txt`. A versão local foi testada com
Python 3.14. A aplicação carrega `resultados_meta3/modelo_final.keras` e
`resultados_meta3/inferencia.json`. Usa as imagens de `recursos_app/` e pode ser
executada independentemente dos scripts de treino.

Em **Reconhecer**, o utilizador carrega uma fotografia JPG/PNG ou tira uma
fotografia pela webcam. Em **Aprender**, escolhe uma das 26 letras e compara a
sua tentativa com a ilustração. Os dois modos usam a mesma previsão e mostram as
29 probabilidades. Abaixo de 95% a aplicação indica que o reconhecimento foi
inconclusivo. A partir de 95% apresenta a classe como hipótese. Nas fotografias
próprias, 45 das 82 previsões acima ou iguais a este limiar estavam erradas.
O botão **Testar outra fotografia** limpa a tentativa e conserva a letra escolhida.

No topo, a caixa **Dias seguidos** conta os dias consecutivos em que o utilizador
analisou pelo menos uma fotografia (conta a tentativa, não o acerto) e mostra a
semana atual. As datas ficam guardadas no navegador de cada utilizador. A
aplicação usa para isso o pacote `streamlit-local-storage`.

A fotografia de enquadramento é da coleção própria da Meta I. As ilustrações foram
recortadas do alfabeto de Darren Stone, publicado em domínio público, e agrupadas
por ordem alfabética para consulta local. [Ilustração original no Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Asl_alphabet_gallaudet.png)

## Organização do projeto

- `SignLearn_MetaIII.py` é o ponto de entrada para os ensaios e o treino final da Meta III.
- `preparar_dataset.py` e `dataset.json` definem a divisão comum dos dados.
- `graficos.py` reúne as funções para gerar as figuras.
- `experiencias/` guarda os scripts, resultados, modelos e figura dos ensaios anteriores.

## Executar os ensaios da Meta III

Abrir `SignLearn_MetaIII.py` no Spyder e executar as células `# %%` pela
ordem indicada. O script usa o manifesto `dataset.json`. Se for preciso
regenerá-lo, seguir os passos em **Gerar o manifesto**.

O ambiente deve ter TensorFlow, Keras, NumPy, Pillow, scikit-learn, SwarmPackagePy,
Matplotlib e openpyxl. O programa reutiliza `experiencias/modelo_signlearn.py`
para carregar os lotes e construir o modelo. A escolha dos hiperparâmetros usa o F1 macro médio na validação
dos finalistas nas seeds 42, 43 e 44. O classificador exportado é o da
experiência com 100% do treino e seed 42.

Na célula 4, GWO e Random Search usam a mesma função objetivo e uma cache por
método. Cada pesquisa dispõe de até 20 treinos distintos, com a mesma duração
de dez épocas. Na célula 5, a melhor configuração de cada método e a referência
(learning rate 0,001 e Dense de 128 unidades) são comparadas nos 25% de treino.
A célula 6 usa a configuração escolhida com os quatro tamanhos. As fotos comuns
a dois tamanhos conservam a mesma transformação.

Para testar os limiares no Spyder, executar apenas as células **1 e 7a**.
A célula 7a carrega o modelo final guardado e classifica as 290 fotos próprias
uma vez. Uma previsão é aceite quando a maior probabilidade de saída é igual
ou superior ao limiar. O ficheiro `resultados_meta3/limiares_confianca.json`
guarda cada previsão e as contagens por limiar. A cobertura é a fração de fotos
aceites. A accuracy entre as aceites é a fração dessas respostas que está correta.
Estas fotos já informaram a escolha do aumento de dados nos ensaios anteriores.
Na execução completa, a célula 7b reutiliza as previsões das fotos próprias
e calcula também as métricas do teste Kaggle.

Para comparar o recorte central com a localização da mão, executar **1, 7a e 10**
no Spyder. A célula 10 usa `mediapipe==1.2.3` e os pesos do detetor guardados em
`experiencias/hand_landmarker.task`. Os pontos da mão definem o centro e o tamanho
de um quadrado, com uma margem de 20% da dimensão maior da mão em cada lado,
limitada pelas bordas da imagem. Quando o detetor não encontra mão, a foto conserva
o recorte central. As duas versões passam pelo mesmo classificador guardado.
`experiencias/resultados_mediapipe.json` reúne as métricas e as previsões emparelhadas.
[Pesos oficiais do detetor, versão 1](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)

A pasta `resultados_meta3/` recebe o classificador
`modelo_final.keras`, a configuração de inferência `inferencia.json` e
os resultados em `resultados_meta3.json` e `resultados_meta3.xlsx`.
Os gráficos ficam em `resultados_meta3/graficos/`. Depois de um treino completo,
as células 1 e 9 permitem regenerar o Excel e os gráficos a partir do JSON.
Nas tabelas de ensaios, `tempo_s` mede o ajuste do topo denso, em segundos.
O tempo total de pesquisa inclui também a avaliação de cada candidato.

## Divisão do dataset

O ficheiro `dataset.json` indica que imagens originais pertencem ao treino,
à validação e ao teste. A divisão de 70% / 15% / 15% é a mesma da Meta I,
também usada na Meta II. O script compara as etiquetas e os píxeis de cada
imagem com a cache histórica, usando o redimensionamento da Meta I para essa
comparação. As imagens originais ficam disponíveis para o pré-processamento
do modelo de transferência de aprendizagem.

| Conjunto | Imagens por classe | Total |
| --- | ---: | ---: |
| Treino 25% | 175 | 5 075 |
| Treino 50% | 350 | 10 150 |
| Treino 75% | 525 | 15 225 |
| Treino 100% | 700 | 20 300 |
| Validação | 150 | 4 350 |
| Teste | 150 | 4 350 |

As percentagens referem-se às 20 300 imagens de treino. A amostragem é
reprodutível com a seed 42 e cada subconjunto contém o anterior. As mesmas
imagens de validação e de teste servem para todas as experiências. O teste é
reservado para a avaliação final.

## Gerar o manifesto

Abrir `preparar_dataset.py` no Spyder e executar as cinco células `# %%`
pela ordem indicada, num ambiente com NumPy, Pillow e scikit-learn.
A última célula verifica a divisão contra a cache antes de guardar o JSON.
Também é possível executar o ficheiro completo no terminal, a partir de
`TP-Meta3`.

```powershell
python preparar_dataset.py
```

Os caminhos `PASTA_IMAGENS`, `CACHE_META1` e `MANIFESTO` estão na primeira
célula. Por omissão, o script lê as imagens e a cache de `C:\datasets` e
guarda `dataset.json` ao lado do ficheiro Python. O manifesto guarda caminhos
relativos e pode ser reutilizado com o mesmo dataset noutra pasta.

## Usar o manifesto no treino

- `classes` contém os nomes das classes na ordem dos índices de saída.
- `splits.train`, `splits.val` e `splits.test` contêm registos com `path`,
  relativo à pasta que contém as 29 classes, e `label`, o índice em `classes`.
- `train_subsets` contém as posições em `splits.train` para cada percentagem.
  Para treinar com 25%, usar `[train[i] for i in train_subsets["25"]]`, em que
  `train` é a lista `splits.train`.

## Experiências anteriores

Os ficheiros de código e os resultados referidos nesta secção estão em
`experiencias/`. Os scripts leem o manifesto e as funções de gráficos na
pasta principal.

### Comparar as arquiteturas pré-treinadas

Executar as seis células de `comparar_arquiteturas.py` no Spyder, num ambiente
com TensorFlow, Keras, NumPy e scikit-learn. Na primeira execução, o Keras
descarrega os pesos ImageNet quando estes ainda não existem na sua cache.

O piloto usa 25% do treino, a validação fixa, resolução de 160×160 e seed 42.
A base de cada modelo fica congelada e extrai as características uma vez.
Ambas usam dez épocas para treinar o mesmo topo e recuperam os pesos da época
com menor perda de validação. O ficheiro `resultados_piloto.json` guarda a
configuração, F1 macro e accuracy na validação, tempos de extração e treino,
e a latência em CPU para uma imagem já redimensionada, após aquecimento.

### Testar o aumento de dados

Executar as seis células de `comparar_aumento.py` no mesmo ambiente do piloto,
com Matplotlib para a figura. A experiência usa o mesmo extrator EfficientNetB0
congelado e o mesmo topo denso. Os dois scripts partilham o carregamento das
imagens e a criação dos modelos em `modelo_signlearn.py`.

A célula 2 seleciona 87 das 175 imagens de treino de cada classe. A célula 3
extrai as características originais. Na célula 4, as imagens selecionadas recebem
variações de brilho (até 8% da escala dos píxeis), contraste (até 10%) e posição
(até 2% em cada eixo, com preenchimento por reflexão). As características destas imagens substituem as originais
na segunda versão do treino. A figura `exemplos_aumento.png`, gerada por
`graficos.py`, mostra quatro pares usados na experiência.

A célula 5 treina dois topos com a mesma seed e guarda-os em `modelos_aumento/`.
Cada topo recebe as características da EfficientNetB0. A última célula guarda
as métricas obtidas nas mesmas 4 350 imagens originais de validação em
`resultados_aumento.json`.

O primeiro ensaio, registado em `resultados_aumento_5pct.json`, usou deslocamentos
até 5% e preenchimento pelo píxel mais próximo. Na grelha de exemplos, o dedo da
letra Z atingiu a margem e a moldura azul alargou-se. Isso motivou o ajuste para
2% e o preenchimento por reflexão no ensaio final.

### Avaliar os dois modelos nas fotografias próprias

Executar as quatro células de `avaliar_fotos_proprias.py` no Spyder. O script
lê `asl_proprio` na pasta da Meta I e aplica a orientação EXIF, o recorte
quadrado central e o redimensionamento bilinear para 160×160. A EfficientNetB0
extrai as características uma vez. Cada topo guardado em `modelos_aumento/`
classifica as mesmas 290 fotos.

O ficheiro `resultados_fotos_proprias.json` guarda a accuracy, o F1 macro,
a média e a mediana da confiança nos acertos e nos erros, e a previsão por
fotografia. A confiança é a maior das 29 probabilidades de saída do modelo.
Na coleção original, os ficheiros 1 a 5 de G coincidem com os correspondentes
de H, e os ficheiros 1 e 2 de F também são idênticos. A avaliação inclui todos
os ficheiros e usa as etiquetas das respetivas pastas.
