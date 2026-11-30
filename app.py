from datetime import date, datetime, timedelta
from pathlib import Path
import json

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


PASTA = Path(__file__).resolve().parent
RESULTADOS = PASTA / "resultados_meta3"
RECURSOS = PASTA / "recursos_app"
LIMIAR = 0.95
NOMES = {"del": "Apagar", "nothing": "Sem gesto", "space": "Espaço"}


@st.cache_resource
def carregar_modelo(nome):
    import keras
    return keras.models.load_model(RESULTADOS / nome, compile=False)


def preparar_entrada(imagem, resolucao):
    # Mesmo recorte central e mesmos valores RGB (0 a 255) da avaliação.
    largura, altura = imagem.size
    lado = min(largura, altura)
    x, y = (largura - lado) // 2, (altura - lado) // 2
    quadrado = imagem.crop((x, y, x + lado, y + lado))
    return np.array(quadrado.resize(resolucao, Image.Resampling.BILINEAR))


def mostrar_referencia(letra):
    # A ilustração está organizada por ordem alfabética, com sete letras por linha.
    linha, coluna = divmod(ord(letra) - ord("A"), 7)
    with Image.open(RECURSOS / "alfabeto_asl.png") as alfabeto:
        x, y = coluna * 128, linha * 128
        st.image(alfabeto.crop((x, y, x + 128, y + 128)), width=180)


def nova_tentativa():
    st.session_state.tentativa += 1


# --- Dias seguidos (estilo Duolingo) ---------------------------------------
# Um dia conta quando o utilizador analisa pelo menos uma fotografia. Conta a
# tentativa e não o acerto, porque o modelo falha muitas vezes em fotos novas.
# As datas ficam guardadas no navegador de cada utilizador (localStorage).
DIAS_SEMANA = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
CHAVE_DIAS = "signlearn_dias"


def hoje():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Europe/Lisbon")).date()
    except Exception:
        return date.today()


def ler_dias(guardado):
    if isinstance(guardado, str):
        try:
            guardado = json.loads(guardado)
        except ValueError:
            return set()
    if not isinstance(guardado, list):
        return set()
    dias = set()
    for texto in guardado:
        try:
            dias.add(date.fromisoformat(str(texto)))
        except ValueError:
            pass
    return dias


def dias_seguidos(dias, dia):
    # A sequência continua se o último dia foi hoje ou ontem. Caso contrário, é 0.
    atual = dia if dia in dias else dia - timedelta(days=1)
    total = 0
    while atual in dias:
        total += 1
        atual -= timedelta(days=1)
    return total


def desenhar_sequencia(local, dias):
    dia = hoje()
    total = dias_seguidos(dias, dia)
    segunda = dia - timedelta(days=dia.weekday())
    with local.container(border=True):
        esquerda, direita = st.columns([1, 2], vertical_alignment="center")
        with esquerda:
            st.metric("Dias seguidos", f"🔥 {total}")
        with direita:
            colunas = st.columns(7)
            for i, coluna in enumerate(colunas):
                d = segunda + timedelta(days=i)
                marca = "🔥" if d in dias else ("•" if d > dia else "○")
                coluna.markdown(f"<div style='text-align:center'>{DIAS_SEMANA[i]}<br>"
                                f"{marca}</div>", unsafe_allow_html=True)
            if dia in dias:
                st.caption("Hoje já praticaste. Volta amanhã para manter a sequência.")
            elif total:
                st.caption("Analisa uma fotografia hoje para manter a sequência.")
            else:
                st.caption("Analisa uma fotografia para começares uma sequência.")


st.set_page_config(page_title="SignLearn · Alfabeto ASL", page_icon="🤟", layout="centered")
with open(RESULTADOS / "inferencia.json", encoding="utf-8") as f:
    config = json.load(f)
classes = config["classes"]

st.title("SignLearn")
st.caption("Aprende o alfabeto da língua gestual americana (ASL).")

# Armazenamento no navegador (componente streamlit-local-storage). A chamada não
# bloqueia: devolve os dados assim que o navegador responde e a página atualiza.
# Se o componente falhar, a sequência vale só para esta sessão.
try:
    from streamlit_local_storage import _st_local_storage
except Exception:
    _st_local_storage = None

if "dias_sessao" not in st.session_state:
    st.session_state.dias_sessao = set()


# Lido uma só vez por execução (o Streamlit não aceita a mesma chave duas vezes).
guardado_no_navegador = None
if _st_local_storage:
    itens = _st_local_storage(method="getAll", key="ler_dias", default={})
    if isinstance(itens, dict):
        guardado_no_navegador = itens.get(CHAVE_DIAS)


def todos_os_dias():
    # O navegador responde um instante depois de a página abrir. Por isso, juntar
    # sempre o que está guardado com o que foi feito nesta sessão.
    return ler_dias(guardado_no_navegador) | st.session_state.dias_sessao


espaco_sequencia = st.empty()
desenhar_sequencia(espaco_sequencia, todos_os_dias())

modo = st.segmented_control("Modo", ["Reconhecer", "Aprender"], default="Reconhecer",
                            required=True, label_visibility="collapsed")
st.divider()

letra = None
st.header("Reconhecer um gesto" if modo == "Reconhecer" else "Praticar uma letra")
guia, captura = st.columns([1, 1.5], gap="medium")
with guia, st.container(border=True):
    if modo == "Aprender":
        letra = st.selectbox("Letra a praticar", [c for c in classes if len(c) == 1])
        mostrar_referencia(letra)
        if letra in ("J", "Z"):
            dedo = "mindinho" if letra == "J" else "indicador"
            st.caption(f"Traça um {letra} com o {dedo}. A fotografia só permite comparar uma posição.")
        else:
            st.caption("Observa a posição dos dedos e a orientação da palma. Depois, tenta reproduzir o gesto.")
    else:
        st.subheader("Enquadramento")
        st.image(str(RECURSOS / "exemplo_enquadramento.jpg"), width=190)
        st.caption("Centra a mão, deixa as pontas dos dedos visíveis e usa um fundo simples.")

if "tentativa" not in st.session_state:
    st.session_state.tentativa = 0
with captura:
    origem = st.radio("A tua fotografia", ["Ficheiro", "Webcam"], horizontal=True)
    chave = f"{modo}-{letra}-{origem}-{st.session_state.tentativa}"
    if origem == "Ficheiro":
        foto = st.file_uploader("Carregar fotografia", type=["jpg", "jpeg", "png"], key=chave)
    else:
        foto = st.camera_input("Tirar fotografia", key=chave,
                               help="Permite o acesso à câmara no navegador ou escolhe Ficheiro.")

if foto is None:
    st.stop()

try:
    with Image.open(foto) as original:
        imagem = ImageOps.exif_transpose(original).convert("RGB")
except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
    st.error("Não foi possível ler esta fotografia. Experimenta outro ficheiro JPG ou PNG.")
    st.stop()

with captura:
    st.image(imagem, caption="A tua fotografia", width=300)
with st.spinner("A analisar o gesto…"):
    modelo = carregar_modelo(config["modelo"])
    entrada = preparar_entrada(imagem, tuple(config["resolucao"]))
    probabilidades = modelo(entrada[None, ...], training=False).numpy()[0]

if hoje() not in todos_os_dias():
    st.session_state.dias_sessao.add(hoje())
    dias = todos_os_dias()
    desenhar_sequencia(espaco_sequencia, dias)
    if _st_local_storage:
        recentes = sorted(d.isoformat() for d in dias)[-60:]
        _st_local_storage(method="setItem", itemKey=CHAVE_DIAS,
                          itemValue=json.dumps(recentes), key="gravar_dias")

ordem = np.argsort(-probabilidades)
classe = classes[ordem[0]]
nome = NOMES.get(classe, classe)
valor = float(probabilidades[ordem[0]])
st.subheader("Leitura do modelo")
if valor < LIMIAR:
    st.warning("Não foi possível reconhecer o gesto com confiança suficiente. "
               "Experimenta mudar a iluminação ou o enquadramento.")
else:
    st.markdown(f"**Hipótese do modelo · {nome}**")
    st.write(f"Pontuação atribuída a esta classe: {valor:.1%}".replace(".", ","))
    if letra:
        if classe == letra:
            st.write("A hipótese coincide com a letra escolhida. Compara a tua mão com a referência.")
        else:
            st.write(f"Estás a praticar {letra}. Compara a posição dos dedos com a referência e tenta novamente.")
st.caption("Mesmo com uma pontuação alta, a hipótese pode estar errada. "
           "Nas fotos do projeto, só 37 das 82 previsões com pontuação ≥ 95% estavam corretas.")

with st.expander("Ver probabilidades das 29 classes", expanded=valor >= LIMIAR):
    st.caption("Pontuações atribuídas pelo modelo, da mais alta à mais baixa.")
    tabela = [{"Classe": NOMES.get(classes[i], classes[i]), "Probabilidade (%)": float(100 * probabilidades[i])}
              for i in ordem]
    st.dataframe(tabela, hide_index=True, height=215, column_config={
        "Probabilidade (%)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=100)
    })

st.button("Testar outra fotografia", on_click=nova_tentativa, type="primary")