"""Demonstração local do ponto de controle. Rodar na raiz do repositório:

    python -m streamlit run app/painel.py

A tela tem três estados: pronto, executando e resultado. O fluxo registra só eventos; os
quadros exibidos ficam na memória.
"""

import atexit
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import streamlit as st

from epi.ambiente import RAIZ, configurar_ultralytics

configurar_ultralytics()  # antes de qualquer importação do ultralytics

from epi import clp, fluxo, painel
from epi.associacao import EPIS

VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}
ALTURA_VIDEO = 360  # com os avisos, cabe sem rolagem em 1366 x 768

# Nenhum movimento além do próprio vídeo; o aviso de execução é o texto estático da tela.
ESTILO = """<style>
*, *::before, *::after {
  animation: none !important; transition: none !important; scroll-behavior: auto !important;
}
[data-testid="stStatusWidget"] { display: none !important; }
[data-stale="true"] { opacity: 1 !important; }
[data-testid="stMainBlockContainer"] { padding-top: 3rem; padding-bottom: 0.5rem; }
table { font-variant-numeric: tabular-nums; }
/* O sinal do CLP é o maior texto da tela, legível a alguns passos. */
[data-testid="stAlertContainer"] h3 { font-size: 2.5rem; line-height: 1.15; padding: 0.15rem 0; }
[data-testid="stAlertContainer"] p { margin-bottom: 0; }
</style>"""

SINAL_NA_TELA = {
    None: (st.info, ":material/pause_circle:", "SEM DECISÃO"),
    "LIBERADO": (st.success, ":material/check_circle:", "LIBERADO"),
    "BLOQUEADO": (st.error, ":material/block:", "BLOQUEADO"),
    "INDETERMINADO": (st.warning, ":material/help:", "INDETERMINADO"),
    painel.DESCONHECIDO: (st.error, ":material/error:", painel.DESCONHECIDO),
}
ESTADOS = {
    "PRESENTE": ":material/check: Presente",
    "AUSENTE": ":material/close: **Ausente**",
    "INCERTO": ":material/question_mark: Incerto",
}


@st.cache_resource
def recursos():
    """Um por servidor: só uma execução por vez escreve no CLP."""
    return {"trava": threading.Lock()}


def ler_clp(porta):
    cliente = clp.cliente(porta)
    try:
        return clp.ler(cliente)
    finally:
        cliente.close()


def garantir_clp(porta):
    """Usa o CLP simulado que já responde na porta ou inicia um em outro processo."""
    if ler_clp(porta) is not None:
        return
    registro = RAIZ / "runs" / "clp_painel.log"
    registro.parent.mkdir(exist_ok=True)
    with registro.open("a", encoding="utf-8") as destino:
        processo = subprocess.Popen(
            [sys.executable, "-u", "-m", "epi.clp", "--porta", str(porta)],
            stdout=destino, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    atexit.register(processo.kill)
    limite = time.monotonic() + 30
    while ler_clp(porta) is None:
        if processo.poll() is not None or time.monotonic() > limite:
            raise RuntimeError(f"O CLP simulado não iniciou. Veja o motivo em {registro}.")
        time.sleep(0.2)


# --- Ações dos botões ----------------------------------------------------------------------

def pedir_inicio():
    # Consumido uma única vez: uma nova passada do script nunca reinicia a execução sozinha.
    st.session_state.pedido = True
    st.session_state.pop("aviso", None)
    st.session_state.pop("resultado", None)


def pedir_parada():
    st.session_state.aviso = ("Execução interrompida. Confira abaixo o sinal no CLP; os eventos "
                              "até a parada ficaram em `runs/eventos/`.")


def nova_execucao():
    st.session_state.pop("resultado", None)
    st.session_state.pop("aviso", None)


# --- Partes da tela ------------------------------------------------------------------------

def barra_lateral(base, travada):
    """Opções, na ordem em que se decide; travadas durante a execução."""
    video, camera_ok = None, True
    with st.sidebar:
        st.subheader("Modo")
        modo = st.radio("Modo", ["Ponto de controle", "Monitoramento"], key="modo",
                        captions=["Libera a passagem no CLP", "Só vigia e alerta; uma pessoa"],
                        label_visibility="collapsed", disabled=travada)
        st.subheader("Entrada")
        fonte = st.radio(
            "Fonte", [painel.DEMO, painel.ARQUIVO, painel.CAMERA], key="fonte", disabled=travada,
            captions=["Vídeo montado, para mostrar o sistema", f"Arquivo em {painel.PASTA_VIDEOS}/",
                      "Ao vivo, neste computador"])
        if fonte == painel.ARQUIVO:
            arquivos = sorted(p.relative_to(RAIZ).as_posix()
                              for p in (RAIZ / painel.PASTA_VIDEOS).glob("*")
                              if p.suffix.lower() in VIDEOS)
            video = st.selectbox("Vídeo", arquivos, index=None, placeholder="Escolha um vídeo",
                                 key="video", disabled=travada)
        elif fonte == painel.CAMERA:
            video = int(st.number_input("Índice da câmera", 0, 9, 0, key="camera",
                                        disabled=travada))
            camera_ok = st.checkbox("Somente eu estou diante da câmera. Nada é gravado.",
                                    key="camera_ok", disabled=travada)

        st.subheader("Detector de EPI")
        opcoes = painel.detectores(fonte)
        descricoes = {painel.ROTEIRO: "EPIs simulados", "E1": "Treinado no SH17",
                      "E2": "Treinado na Construction-PPE"}
        detector = st.radio(
            "Detector de EPI", opcoes, index=0 if fonte == painel.DEMO else None,
            key=f"detector_{fonte}", captions=[descricoes[o] for o in opcoes],
            label_visibility="collapsed", disabled=travada)

        st.subheader("Regra da área")
        exigidos = st.multiselect("EPIs exigidos", EPIS, default=base["exigidos"],
                                  format_func=painel.NOMES.get, key="exigidos", disabled=travada,
                                  placeholder="Escolha os EPIs")
        ativa = st.radio(
            "Associação enviada ao CLP", fluxo.ASSOCIACOES, horizontal=True, key="ativa",
            index=fluxo.ASSOCIACOES.index(base["associacao_ativa"]), disabled=travada,
            help="A: item dentro da caixa da pessoa. B: item na região do corpo. As duas rodam; "
                 "só a escolhida vai ao CLP.")
        with st.expander("Parâmetros provisórios (só leitura)"):
            st.json(base["parametros"])
    return fonte, video, camera_ok, detector, exigidos, ativa, modo == "Monitoramento"


def botoes(rodando, tem_resultado, falta):
    principal_, parar, _ = st.columns([1, 1, 2])
    if tem_resultado and not rodando:
        principal_.button("Nova execução", key="nova", type="primary", on_click=nova_execucao,
                          icon=":material/replay:", width="stretch")
    else:
        principal_.button("Iniciar", key="iniciar", type="primary", on_click=pedir_inicio,
                          disabled=rodando or bool(falta), icon=":material/play_arrow:",
                          width="stretch")
    parar.button("Parar (zera o CLP)", key="parar", on_click=pedir_parada, disabled=not rodando,
                 icon=":material/stop:", width="stretch")
    if falta and not rodando and not tem_resultado:
        st.caption(f":material/info: Para iniciar, falta {'; '.join(falta)}.")


def mostrar_sinal(registradores, titulo="Sinal no CLP agora"):
    """O que o CLP recebe: é o sinal que vale, não a decisão exibida da passagem."""
    if registradores is None:
        st.error("**CLP sem resposta.** Nenhum sinal chega à automação. Pare a execução e "
                 "veja `runs/clp_painel.log`.", icon=":material/link_off:")
        return
    codigo, sequencia, bits = registradores
    caixa, icone, texto = SINAL_NA_TELA[painel.sinal(codigo)]
    ausentes = [painel.NOMES[e] for i, e in enumerate(EPIS) if bits >> i & 1]
    caixa(f"{titulo}\n### {texto}\n"
          f"Ausentes: {', '.join(ausentes) or '—'} · decisão nº {sequencia} · "
          f"registradores {registradores}", icon=icone)


def mostrar_passagem(info, config):
    if config["parametros"].get("monitorar"):
        st.info("**Monitoramento:** nenhuma decisão vai ao CLP.", icon=":material/visibility:")
    else:
        mostrar_sinal(info["registradores"])
    ativa = config["associacao_ativa"]
    titulos = [f"{a} (vai ao CLP)" if a == ativa else a for a in fluxo.ASSOCIACOES]
    linhas = [f"| Na passagem | {titulos[0]} | {titulos[1]} |", "|---|---|---|",
              "| **Decisão** | " + " | ".join(
                  f"**{info['situacao'][a]}**" for a in fluxo.ASSOCIACOES) + " |"]
    for epi in config["exigidos"]:
        linhas.append(f"| {painel.NOMES[epi]} | " + " | ".join(
            ESTADOS[info["estados"][a][epi].value] for a in fluxo.ASSOCIACOES) + " |")
    st.markdown("\n".join(linhas))
    st.caption(f"Pessoa: **{painel.SITUACOES[info['pessoa']]}**. Só quadros com uma pessoa "
               "inteira e nítida confirmam EPIs.")


def mostrar_pronto(base, fonte):
    esquerda, direita = st.columns(2)
    with esquerda.container(border=True):
        st.markdown("**O vídeo aparece aqui.**")
        if fonte == painel.DEMO:
            st.markdown("A demonstração monta um vídeo curto com quatro passagens de uma pessoa. "
                        "Com o **roteiro**, os EPIs são simulados e aparecem as três decisões.")
        elif fonte == painel.ARQUIVO:
            st.markdown(
                f"Coloque o vídeo de fumaça em `{painel.PASTA_VIDEOS}/`: cerca de 1 minuto, só "
                "o autor, câmera fixa e corpo inteiro, entrando, parando e saindo.")
        else:
            st.markdown(
                "Fique sozinho diante da câmera e **encaixe-se na silhueta**: de frente, braços "
                "em A e mãos abertas. O que você observar serve para corrigir defeitos, "
                "nunca para ajustar modelo, limiares, N ou regiões.")
    with direita:
        registradores = ler_clp(base["clp"]["porta"])
        if registradores is None:
            st.info("O CLP simulado inicia junto com a primeira execução.",
                    icon=":material/settings_ethernet:")
        else:
            # Leitura única: esta tela não se atualiza sozinha.
            mostrar_sinal(registradores, "Sinal no CLP quando esta tela foi atualizada")


def mostrar_resultado(resultado):
    resumo = resultado["resumo"]
    descricao = (f"**Última execução:** {resultado['fonte']} · {resultado['detector']} · "
                 f"associação {resultado['ativa']} no CLP")
    if resultado["detector"] == painel.ROTEIRO:
        descricao += " · :material/science: **detecção de EPI simulada**"
    st.markdown(descricao)
    if resumo["falha"]:
        st.error(f"**Execução encerrada por falha**, sem liberar: {resumo['falha']}",
                 icon=":material/error:")
    decisoes, medicoes = st.tabs(["Decisões por passagem", "Medições"])
    with decisoes:
        if resumo["decisoes"]:
            st.table(painel.por_passagem(resumo["decisoes"]))
        else:
            st.info("Nenhuma passagem foi aberta: não houve uma pessoa detectada por quadros "
                    "seguidos suficientes.", icon=":material/person_off:")
    with medicoes:
        pessoa = resumo["fps_com_pessoa"]
        latencia = resumo["latencia_clp_ms"]["mediana"]
        acompanha = resumo["fluxo_acompanha_video"]
        tempos = [d["tempos"]["ate_decisao_s"] for d in resumo["decisoes"]
                  if d["ativa"] and d["tempos"]["fluxo_acompanha_video"]
                  and d["tempos"]["ate_decisao_s"] is not None]
        st.table([
            {"Medida": "Quadros por segundo com pessoa",
             "Valor": f"{pessoa:.1f}" if pessoa else "—"},
            {"Medida": "Latência até o CLP (mediana)",
             "Valor": f"{latencia:.2f} ms" if latencia is not None else "—"},
            {"Medida": "Tempo até a decisão (máximo)",
             "Valor": f"{max(tempos):.2f} s" if tempos and acompanha else "—"},
        ])
        nota = "Medições desta execução, informativas; não são resultado da pesquisa."
        if not acompanha:
            nota += (" Tempo até a decisão não informado: câmera ao vivo, sem pessoa ou fluxo "
                     "mais lento que o vídeo.")
        eventos = Path(resumo["eventos"])
        if eventos.is_relative_to(RAIZ):
            eventos = eventos.relative_to(RAIZ)
        st.caption(f"{nota} Eventos gravados em `{eventos.as_posix()}` (sem imagens).")
    mostrar_sinal(resumo["registradores_finais"], "Sinal no CLP ao encerrar (o fluxo zera a saída)")


# --- Execução ------------------------------------------------------------------------------

def rodar(config, fonte, video):
    """Executa o fluxo desenhando cada quadro; erros de preparo viram `RuntimeError`."""
    pesos = [config["modelos"]["detector"], config["modelos"]["pose"]]
    faltam = [p for p in pesos if not (RAIZ / p).is_file()]
    if faltam:  # sem o arquivo, o Ultralytics tentaria baixá-lo
        raise RuntimeError(f"Pesos ausentes: {', '.join(faltam)}. Copie os arquivos para "
                           "`runs/pesos/` e inicie de novo.")

    trava = recursos()["trava"]
    if not trava.acquire(blocking=False):
        raise RuntimeError("Já há uma execução em andamento em outra aba. Pare-a antes.")
    try:
        garantir_clp(config["clp"]["porta"])
        if fonte == painel.DEMO:
            from ultralytics.utils import ASSETS

            video = "runs/f5a/demonstracao.mp4"
            fluxo.montar_video(fluxo.carregar_yaml(painel.ARQUIVO_ROTEIRO), ASSETS / "bus.jpg",
                               RAIZ / video)
        imagem, lado = st.columns(2)
        with imagem:
            tela = st.empty()
            aviso = ":material/videocam: **Executando.** Use *Parar* antes de fechar."
            if config["modelos"]["roteiro"]:
                aviso += "  \n:material/science: **Detecção de EPI simulada** por roteiro."
            st.markdown(aviso)
        estado = lado.empty()
        estado.info("Carregando os modelos…", icon=":material/hourglass_empty:")
        anterior, desenhado = [time.perf_counter()], [None]

        def ao_quadro(info):
            if info["fps_video"] > 0:  # arquivo: não exibir mais rápido que o vídeo
                time.sleep(max(0.0, anterior[0] + 1 / info["fps_video"] - time.perf_counter()))
            anterior[0] = time.perf_counter()
            if config["parametros"].get("monitorar"):
                if info["pessoa"] != "sem_pessoa":
                    ativa = config["associacao_ativa"]
                    ausentes = [d["ausentes"] for d in info["decisoes"] if d["associacao"] == ativa]
                    fluxo.alerta(info["tela"], info["situacao"][ativa],
                                 ausentes[-1] if ausentes else ())
            elif fonte == painel.CAMERA:
                fluxo.silhueta(info["tela"], info["pessoa"] == "ok")
            if fonte == painel.CAMERA and not config["parametros"].get("monitorar"):
                registradores = info["registradores"]  # o CLP, não a decisão: pode ter sido retirada
                if registradores and painel.sinal(registradores[0]) == "LIBERADO":
                    fluxo.faixa(info["tela"])
            altura, largura = info["tela"].shape[:2]
            tela.image(info["tela"], channels="BGR", output_format="JPEG",
                       width=min(540, round(ALTURA_VIDEO * largura / altura)))
            # O painel só é redesenhado quando muda: menos trabalho e nada piscando.
            agora = (info["registradores"], info["situacao"], info["estados"], info["pessoa"])
            if agora != desenhado[0]:
                desenhado[0] = agora
                with estado.container():
                    mostrar_passagem(info, config)

        return fluxo.executar(video, config, ao_quadro=ao_quadro)
    finally:
        trava.release()


def principal():
    # Sem `page_icon` de ícone: o Streamlit o buscaria num servidor externo.
    st.set_page_config(page_title="Ponto de controle de EPI", layout="wide")
    st.html(ESTILO)
    if st.get_option("server.address") != "127.0.0.1":
        st.error("Rode na raiz do repositório: o aplicativo só atende em 127.0.0.1.")
        st.stop()

    base = fluxo.carregar_yaml("configs/ponto_de_controle.yaml")
    st.title("Ponto de controle de EPI")
    st.markdown(":material/warning: **Parâmetros provisórios**, sem modelo escolhido. Apoio ao "
                "acesso: **não é função de segurança certificada**.")

    rodando = st.session_state.pop("pedido", False)
    fonte, video, camera_ok, detector, exigidos, ativa, monitorar = barra_lateral(base, rodando)
    falta = painel.faltando(fonte, detector, exigidos, video, camera_ok)
    rodando = rodando and not falta
    resultado = st.session_state.get("resultado")
    botoes(rodando, resultado is not None, falta)

    if rodando:
        config = painel.montar_config(base, fonte, detector, exigidos, ativa, monitorar)
        try:
            resumo = rodar(config, fonte, video)
            st.session_state.resultado = {"resumo": resumo, "fonte": fonte, "detector": detector,
                                          "ativa": config["associacao_ativa"]}
        except (RuntimeError, OSError) as erro:
            st.session_state.aviso = str(erro)
        st.rerun()  # volta com as opções liberadas

    if "aviso" in st.session_state:
        st.warning(st.session_state.aviso, icon=":material/info:")
    if resultado is not None:
        mostrar_resultado(resultado)
    else:
        mostrar_pronto(base, fonte)


principal()
