"""Demonstração local do ponto de controle. Rodar na raiz do repositório:

    python -m streamlit run app/painel.py

Não grava imagens: o fluxo registra só eventos, e os quadros exibidos ficam na memória.
"""

import atexit
import os
import subprocess
import sys
import threading
import time

import streamlit as st

from epi.ambiente import RAIZ, configurar_ultralytics

configurar_ultralytics()  # antes de qualquer importação do ultralytics

from epi import clp, fluxo, painel
from epi.associacao import EPIS
from epi.decisao import BLOQUEADO, INDETERMINADO, LIBERADO

VIDEOS = {".mp4", ".avi", ".mov", ".mkv"}
SINAIS = {codigo: decisao for decisao, codigo in clp.CODIGOS.items()}
AVISOS = {None: st.info, LIBERADO: st.success, BLOQUEADO: st.error, INDETERMINADO: st.warning}


@st.cache_resource
def recursos():
    """Um por servidor: só uma execução por vez escreve no CLP."""
    return {"trava": threading.Lock()}


def garantir_clp(porta):
    """Usa o CLP simulado que já responde na porta ou inicia um em outro processo."""
    cliente = clp.cliente(porta)
    try:
        if clp.ler(cliente) is not None:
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
        while clp.ler(cliente) is None:
            if processo.poll() is not None or time.monotonic() > limite:
                raise RuntimeError(f"o CLP simulado não iniciou; veja {registro}")
            time.sleep(0.2)
    finally:
        cliente.close()


def mostrar_sinal(registradores):
    """O que o CLP recebe agora: é o sinal que vale, não a decisão exibida da passagem."""
    if registradores is None:
        st.error("CLP sem resposta")
        return
    codigo, sequencia, bits = registradores
    sinal = SINAIS.get(codigo)
    ausentes = [e for i, e in enumerate(EPIS) if bits >> i & 1]
    AVISOS.get(sinal, st.error)(
        f"**Sinal no CLP: {sinal or 'nenhuma decisão'}**  \n"
        f"Registradores {registradores} · decisão nº {sequencia} · "
        f"ausentes: {', '.join(ausentes) or '—'}")


def mostrar_quadro(info, config):
    mostrar_sinal(info["registradores"])
    situacao, estados = info["situacao"], info["estados"]
    st.write(f"Passagem — A: **{situacao['A']}** · B: **{situacao['B']}** "
             f"(ao CLP: {config['associacao_ativa']})")
    st.table([{"EPI": e, "A": estados["A"][e].value, "B": estados["B"][e].value}
              for e in config["exigidos"]])
    st.caption(f"Quadro {info['quadro']} · pessoa inteira na imagem (portão): "
               f"{'sim' if info['portao'] else 'não'}")


def mostrar_resumo(resumo):
    if resumo["falha"]:
        st.error(f"Execução encerrada por falha: {resumo['falha']}")
    st.subheader("Eventos de decisão")
    st.table([{
        "passagem": d["passagem"], "associação": d["associacao"],
        "ao CLP": "sim" if d["ativa"] else "não", "decisão": d["decisao"],
        "motivo": d["motivo"], "ausentes": ", ".join(d["ausentes"]) or "—",
    } for d in resumo["decisoes"]])

    st.subheader("Medições desta execução (informativas, não são resultado)")
    latencia = resumo["latencia_clp_ms"]["mediana"]
    tempos = [d["tempos"]["ate_decisao_s"] for d in resumo["decisoes"]
              if d["ativa"] and d["tempos"]["fluxo_acompanha_video"]
              and d["tempos"]["ate_decisao_s"] is not None]
    a, b, c = st.columns(3)
    pessoa = resumo["fps_com_pessoa"]
    a.metric("Quadros/s com pessoa", f"{pessoa:.1f}" if pessoa else "—")
    b.metric("Latência até o CLP (mediana)", f"{latencia:.2f} ms" if latencia else "—")
    c.metric("Tempo até a decisão (máximo)",
             f"{max(tempos):.2f} s" if tempos and resumo["fluxo_acompanha_video"] else "—")
    if not resumo["fluxo_acompanha_video"]:
        st.caption("Tempo até a decisão não informado: câmera ao vivo, sem pessoa ou fluxo "
                   "mais lento que o vídeo.")
    st.caption(f"Eventos gravados em `{resumo['eventos']}` (sem imagens).")


def principal():
    st.set_page_config(page_title="Ponto de controle de EPI", layout="wide")
    if st.get_option("server.address") != "127.0.0.1":
        st.error("Rode na raiz do repositório: o aplicativo só atende em 127.0.0.1.")
        st.stop()

    base = fluxo.carregar_yaml("configs/ponto_de_controle.yaml")
    st.title("Ponto de controle de EPI — demonstração")
    st.warning("Parâmetros provisórios e nenhum modelo escolhido. Apoio ao controle de acesso: "
               "**não é função de segurança certificada**.")

    camera_ok, video = True, None
    with st.sidebar:
        fonte = st.radio("Fonte", [painel.DEMO, painel.ARQUIVO, painel.CAMERA])
        if fonte == painel.ARQUIVO:
            arquivos = sorted(p.relative_to(RAIZ).as_posix()
                              for p in (RAIZ / painel.PASTA_VIDEOS).glob("*")
                              if p.suffix.lower() in VIDEOS)
            video = st.selectbox("Vídeo", arquivos, index=None, placeholder="Escolha")
            if not arquivos:
                st.caption(f"Nenhum vídeo em `{painel.PASTA_VIDEOS}/`.")
        elif fonte == painel.CAMERA:
            video = int(st.number_input("Índice da câmera", 0, 9, 0))
            camera_ok = st.checkbox("Somente eu estou diante da câmera. Nada é gravado.")
            st.caption("O que for observado só gera correção de defeito, nunca ajuste de "
                       "modelo, limiares, N ou regiões.")
        detector = st.radio("Detector de EPI", painel.detectores(fonte),
                            index=0 if fonte == painel.DEMO else None, key=f"detector_{fonte}")
        exigidos = st.multiselect("EPIs exigidos", EPIS, default=base["exigidos"])
        ativa = st.radio("Associação enviada ao CLP", fluxo.ASSOCIACOES, horizontal=True,
                         index=fluxo.ASSOCIACOES.index(base["associacao_ativa"]))
        with st.expander("Parâmetros (provisórios, só leitura)"):
            st.json(base["parametros"])
        st.caption("Mudar uma opção durante a execução interrompe o vídeo e zera o CLP.")

    if detector == painel.ROTEIRO:
        st.info("**Detecção de EPI simulada** por roteiro; pessoa e pose vêm dos modelos.")

    pronto = bool(detector and exigidos and camera_ok
                  and (fonte == painel.DEMO or video is not None))
    esquerda, direita = st.columns(2)
    iniciar = esquerda.button("Iniciar", type="primary", disabled=not pronto, width="stretch")
    direita.button("Parar", width="stretch")  # qualquer clique interrompe a execução em curso

    if iniciar:
        rodar(painel.montar_config(base, fonte, detector, exigidos, ativa), fonte, video)
        return
    cliente = clp.cliente(base["clp"]["porta"])
    registradores = clp.ler(cliente)
    cliente.close()
    if registradores is not None:
        mostrar_sinal(registradores)


def rodar(config, fonte, video):
    pesos = [config["modelos"]["detector"], config["modelos"]["pose"]]
    faltam = [p for p in pesos if not (RAIZ / p).is_file()]
    if faltam:  # sem o arquivo, o Ultralytics tentaria baixá-lo
        st.error(f"Pesos ausentes: {', '.join(faltam)}")
        return

    trava = recursos()["trava"]
    if not trava.acquire(blocking=False):
        st.error("Já há uma execução em andamento neste servidor.")
        return
    try:
        garantir_clp(config["clp"]["porta"])
        if fonte == painel.DEMO:
            from ultralytics.utils import ASSETS

            video = "runs/f5a/demonstracao.mp4"
            fluxo.montar_video(fluxo.carregar_yaml(painel.ARQUIVO_ROTEIRO), ASSETS / "bus.jpg",
                               RAIZ / video)
        imagem, lado = st.columns([3, 2])
        tela, estado = imagem.empty(), lado.empty()
        fim = st.empty()  # criado já: apaga o resumo da execução anterior
        estado.info("Carregando os modelos…")
        anterior = [time.perf_counter()]

        def ao_quadro(info):
            if info["fps_video"] > 0:  # arquivo: não exibir mais rápido que o vídeo
                time.sleep(max(0.0, anterior[0] + 1 / info["fps_video"] - time.perf_counter()))
            anterior[0] = time.perf_counter()
            tela.image(info["tela"], channels="BGR", output_format="JPEG", width=480)
            with estado.container():
                mostrar_quadro(info, config)

        resumo = fluxo.executar(video, config, ao_quadro=ao_quadro)
        with estado.container():
            mostrar_sinal(resumo["registradores_finais"])
        with fim.container():
            mostrar_resumo(resumo)
    finally:
        trava.release()


principal()
