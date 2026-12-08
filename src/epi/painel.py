"""Opções do aplicativo de demonstração (`app/painel.py`), sem Streamlit."""

DEMO, ARQUIVO, CAMERA = "Demonstração", "Vídeo de fumaça", "Webcam"
# Só esta pasta: gravações de calibração e de teste nunca podem ser abertas pelo aplicativo.
PASTA_VIDEOS = "data/fumaca"
ROTEIRO = "Roteiro (simulado)"
ARQUIVO_ROTEIRO = "configs/roteiro_demo.yaml"
PESOS = {"E1": "runs/pesos/e1_yolo26n_s0.pt", "E2": "runs/pesos/e2_yolo26n_s0.pt"}


NOMES = {"capacete": "Capacete", "oculos": "Óculos", "luvas": "Luvas", "calcado": "Calçado",
         "colete": "Colete"}
DESCONHECIDO = "CÓDIGO DESCONHECIDO"
SITUACOES = {"ok": "inteira na imagem", "sem_pessoa": "não detectada",
             "varias_pessoas": "há mais de uma no quadro",
             "pequena": "pequena demais, aproxime-se",
             "cortada": "cortada na borda, afaste-se ou centralize",
             "pouco_nitida": "pouco nítida, melhore a luz"}
_SINAIS = {0: None, 1: "LIBERADO", 2: "BLOQUEADO", 3: "INDETERMINADO"}  # ver clp.CODIGOS


def sinal(codigo):
    """Decisão no registrador 0 do CLP; só o código 1 é liberação."""
    return _SINAIS.get(codigo, DESCONHECIDO)


def faltando(fonte, detector, exigidos, video, camera_confirmada) -> list[str]:
    """O que ainda impede iniciar, em frases para a tela."""
    falta = []
    if fonte == ARQUIVO and video is None:
        falta.append("escolher um vídeo")
    if fonte == CAMERA and not camera_confirmada:
        falta.append("confirmar que só você está diante da câmera")
    if detector not in detectores(fonte):
        falta.append("escolher o detector de EPI")
    if not exigidos:
        falta.append("escolher ao menos um EPI exigido")
    return falta


def por_passagem(decisoes) -> list[dict]:
    """Uma linha por passagem: decisões de A e B, e motivo e ausentes da que vai ao CLP."""
    linhas = {}
    for d in decisoes:
        linha = linhas.setdefault(d["passagem"], {
            "Passagem": d["passagem"], "A": "—", "B": "—", "Motivo (CLP)": "—",
            "Ausentes (CLP)": "—"})
        linha[d["associacao"]] = d["decisao"]
        if d["ativa"]:
            linha["Motivo (CLP)"] = d["motivo"].replace("_", " ").replace("epi ", "EPI ")
            linha["Ausentes (CLP)"] = ", ".join(NOMES[e] for e in d["ausentes"]) or "—"
    return list(linhas.values())


def detectores(fonte) -> list[str]:
    # O roteiro inventa os EPIs: só vale na demonstração, nunca sobre uma pessoa real.
    return [ROTEIRO, *PESOS] if fonte == DEMO else list(PESOS)


def montar_config(base: dict, fonte, detector, exigidos, ativa, monitorar=False) -> dict:
    """Configuração do fluxo para as opções da tela; os parâmetros não mudam."""
    if detector not in detectores(fonte):
        raise ValueError(f"detector {detector!r} não vale para a fonte {fonte!r}")
    if detector == ROTEIRO:
        modelos = {**base["modelos"], "roteiro": ARQUIVO_ROTEIRO}
    else:
        modelos = {**base["modelos"], "detector": PESOS[detector], "roteiro": None}
    # Sem o portão, só a associação B distingue EPI ausente de parte fora da imagem.
    return {**base, "modelos": modelos, "exigidos": list(exigidos),
            "associacao_ativa": "B" if monitorar else ativa,
            "parametros": base["parametros"] | ({"monitorar": True} if monitorar else {}),
            "mostrar": False}
