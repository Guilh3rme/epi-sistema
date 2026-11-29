"""Opções do aplicativo de demonstração (`app/painel.py`), sem Streamlit."""

DEMO, ARQUIVO, CAMERA = "Demonstração", "Vídeo de fumaça", "Webcam"
# Só esta pasta: gravações de calibração e de teste nunca podem ser abertas pelo aplicativo.
PASTA_VIDEOS = "data/fumaca"
ROTEIRO = "Roteiro (simulado)"
ARQUIVO_ROTEIRO = "configs/roteiro_demo.yaml"
PESOS = {"E1": "runs/pesos/e1_yolo26n_s0.pt", "E2": "runs/pesos/e2_yolo26n_s0.pt"}


def detectores(fonte) -> list[str]:
    # O roteiro inventa os EPIs: só vale na demonstração, nunca sobre uma pessoa real.
    return [ROTEIRO, *PESOS] if fonte == DEMO else list(PESOS)


def montar_config(base: dict, fonte, detector, exigidos, ativa) -> dict:
    """Configuração do fluxo para as opções da tela; os parâmetros não mudam."""
    if detector not in detectores(fonte):
        raise ValueError(f"detector {detector!r} não vale para a fonte {fonte!r}")
    if detector == ROTEIRO:
        modelos = {**base["modelos"], "roteiro": ARQUIVO_ROTEIRO}
    else:
        modelos = {**base["modelos"], "detector": PESOS[detector], "roteiro": None}
    return {**base, "modelos": modelos, "exigidos": list(exigidos), "associacao_ativa": ativa,
            "mostrar": False}
