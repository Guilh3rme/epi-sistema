import pytest

from epi import painel

BASE = {"modelos": {"detector": "coco.pt", "pose": "pose.pt", "roteiro": None},
        "parametros": {"n": 15}, "mostrar": True}


@pytest.mark.parametrize("fonte", [painel.ARQUIVO, painel.CAMERA])
def test_roteiro_nunca_vale_sobre_pessoa_real(fonte):
    assert painel.ROTEIRO not in painel.detectores(fonte)
    with pytest.raises(ValueError):
        painel.montar_config(BASE, fonte, painel.ROTEIRO, ["capacete"], "B")


def test_nenhum_detector_escolhido_e_recusado():
    with pytest.raises(ValueError):
        painel.montar_config(BASE, painel.CAMERA, None, ["capacete"], "B")


def test_opcoes_nao_mudam_parametros_nem_a_base():
    roteiro = painel.montar_config(BASE, painel.DEMO, painel.ROTEIRO, ("capacete",), "A")
    e2 = painel.montar_config(BASE, painel.CAMERA, "E2", ["colete"], "B")

    assert roteiro["modelos"] == {"detector": "coco.pt", "pose": "pose.pt",
                                  "roteiro": painel.ARQUIVO_ROTEIRO}
    assert e2["modelos"] == {"detector": painel.PESOS["E2"], "pose": "pose.pt", "roteiro": None}
    assert roteiro["exigidos"] == ["capacete"] and e2["associacao_ativa"] == "B"
    assert roteiro["parametros"] == e2["parametros"] == BASE["parametros"]
    assert e2["mostrar"] is False and BASE["modelos"]["roteiro"] is None
