import pytest

from epi import clp, painel
from epi.associacao import EPIS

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


def test_sinal_segue_o_clp_e_so_o_codigo_1_libera():
    assert all(painel.sinal(codigo) == decisao for decisao, codigo in clp.CODIGOS.items())
    assert [c for c in range(-1, 70) if painel.sinal(c) == "LIBERADO"] == [1]
    assert painel.sinal(9) == painel.DESCONHECIDO
    assert set(painel.NOMES) == set(EPIS)


def test_o_que_falta_para_iniciar():
    assert painel.faltando(painel.DEMO, painel.ROTEIRO, ["colete"], None, True) == []
    assert len(painel.faltando(painel.CAMERA, None, [], 0, False)) == 3
    assert painel.faltando(painel.CAMERA, "E1", ["colete"], 0, True) == []
    assert painel.faltando(painel.CAMERA, painel.ROTEIRO, ["colete"], 0, True)
    assert painel.faltando(painel.ARQUIVO, "E2", ["colete"], None, True) == ["escolher um vídeo"]


def test_uma_linha_por_passagem_com_o_que_foi_ao_clp():
    def decisao(passagem, associacao, resultado, ativa, ausentes=()):
        return {"passagem": passagem, "associacao": associacao, "decisao": resultado,
                "ativa": ativa, "motivo": "epi_ausente", "ausentes": list(ausentes)}

    linhas = painel.por_passagem([
        decisao(1, "A", "LIBERADO", False),
        decisao(1, "B", "BLOQUEADO", True, ["oculos", "colete"]),
        decisao(2, "A", "INDETERMINADO", False),
    ])

    assert linhas[0] == {"Passagem": 1, "A": "LIBERADO", "B": "BLOQUEADO",
                         "Motivo (CLP)": "EPI ausente", "Ausentes (CLP)": "Óculos, Colete"}
    assert linhas[1]["B"] == "—" and linhas[1]["Motivo (CLP)"] == "—"


def test_opcoes_nao_mudam_parametros_nem_a_base():
    roteiro = painel.montar_config(BASE, painel.DEMO, painel.ROTEIRO, ("capacete",), "A")
    e2 = painel.montar_config(BASE, painel.CAMERA, "E2", ["colete"], "B")

    assert roteiro["modelos"] == {"detector": "coco.pt", "pose": "pose.pt",
                                  "roteiro": painel.ARQUIVO_ROTEIRO}
    assert e2["modelos"] == {"detector": painel.PESOS["E2"], "pose": "pose.pt", "roteiro": None}
    assert roteiro["exigidos"] == ["capacete"] and e2["associacao_ativa"] == "B"
    assert roteiro["parametros"] == e2["parametros"] == BASE["parametros"]
    assert e2["mostrar"] is False and BASE["modelos"]["roteiro"] is None
