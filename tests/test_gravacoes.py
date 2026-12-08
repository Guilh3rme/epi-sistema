from collections import Counter

import pytest

from epi import gravacoes
from epi.decisao import BLOQUEADO as B, INDETERMINADO as I, LIBERADO as L


def test_roteiro_segue_a_tabela_e_equilibra_as_condicoes():
    linhas = gravacoes.roteiro()
    assert linhas == gravacoes.roteiro() and len({x["id"] for x in linhas}) == 130
    for indice, (conjunto, total) in enumerate((("calibracao", 30), ("teste", 100))):
        deste = [x for x in linhas if x["conjunto"] == conjunto]
        assert len(deste) == total
        assert Counter(x["cenario"] for x in deste) == {
            c: q[indice] for c, q in gravacoes.CENARIOS.items()}
        condicoes = Counter((x["luz"], x["distancia"]) for x in deste)
        assert len(condicoes) == 4 and max(condicoes.values()) - min(condicoes.values()) <= 1
        assert [x["luz"] for x in deste] == sorted(x["luz"] for x in deste)  # blocos de luz
    dez = Counter((x["luz"], x["distancia"]) for x in linhas
                  if x["conjunto"] == "teste" and x["cenario"] == "sem_luvas")
    assert sorted(dez.values()) == [2, 2, 3, 3]


@pytest.mark.parametrize("resultados, conforme, esperado", [
    ([], True, I), ([], False, I), ([L], True, L), ([B], False, B),
    ([B, L], False, L),   # sem EPI, basta uma liberar
    ([B, L], True, B),    # com EPI, só se todas liberarem
    ([I, B], True, B), ([I, B], False, I),
])
def test_combinar(resultados, conforme, esperado):
    assert gravacoes.combinar(resultados, conforme) == esperado


def test_matriz():
    linhas = [{"situacao": s, "resultado": r} for s, r in (
        ("conforme", L), ("conforme", I), ("nao_conforme", L), ("nao_conforme", B),
        ("nao_conforme", B), ("nao_conforme", I))]
    m = gravacoes.matriz(linhas)
    assert (m["CL"], m["CI"], m["NL"], m["NB"], m["NI"]) == (1, 1, 1, 2, 1)
    assert m["TLI"] == 0.25 and m["TNC"] == 0.5
    assert gravacoes.matriz([])["TLI"] is None


PASSAGENS = [{"id": "C001", "situacao": "conforme"}, {"id": "C002", "situacao": "nao_conforme"}]


def executar_falso(arquivo, falha=None):
    return {"falha": falha, "resultados": [{"associacao": "A", "decisao": L},
                                           {"associacao": "B", "decisao": B}]}


def test_processar_grava_a_matriz_e_nao_sobrescreve(tmp_path):
    for p in PASSAGENS:
        (tmp_path / f"{p['id']}.mp4").write_bytes(b"x")
    destino = tmp_path / "saida"
    m = gravacoes.processar(PASSAGENS, tmp_path, destino, executar_falso)
    assert (m["A"]["NL"], m["B"]["NB"], m["B"]["CB"]) == (1, 1, 1)
    assert (destino / "passagens.csv").is_file() and (destino / "matriz.json").is_file()
    with pytest.raises(FileExistsError):
        gravacoes.processar(PASSAGENS, tmp_path, destino, executar_falso)


def test_processar_nao_comeca_sem_todos_os_videos_nem_grava_com_falha(tmp_path):
    chamadas = []
    (tmp_path / "C001.mp4").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        gravacoes.processar(PASSAGENS, tmp_path, tmp_path / "s", chamadas.append)
    (tmp_path / "C002.mp4").write_bytes(b"x")
    with pytest.raises(RuntimeError):
        gravacoes.processar(PASSAGENS, tmp_path, tmp_path / "s",
                            lambda a: executar_falso(a, "falha_camera"))
    assert not chamadas and not (tmp_path / "s").exists()
