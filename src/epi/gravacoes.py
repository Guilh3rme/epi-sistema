"""Gravações da F6: roteiro sorteado, processamento em lote e matriz de decisão.

    python -m epi.gravacoes roteiro
    python -m epi.gravacoes processar calibracao --detector E1 --nome e1_base

Cada vídeo é uma passagem, em `data/gravacoes/<conjunto>/<id>.<extensão>`, fora do git. A
situação real vem do roteiro e é conferida pelo autor antes de processar.
"""

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from epi.ambiente import RAIZ
from epi.associacao import EPIS
from epi.decisao import BLOQUEADO, INDETERMINADO, LIBERADO

ROTEIRO = "configs/gravacoes/roteiro.csv"
VIDEOS = "data/gravacoes"
SEMENTE = 2026
CAMPOS = ("id", "conjunto", "cenario", "epi", "luz", "distancia", "situacao", "observacao")
# cenário -> (passagens na calibração, no teste)
CENARIOS = {"conforme": (9, 30), **{f"sem_{epi}": (3, 10) for epi in EPIS},
            "presente_nao_usado": (3, 10), "item_comum": (3, 10)}


def roteiro(semente=SEMENTE) -> list[dict]:
    """Passagens em blocos de luz, sorteadas dentro do bloco, com as condições equilibradas."""
    sorteio = random.Random(semente)
    linhas = []
    for indice, conjunto in enumerate(("calibracao", "teste")):
        passagens, k = [], 0
        for cenario, quantidades in CENARIOS.items():
            for _ in range(quantidades[indice]):
                epi = cenario.removeprefix("sem_") if cenario.startswith("sem_") else ""
                if cenario == "presente_nao_usado":
                    epi = sorteio.choice(EPIS)
                elif cenario == "item_comum":
                    epi = sorteio.choice(("calcado", "oculos"))
                passagens.append({
                    "conjunto": conjunto, "cenario": cenario, "epi": epi,
                    "luz": 1 + k // 2 % 2, "distancia": 1 + k % 2,
                    "situacao": "conforme" if cenario == "conforme" else "nao_conforme",
                    "observacao": ""})
                k += 1
        sorteio.shuffle(passagens)
        passagens.sort(key=lambda p: p["luz"])  # estável: a ordem sorteada fica no bloco
        for n, passagem in enumerate(passagens, 1):
            linhas.append({"id": f"{conjunto[0].upper()}{n:03d}", **passagem})
    return linhas


def combinar(resultados, conforme) -> str:
    """Resultado de um arquivo a partir das suas passagens; nenhuma é INDETERMINADO.

    Com mais de uma, sem EPI basta uma liberar; com EPI só é LIBERADO se todas liberarem; no
    resto vale a pior: barrar quem está certo é BLOQUEADO, e em quem está errado é não saber.
    """
    if not resultados:
        return INDETERMINADO
    if not conforme and LIBERADO in resultados:
        return LIBERADO
    ordem = (BLOQUEADO, INDETERMINADO) if conforme else (INDETERMINADO, BLOQUEADO)
    return next((r for r in ordem if r in resultados), LIBERADO)


def matriz(linhas) -> dict:
    """Células e taxas de uma associação; taxa sem denominador é None."""
    c = Counter(("C" if x["situacao"] == "conforme" else "N") + x["resultado"][0] for x in linhas)
    celulas = {k: c[k] for k in ("CL", "CB", "CI", "NL", "NB", "NI")}
    conformes = celulas["CL"] + celulas["CB"] + celulas["CI"]
    nao = celulas["NL"] + celulas["NB"] + celulas["NI"]

    def taxa(parte, total):
        return parte / total if total else None

    return {**celulas, "TLI": taxa(celulas["NL"], nao),
            "TNC": taxa(celulas["CB"] + celulas["CI"], conformes),
            "indeterminados_conformes": taxa(celulas["CI"], conformes),
            "indeterminados_nao_conformes": taxa(celulas["NI"], nao)}


def processar(passagens, pasta, destino, executar) -> dict:
    """Roda `executar(video)` em cada passagem e grava a matriz; para na primeira falha.

    Confere todos os arquivos antes de começar, para não deixar um teste pela metade.
    """
    destino = Path(destino)
    if destino.exists():
        raise FileExistsError(f"{destino} já existe: o resultado não é sobrescrito.")
    arquivos = {}
    for p in passagens:
        achados = list(Path(pasta).glob(f"{p['id']}.*"))
        if len(achados) != 1:
            raise FileNotFoundError(f"{p['id']}: esperado um vídeo em {pasta}, há {len(achados)}.")
        arquivos[p["id"]] = achados[0]

    linhas = []
    for p in passagens:
        arquivo = arquivos[p["id"]]
        resumo = executar(arquivo)
        if resumo["falha"]:
            raise RuntimeError(f"{p['id']}: {resumo['falha']}")
        sha = hashlib.sha256(arquivo.read_bytes()).hexdigest()
        for associacao in ("A", "B"):
            deste = [r["decisao"] for r in resumo["resultados"] if r["associacao"] == associacao]
            linhas.append({**p, "associacao": associacao, "passagens": len(deste),
                           "resultado": combinar(deste, p["situacao"] == "conforme"),
                           "sha256": sha})
    matrizes = {a: matriz([x for x in linhas if x["associacao"] == a]) for a in ("A", "B")}
    destino.mkdir(parents=True)
    with (destino / "passagens.csv").open("w", newline="", encoding="utf-8") as saida:
        escritor = csv.DictWriter(saida, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    (destino / "matriz.json").write_text(json.dumps(matrizes, indent=2), encoding="utf-8")
    return matrizes


def _escrever_roteiro():
    destino = RAIZ / ROTEIRO
    if destino.exists():
        sys.exit(f"{ROTEIRO} já existe; não é sorteado de novo.")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", newline="", encoding="utf-8") as saida:
        escritor = csv.DictWriter(saida, fieldnames=CAMPOS)
        escritor.writeheader()
        escritor.writerows(roteiro())
    print(ROTEIRO)


def _processar_conjunto(conjunto, detector, nome):
    from epi import fluxo, painel

    with (RAIZ / ROTEIRO).open(encoding="utf-8") as entrada:
        passagens = [p for p in csv.DictReader(entrada) if p["conjunto"] == conjunto]
    # O teste tem um destino só: roda uma única vez.
    destino = RAIZ / ("experimentos/f6/teste" if conjunto == "teste" else f"runs/f6/{nome}")
    base = fluxo.carregar_yaml("configs/ponto_de_controle.yaml")
    config = painel.montar_config(base, painel.ARQUIVO, detector, EPIS, "B")
    config |= {"clp": {"porta": 5099}, "eventos": f"runs/f6/eventos/{conjunto}"}
    modelo, pose = fluxo._carregar_modelos(config)
    clp = subprocess.Popen([sys.executable, "-m", "epi.clp", "--porta", "5099"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(3)
        matrizes = processar(
            passagens, RAIZ / VIDEOS / conjunto, destino,
            lambda arquivo: fluxo.executar(arquivo.relative_to(RAIZ).as_posix(), config,
                                           modelo, pose))
    finally:
        clp.terminate()
    print(json.dumps(matrizes, indent=2))


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__)
    comandos = argumentos.add_subparsers(dest="comando", required=True)
    comandos.add_parser("roteiro")
    lote = comandos.add_parser("processar")
    lote.add_argument("conjunto", choices=("calibracao", "teste"))
    lote.add_argument("--detector", choices=("E1", "E2"), required=True)
    lote.add_argument("--nome", default="base")
    a = argumentos.parse_args()
    if a.comando == "roteiro":
        _escrever_roteiro()
    else:
        _processar_conjunto(a.conjunto, a.detector, a.nome)
