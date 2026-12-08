"""Gravações da F6: roteiro sorteado, processamento em lote e matriz de decisão.

    python -m epi.gravacoes roteiro
    python -m epi.gravacoes conferir calibracao
    python -m epi.gravacoes processar calibracao --detector E1 --nome e1_base
    python -m epi.gravacoes processar teste

Cada vídeo é uma passagem, em `data/gravacoes/<conjunto>/<id>.<extensão>`, fora do git.
`conferir` grava ali `conferencia.csv`: o autor assiste a cada vídeo, corrige a situação se
preciso e escreve `sim` em `conferido`, antes de ver qualquer saída do sistema.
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
CONGELADA = "configs/gravacoes/congelada.yaml"  # escrita na calibração e publicada antes do teste
CONFERENCIA = ("id", "arquivo", "sha256", "quadros", "fps", "situacao", "conferido", "regravada",
               "luz_medida", "distancia_medida", "observacao")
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


def _arquivo(pasta, identificador) -> Path:
    achados = list(Path(pasta).glob(f"{identificador}.*"))
    if len(achados) != 1:
        raise FileNotFoundError(f"{identificador}: esperado um vídeo em {pasta}, há {len(achados)}.")
    return achados[0]


def _sha(arquivo) -> str:
    return hashlib.sha256(arquivo.read_bytes()).hexdigest()


def _ler_csv(caminho) -> list[dict]:
    with Path(caminho).open(encoding="utf-8-sig") as entrada:  # o Excel grava com BOM
        return list(csv.DictReader(entrada))


def _gravar_csv(caminho, campos, linhas):
    with Path(caminho).open("w", newline="", encoding="utf-8") as saida:
        escritor = csv.DictWriter(saida, fieldnames=campos, extrasaction="ignore")
        escritor.writeheader()
        escritor.writerows(linhas)


def decodificar(arquivo) -> tuple[int, float]:
    """(quadros, fps), lendo o vídeo inteiro; recusa o que o fluxo não leria até o fim."""
    import cv2

    captura = cv2.VideoCapture(str(arquivo))
    total, fps = int(captura.get(cv2.CAP_PROP_FRAME_COUNT)), captura.get(cv2.CAP_PROP_FPS)
    quadros = 0
    while captura.read()[0]:
        quadros += 1
    captura.release()
    if not quadros or quadros < total:
        raise OSError(f"{arquivo.name}: leitura interrompida no quadro {quadros} de {total}.")
    return quadros, fps


def conferir(passagens, pasta, ler=decodificar) -> Path:
    """Cria ou atualiza `conferencia.csv`, preservando o que o autor anotou.

    Vídeo trocado perde o `sim` e precisa ser conferido de novo.
    """
    destino = Path(pasta) / "conferencia.csv"
    antes = {x["id"]: x for x in _ler_csv(destino)} if destino.is_file() else {}
    linhas = []
    for p in passagens:
        arquivo = _arquivo(pasta, p["id"])
        quadros, fps = ler(arquivo)
        velha = antes.get(p["id"], {})
        linha = {"situacao": p["situacao"], **velha, "id": p["id"], "arquivo": arquivo.name,
                 "sha256": _sha(arquivo), "quadros": quadros, "fps": round(fps, 2)}
        if velha and velha["sha256"] != linha["sha256"]:
            linha["conferido"] = ""
        linhas.append(linha)
    _gravar_csv(destino, CONFERENCIA, linhas)
    return destino


def processar(passagens, pasta, destino, executar, teste=False) -> dict:
    """Roda `executar(video)` em cada passagem conferida e grava a matriz.

    Nada roda se faltar conferência ou se um vídeo tiver mudado. Uma falha na calibração
    interrompe; no teste, que não se repete, o arquivo conta `INDETERMINADO` e fica anotado.
    """
    destino = Path(destino)
    if destino.exists():
        raise FileExistsError(f"{destino} já existe: o resultado não é sobrescrito.")
    conferencia = Path(pasta) / "conferencia.csv"
    if not conferencia.is_file():
        raise FileNotFoundError(f"Sem {conferencia}: rode `conferir` antes.")
    conferidas = {x["id"]: x for x in _ler_csv(conferencia)}
    prontas = []
    for p in passagens:
        arquivo = _arquivo(pasta, p["id"])
        c = conferidas.get(p["id"], {})
        if c.get("conferido", "").strip().lower() != "sim":
            raise ValueError(f"{p['id']}: não conferido em {conferencia.name}.")
        if c["situacao"] not in ("conforme", "nao_conforme"):
            raise ValueError(f"{p['id']}: situação {c['situacao']!r} inválida.")
        if c["sha256"] != _sha(arquivo):
            raise ValueError(f"{p['id']}: o vídeo mudou depois da conferência.")
        prontas.append(({**p, "situacao": c["situacao"]}, arquivo, c["sha256"]))

    linhas = []
    for p, arquivo, sha in prontas:
        resumo = executar(arquivo)
        if resumo["falha"] and not teste:
            raise RuntimeError(f"{p['id']}: {resumo['falha']}")
        for associacao in ("A", "B"):
            deste = [] if resumo["falha"] else [
                r["decisao"] for r in resumo["resultados"] if r["associacao"] == associacao]
            linhas.append({**p, "associacao": associacao, "passagens": len(deste),
                           "resultado": combinar(deste, p["situacao"] == "conforme"),
                           "falha": resumo["falha"] or "", "sha256": sha})
    matrizes = {a: matriz([x for x in linhas if x["associacao"] == a]) for a in ("A", "B")}
    destino.mkdir(parents=True)
    _gravar_csv(destino / "passagens.csv", list(linhas[0]), linhas)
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


def _passagens(conjunto):
    return [p for p in _ler_csv(RAIZ / ROTEIRO) if p["conjunto"] == conjunto]


def _publicada(caminho) -> bool:
    """Versionada, sem alteração local: a configuração do teste existe antes dele."""
    def git(*argumentos):
        return subprocess.run(["git", *argumentos], cwd=RAIZ, capture_output=True).returncode == 0

    return git("ls-files", "--error-unmatch", caminho) and git("diff", "--quiet", "origin/main",
                                                             "--", caminho)


def _processar_conjunto(conjunto, detector, nome):
    from epi import fluxo, painel

    teste = conjunto == "teste"
    if teste:
        if detector:
            sys.exit(f"No teste o detector vem de {CONGELADA}; não use --detector.")
        if not (RAIZ / CONGELADA).is_file() or not _publicada(CONGELADA):
            sys.exit(f"{CONGELADA} precisa existir e estar publicada antes do teste.")
        config = fluxo.carregar_yaml(CONGELADA)
    else:
        if not detector:
            sys.exit("Informe --detector E1 ou E2.")
        base = fluxo.carregar_yaml("configs/ponto_de_controle.yaml")
        config = painel.montar_config(base, painel.ARQUIVO, detector, EPIS, "B")
    # O teste tem um destino só: roda uma única vez.
    destino = RAIZ / ("experimentos/f6/teste" if teste else f"runs/f6/{nome}")
    config |= {"clp": {"porta": 5099}, "eventos": f"runs/f6/eventos/{conjunto}", "mostrar": False}
    modelo, pose = fluxo._carregar_modelos(config)
    clp = subprocess.Popen([sys.executable, "-m", "epi.clp", "--porta", "5099"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(3)
        commits = set()

        def executar(arquivo):
            resumo = fluxo.executar(arquivo.relative_to(RAIZ).as_posix(), config, modelo, pose)
            commits.add(resumo["ambiente"].get("commit"))
            return resumo

        matrizes = processar(_passagens(conjunto), RAIZ / VIDEOS / conjunto, destino, executar,
                             teste)
        (destino / "origem.json").write_text(json.dumps(
            {"commits": sorted(map(str, commits)), "config": config}, indent=2), encoding="utf-8")
    finally:
        clp.terminate()
    print(json.dumps(matrizes, indent=2))


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__)
    comandos = argumentos.add_subparsers(dest="comando", required=True)
    comandos.add_parser("roteiro")
    comandos.add_parser("conferir").add_argument("conjunto", choices=("calibracao", "teste"))
    lote = comandos.add_parser("processar")
    lote.add_argument("conjunto", choices=("calibracao", "teste"))
    lote.add_argument("--detector", choices=("E1", "E2"))
    lote.add_argument("--nome", default="base")
    a = argumentos.parse_args()
    if a.comando == "roteiro":
        _escrever_roteiro()
    elif a.comando == "conferir":
        print(conferir(_passagens(a.conjunto), RAIZ / VIDEOS / a.conjunto))
    else:
        _processar_conjunto(a.conjunto, a.detector, a.nome)
