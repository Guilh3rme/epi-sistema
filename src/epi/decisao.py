"""Votação temporal, regra da área e ciclo da passagem. Módulo puro."""

from collections import deque
from dataclasses import dataclass

from epi.associacao import EPIS, Estado

LIBERADO, BLOQUEADO, INDETERMINADO = "LIBERADO", "BLOQUEADO", "INDETERMINADO"
FIM_VIDEO = "fim_video"  # qualquer outro motivo de `encerrar` é falha


@dataclass(frozen=True)
class Decisao:
    resultado: str
    motivo: str
    ausentes: tuple = ()


@dataclass(frozen=True)
class Evento:
    tipo: str  # "inicio", "decisao" (mudou), "resultado" (da passagem) ou "fim"
    passagem: int  # 0: falha fora de qualquer passagem
    quadros: int = 0  # desde o primeiro com pessoa
    decisao: Decisao | None = None
    votos: dict | None = None


def votar(janela, n, maioria):
    """Estado de cada EPI nos últimos `n` quadros; INCERTO significa indefinido."""
    ultimos = list(janela)[-n:]
    votos = {}
    for epi in EPIS:
        votos[epi] = Estado.INCERTO
        for estado in (Estado.PRESENTE, Estado.AUSENTE):
            if sum(q[epi] == estado for q in ultimos) / n >= maioria:
                votos[epi] = estado
    return votos


def decidir(votos, exigidos) -> Decisao | None:
    """Aplica a regra da área; None significa aguardar."""
    if not exigidos:
        raise ValueError("A lista de EPIs exigidos não pode ser vazia.")
    ausentes = tuple(e for e in exigidos if votos[e] == Estado.AUSENTE)
    if ausentes:
        return Decisao(BLOQUEADO, "epi_ausente", ausentes)
    if all(votos[e] == Estado.PRESENTE for e in exigidos):
        return Decisao(LIBERADO, "todos_presentes")
    return None


class Passagem:
    def __init__(self, par):
        self.par = par
        self.numero = 0
        self._reiniciar()

    def _reiniciar(self):
        self.aberta = False
        self.atual = self.bloqueio = None  # última decisão e último BLOQUEADO
        self.quadros = self.sem_pessoa = 0
        self.janela = deque(maxlen=self.par["n"])

    def _votos(self):
        return votar(self.janela, self.par["n"], self.par["maioria"])

    def _evento(self, tipo, decisao=None):
        votos = None
        if decisao is not None:
            votos = self._votos()
        return Evento(tipo, self.numero if self.aberta else 0, self.quadros, decisao, votos)

    def atualizar(self, ha_alguem, estados, varias_pessoas=False):
        """Processa um quadro; `estados=None` quando ele não passou pelo portão.

        A verificação é contínua: BLOQUEADO é provisório e só gera evento quando muda; LIBERADO
        vale até a saída. Só libera em um quadro que passou pelo portão e tem uma única pessoa.
        """
        if not self.aberta and not ha_alguem:
            self._reiniciar()  # a abertura exige quadros seguidos com pessoa
            return []
        self.quadros += 1
        self.sem_pessoa = 0 if ha_alguem else self.sem_pessoa + 1
        if estados is not None:
            self.janela.append(estados)

        eventos = []
        if not self.aberta:
            if self.quadros < self.par["k_entrada"]:
                return []
            self.aberta = True
            self.numero += 1
            eventos.append(self._evento("inicio"))
        # No monitoramento nada trava: o estado acompanha o que se vê agora.
        monitorar = self.par.get("monitorar", False)
        liberada = not monitorar and self.atual is not None and self.atual.resultado == LIBERADO
        if not liberada and len(self.janela) == self.par["n"]:
            decisao = decidir(self._votos(), self.par["exigidos"])
            sem_condicao = estados is None or varias_pessoas
            if decisao is not None and decisao.resultado == LIBERADO and sem_condicao:
                decisao = None
            if decisao is None and monitorar:
                decisao = Decisao(INDETERMINADO, "nao_verificado")
            if decisao is not None and decisao != self.atual:
                self.atual = decisao
                if decisao.resultado == BLOQUEADO:
                    self.bloqueio = decisao
                eventos.append(self._evento("decisao", decisao))
        if self.sem_pessoa >= self.par["k_saida"]:
            eventos += self.encerrar("passagem_fechada", falha=False)
        return eventos

    def encerrar(self, motivo, falha=None):
        """Fecha a passagem (saída, fim do vídeo ou falha) e dá o resultado dela.

        Resultado: LIBERADO se liberou em algum momento; senão o último BLOQUEADO; senão
        INDETERMINADO, que então vai também à saída. Uma falha fora de passagem também gera
        INDETERMINADO.
        """
        if falha is None:
            falha = motivo != FIM_VIDEO
        eventos = []
        if self.atual is None and (self.aberta or falha):
            self.atual = Decisao(INDETERMINADO, motivo)
            eventos.append(self._evento("decisao", self.atual))
        if self.aberta:
            final = self.atual if self.atual.resultado == LIBERADO else self.bloqueio or self.atual
            eventos.append(self._evento("resultado", final))
            eventos.append(self._evento("fim"))
        self._reiniciar()
        return eventos
