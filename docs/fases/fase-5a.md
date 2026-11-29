# Fase 5A — MVP: aplicativo de demonstração (Streamlit)

## Parte 1 — Abertura e detalhamento

- **Aberta em:** 29/11/2026
- **Lido antes de detalhar:** plano v1.5, metodologia v1.5 e [fase-5.md](fase-5.md).

### Herdado das fases anteriores
Fluxo `fluxo.executar` com A e B na mesma passada, CLP simulado em `127.0.0.1:5020`, eventos
em JSONL sem imagens, vídeo de demonstração montado do `bus.jpg`, detector roteirizado e os
modelos E1 e E2. Parâmetros provisórios. Nenhuma pessoa real passou pelo fluxo.

### Objetivo e escopo
Aplicativo local, aberto com um comando, que mostra o ponto de controle de ponta a ponta.

**O que tem na tela**
- Fonte: demonstração montada do `bus.jpg`, arquivo de vídeo local em `data/` ou webcam.
- Detector: roteiro (simulado, só na demonstração), E1 ou E2. Nenhum modelo é escolhido como
  o do sistema.
- Regra da área (EPIs exigidos) e associação que vai ao CLP (A ou B; as duas rodam).
- Vídeo com caixas e regiões, decisões de A e de B, EPIs ausentes, estados e portão.
- Registradores do CLP simulado, eventos da execução e medições (informativas, não são
  resultado; o tempo até a decisão só aparece quando o fluxo acompanha o vídeo).
- Avisos: "detecção de EPI simulada" (com roteiro), "parâmetros provisórios" e "não é função
  de segurança certificada".

**Fica fora:** envio de arquivos, gravação de imagens, acesso pela rede, login, CLP físico,
várias câmeras, escolha de modelo, limiares, N ou regiões.

**Webcam:** processada no próprio computador, sem gravar nada, com somente o autor diante
dela. É o último passo. Com câmera ao vivo o tempo até a decisão não é medido, pois quadros
podem ser descartados.

**Regra contra ajuste:** o que for visto no aplicativo ou na webcam só gera correção de
defeito. Não altera modelo, `conf_*`, N, `maioria` nem regiões, provisórios até a calibração.
Os resultados de teste da F4 não definem o detector.

### Respostas às perguntas da fase
O plano não lista perguntas. As do rascunho, respondidas pelo autor em 29/11/2026: webcam
incluída com a regra acima; F5 encerrada; telas acima suficientes; F8 depois das gravações.

### Técnica
- `fluxo.executar()` ganha um retorno opcional por quadro, com sinal de parada, sem duplicar o
  laço; o tempo de exibição sai das medições, como na janela do OpenCV. Interrupção da
  execução zera o CLP.
- CLP simulado em processo separado (`python -m epi.clp`), iniciado e encerrado pelo
  aplicativo; uma execução por vez.
- Só `127.0.0.1`, com as estatísticas do Streamlit desligadas (`.streamlit/config.toml`).
- Dependência `streamlit==1.67.0`, no extra opcional `app` (não vai ao Colab nem ao Kaggle).

### Entregas e critério de pronto
| Entrega | Onde fica | Como verificar |
|---|---|---|
| Retorno por quadro e câmera | `src/epi/fluxo.py`, `tests/` | `pytest`: quadros entregues, parada e interrupção zeram o CLP, nenhuma imagem salva |
| Aplicativo | `app/`, `.streamlit/`, README | um comando abre; conferido no navegador local |
| Demonstração | tela | três decisões por roteiro; E1 e E2 rodam; registradores conferem |
| Webcam | tela | o autor abre, confere e informa defeitos |

**Pronto quando:** as quatro linhas acima passam e o autor revisa na tela.

### Passos
1. Retorno por quadro e testes.
2. Aplicativo e configuração local.
3. Conferência no navegador e README.
4. Webcam: conferência pelo autor.
5. Revisão do autor e encerramento.

### Riscos e plano B
- **Pessoa real só na webcam ou na F6:** com E1 e E2 o vídeo montado só deu `BLOQUEADO`;
  defeitos de regiões, portão e pose podem aparecer tarde. Plano B: o vídeo de fumaça abre a
  F6, com espaço para corrigir defeitos antes da calibração.
- Ver a câmera ao vivo pode induzir ajuste: vale a regra contra ajuste.
- Exibir no navegador reduz os quadros por segundo: processar todos os quadros lidos, sem
  pular, e avisar quando o fluxo não acompanha o vídeo.

### Aprovação
- **Aprovado pelo usuário em:** 29/11/2026, com a webcam.

## Parte 2 — Encerramento

Fase não encerrada.
