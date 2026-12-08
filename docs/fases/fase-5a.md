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
- Fonte: demonstração montada do `bus.jpg`, vídeo de fumaça em `data/fumaca/` ou webcam.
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

- **Encerrada em:** 08/12/2026, após o autor conferir os dois modos na webcam com E1 e E2.

### O que foi feito
App local com fontes demonstração, vídeo e webcam, em dois modos para uma pessoa: ponto de
controle e monitoramento. CLP simulado, eventos sem imagens e 141 testes.

### O que mudou em relação ao detalhamento (e por quê)
Verificação contínua (v1.7) e monitoramento (v1.8), a pedido do autor após usar a webcam;
guias de tela e contagens nos eventos para entender as recusas. Valores de `conf_*`, N,
`maioria` e regiões não mudaram; `max_quadros` foi removido.

### Resultados
Conferência funcional, só com luvas e sem situação real anotada: **não são resultado de
pesquisa nem comparam E1 e E2**. Os dois detectores chegaram a liberar no ponto de controle;
sem luvas, com E1, não houve liberação num teste curto. O autor achou o monitoramento pouco
conclusivo com E2. A preferência observada não escolhe o modelo: a escolha é na calibração.

### Pendências
- Capacete, óculos, calçado e colete quase não exercitados com pessoa real.
- Teste longo sem o EPI, em movimento, para a liberação indevida da verificação contínua.
- Segunda pessoa falsa (objeto na borda da imagem) e oscilação do monitoramento.

### O que a próxima fase precisa saber
Contar o evento `resultado` por passagem, não `decisao`. Monitoramento não é avaliado.

### Atualizações feitas
- [x] Status no plano
- [x] Decisões acumuladas no plano
- [x] Metodologia (v1.7 e v1.8)

**Andamento (29/11/2026),** conferido pelo assistente no navegador local (RTX 4060 Ti):
- Passos 1 a 3 feitos; 129 testes passam.
- **Streamlit mantido** pelo autor em 29/11/2026, após comparação com outras opções.
- **Interface revista** a pedido do autor: três estados (pronto, executando e resultado), uma
  ação principal por vez, opções travadas durante a execução, sinal do CLP em destaque, tema
  claro com cor de ação neutra e **sem animações**. Cada execução só começa pelo botão.
  Mudar uma opção não interrompe mais a execução, pois as opções ficam travadas: para-se com
  "Parar" ou fechando a aba.
- Conferido numa área de 1366 x 657: a execução cabe com 15 pontos de rolagem, e as telas
  pronta e de resultado, sem rolagem. Requisições do navegador só para `127.0.0.1`.
- Uma segunda aba é recusada enquanto há execução.
- Demonstração roteirizada: as três decisões, iguais às esperadas no roteiro.
- E1 e E2 rodam; sobre o vídeo montado só deram `BLOQUEADO`, como na F5.
- Fonte de vídeo conferida com uma cópia temporária do vídeo montado. **Mudança em relação ao
  detalhamento:** o aplicativo lista só `data/fumaca/`, e não todo `data/`, para nunca abrir
  gravações de calibração ou de teste, que são processadas nas condições da F6.
- "Parar" e fechamento da aba durante a execução encerram o fluxo e zeram o CLP (conferido nos
  eventos).
- O fluxo não grava imagens. O aplicativo só monta o vídeo sintético da demonstração, a
  partir do `bus.jpg`, em `runs/f5a/` (fora do git). Escutas só em `127.0.0.1`.
- Velocidade com pessoa, vídeo de 30 quadros/s: a primeira versão da tela ficou em 25 a
  27; a revista, que só redesenha o painel quando ele muda, deu 29,6 e 30,6 em duas execuções
  com E1. Sem interface: 30,5 a 31,3. A folga é mínima, e o tempo até a decisão só é exibido
  quando o fluxo acompanha o vídeo.
- **Webcam não conferida:** falta o autor abrir e informar defeitos (passo 4).

**Andamento (08/12/2026),** com o autor na webcam:
- Correções de tela: caixas legíveis, motivo da recusa do quadro, silhueta da pose, marca na
  região sem detecção e contagens nos eventos. Parâmetros mantidos.
- **Mudança de método aprovada pelo autor (v1.7):** verificação contínua; faixa `LIBERADO` só
  com a liberação ativa no CLP. Demonstração roteirizada: mesmos resultados por passagem.
- Falta o autor conferir a verificação contínua na webcam.- **Modo de monitoramento (v1.8),** a pedido do autor, para uma pessoa. Conferido nos dois
  modos com a demonstração roteirizada, pela interface de teste do Streamlit; falta a webcam.
