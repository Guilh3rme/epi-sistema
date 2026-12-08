# Fase 6 — Gravações de calibração e de teste

## Parte 1 — Abertura e detalhamento

- **Aberta em:** 08/12/2026
- **Lido antes de detalhar:** plano v1.8, metodologia v1.8 e [fase-5a.md](fase-5a.md).

### Herdado das fases anteriores
Verificação contínua (v1.7): o resultado da passagem é o evento `resultado`. Monitoramento
(v1.8) não é avaliado. Parâmetros provisórios; E1 e E2 sem escolha. Pendências da F5A.

### Objetivo e escopo
Calibrar (30 passagens, um dia), congelar e testar (100 passagens, outro dia, uma única vez,
com A e B). Fora: treinar, comparações e intervalos (F8), outras pessoas.

### Respostas às perguntas da fase
- **Condições:** 2 níveis de luz x 2 distâncias, com valores medidos e anotados antes.
- **Passagem:** um arquivo por passagem, com cerca de 10 s diante da câmera, parado no começo
  e com movimentos depois.
- **Roteiro:** `configs/gravacoes/roteiro.csv`, sorteado com semente fixa, em blocos de luz.
- **Situação real:** `conferir` registra hash, quadros e fps em `conferencia.csv` (local); o autor
  assiste, confirma a situação, anota luz e distância medidas e marca `conferido`. O lote lê a
  situação dali e recusa vídeo não conferido ou alterado.
- **Falha ao processar:** na calibração, interrompe; no teste, o arquivo conta `INDETERMINADO`
  e a falha fica anotada, sem repetir o teste.
- **Teste:** só com `configs/gravacoes/congelada.yaml` publicada; o detector vem dela.
- **Regravar:** só por falha de gravação, decidida sem ver a saída do sistema, e anotada.
- **Mais de uma passagem no arquivo:** não conforme conta liberação se alguma liberar;
  conforme só se todas liberarem; no resto, vale a pior (conforme: `BLOQUEADO`; não conforme:
  `INDETERMINADO`). Arquivo sem passagem conta `INDETERMINADO`.
- **Escolha na calibração:** menor taxa de liberação indevida entre as configurações que
  respeitam o teto de indeterminados; empate pela menor negação a conformes. A grade de
  valores é escrita antes de abrir os vídeos.

### Entregas e critério de pronto
| Entrega | Onde fica | Como verificar |
|---|---|---|
| Roteiro de gravação | `configs/gravacoes/` | contagens iguais às da metodologia |
| Processamento em lote e matriz | `src/epi/gravacoes.py` | testes com dados simulados |
| Configuração congelada | `configs/`, commit publicado | anterior ao dia do teste |
| Matrizes de A e B | `experimentos/f6/` | sem imagens |

### Passos
1. Roteiro e processamento em lote (não dependem de gravações).
2. Definir ética, meta de liberação indevida e teto de indeterminados com o orientador.
3. Reunir os EPIs; vídeo de fumaça só com o autor.
4. Gravar e calibrar; congelar e publicar.
5. Em outro dia, gravar o teste, conferir a situação real e processar uma única vez.

### Riscos e plano B
- Um só participante e um ambiente: os resultados não se generalizam; declarar.
- Pose falha com EPIs: B tende a `INDETERMINADO`.
- `shoes` e `glasses` do SH17 incluem itens comuns: o cenário de item comum tende a liberar.
- Verificação contínua: a liberação indevida cresce com a duração da passagem.

### Aprovação
- **Aprovado pelo usuário em:** 08/12/2026, somente o passo 1. Os passos 2 a 5 dependem dos
  EPIs e do orientador, e a gravação pede nova confirmação.

## Parte 2 — Encerramento

Fase não encerrada. **08/12/2026:** passo 1 feito (roteiro com 130 passagens e processamento em
lote, ensaiados com cópias do vídeo de demonstração). **Pendente:** a grade de calibração (o lote
só varia o detector); fazê-la salvando detecções e poses uma vez por detector.
