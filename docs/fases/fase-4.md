# Fase 4 — Avaliação e teste entre bases

## Parte 1 — Abertura e detalhamento

- **Aberta em:** 27/11/2026
- **Lido antes de detalhar:** plano v1.3, metodologia v1.3 e encerramentos de
  [fase-2.md](fase-2.md) e [fase-3.md](fase-3.md). Comportamento da validação conferido no
  código do Ultralytics 8.4.219 instalado.

### Herdado das fases anteriores
- Pesos de E1 e E2 (SHA-256 na [fase-3.md](fase-3.md)) em `runs/pesos/` e no Drive.
- Divisões congeladas; testes ainda não usados. Pacote das bases no Drive em
  `epi-sistema/f2/bases_preparadas.tar`; o computador local não tem a cópia completa.
- Vistas de teste: `configs/base_e1.yaml`, `base_e1_cppe.yaml`, `base_e2.yaml` e
  `base_e2_sh17.yaml`, na chave `test`.
- Teste interno de E1 provavelmente otimista (92% das imagens de fotógrafos do treino).

### Objetivo e escopo
Responder à PQ1: métricas por classe e por tamanho de objeto de E1 e E2, no teste interno e
no teste entre bases, executadas uma única vez.

**Fica fora:** novo treino; ajuste de qualquer parâmetro depois de ver um resultado de
teste; escolha do modelo do sistema e dos limiares do ponto de controle (F6); outros
modelos, resoluções, sementes e intervalos de confiança (F8).

| Execução | Peso | Imagens |
|---|---|---|
| E1, interno | E1 | `val_files.txt` do SH17 (1.620) |
| E1, entre bases | E1 | Construction-PPE completa (1.000) |
| E2, interno | E2 | `val` da Construction-PPE (200) |
| E2, entre bases | E2 | `val_files.txt` do SH17 (1.620) |

### Respostas às perguntas da fase

**Limiar de confiança (decisão):** o mAP não depende de limiar. Já P, R e F1 do Ultralytics
são medidos na confiança de F1 máximo **do próprio conjunto avaliado**, o que no teste
seria escolher o limiar no teste. Por isso:

- um limiar por experimento, escolhido **no desenvolvimento**: o de maior F1 médio de
  pessoa, capacete, colete e luvas (curva suavizada como no Ultralytics);
- o mesmo limiar vale para o teste interno e o entre bases daquele experimento;
- no teste, P, R e F1 são lidos das curvas no ponto desse limiar;
- os dois valores são gravados em `configs/avaliacao.yaml` e publicados **antes** do teste;
- o limiar serve só para relatar a detecção: não define `conf_min` nem `conf_ok` do ponto
  de controle, calibrados na F6.

**Limiares de IoU (decisão):** pareamento com a marcação em 0,5 para P, R, F1 e mAP@0,5, e
de 0,5 a 0,95 para mAP@0,5:0,95. Supressão de caixas repetidas em 0,7, o padrão da
validação, sem busca.

**Demais argumentos (decisão):** o teste usa a mesma chamada da validação no desenvolvimento
da F3 (`treino.validar`, com um parâmetro de divisão): `imgsz` 640 e `batch` 16, com o
padrão da versão no restante (confiança mínima 0,001, até 300 detecções por imagem, `nms` e
precisão). A única adição é `save_json`, que grava as predições.

**Faixas de tamanho (decisão):** por área relativa, medida como a área da caixa depois de a
imagem ter o lado maior levado a 640 px, a entrada do modelo. Cortes do COCO: **pequeno**
abaixo de 32² px, **médio** de 32² a 96², **grande** acima de 96². Não dependem da resolução
nativa e ficam fixados antes de qualquer resultado.

O cálculo por tamanho do próprio Ultralytics usa pixels da cópia preparada, cujo lado maior
varia (até 1280, sem ampliar), e por isso não é usado. As predições salvas na execução e as
caixas marcadas são reescaladas **imagem a imagem** para lado maior 640, o campo `area` da
marcação é recalculado nessa escala e a avaliação é feita com `faster-coco-eval`, com até
300 detecções por imagem (o padrão do COCO é 100). **Dependência nova:**
`faster-coco-eval==1.8.1` no `pyproject.toml`, com pacote pronto para Windows (Python 3.13)
e Linux.

Por faixa não há P nem F1: um falso positivo não corresponde a uma caixa marcada, e
atribuir-lhe uma faixa seria uma regra à parte. Mostram-se R no limiar fixado e AP na regra
do COCO, em que caixas marcadas de outra faixa são ignoradas, assim como detecções sem par
fora da faixa. O AP por tamanho usa a interpolação do COCO e não é somável nem diretamente
comparável com o AP geral do Ultralytics; as tabelas dizem isso.

**Formato das tabelas (decisão):** CSV e Markdown em `experimentos/f4/`.

| Tabela | Linhas | Colunas |
|---|---|---|
| Por classe | uma por execução e classe | imagens, caixas, P, R, F1, mAP@0,5, mAP@0,5:0,95 |
| Por tamanho | execução, classe e faixa | caixas, R, AP@0,5, AP@0,5:0,95 |

- Resultado principal: pessoa, capacete, colete e luvas, com a média simples das quatro.
- Calçado e óculos em bloco separado, **exploratórios**, sem entrar na média.
- Classes `no_*`: só no teste interno de E2, em bloco separado. A linha "all" do
  Ultralytics não é usada, pois mistura classes diferentes conforme a execução.
- Faixa sem caixas aparece como "—"; a contagem de caixas acompanha cada valor.
- E1 e E2 só são comparados no mesmo conjunto: `val` do SH17 (E1 interno, E2 entre bases).
  O E2 não treinou no SH17 e não tem a sobreposição de fotógrafos que afeta o E1.

**Execução única (decisão):**
1. Todo o código é testado no desenvolvimento, sem abrir a divisão `test`.
2. Limiares e código são publicados; o notebook recusa código modificado.
3. Antes do teste, o desenvolvimento é reproduzido na mesma GPU e o mAP@0,5 e o
   mAP@0,5:0,95 (geral e por classe) são comparados com os da F3 (tolerância de 0,005);
   divergência interrompe. A diferença de P e R é só registrada (ver abaixo).
4. Cada execução grava predições, curvas e um marcador por último. Com o marcador, não
   roda de novo. Uma queda antes do marcador permite repetir, com registro.
5. Erro só na montagem das tabelas é corrigido a partir das predições salvas, sem nova
   inferência, e registrado.

**Ajuste durante o desenvolvimento (27/11/2026):** a tolerância valia para todas as
métricas. No desenvolvimento do E2 repetido no computador local (RTX 4060 Ti, cópia das
imagens preparada localmente), o mAP diferiu no máximo 0,0012 e a precisão de `no_helmet`,
0,012: P e R são lidos no ponto de F1 máximo, que se desloca com variações mínimas. A
tolerância passou a valer só para o mAP. Nenhum teste foi lido. Aprovado pelo autor em
27/11/2026, antes do teste, junto com a limitação dos fotógrafos (metodologia v1.5).

**Onde rodar (decisão):** Colab com Tesla T4, restaurando o pacote do Drive.

**Ajuste do local (28/11/2026):** o Colab não ofereceu GPU, e o autor escolheu o **Kaggle**
(*GPU T4 x2*, usando só a primeira). Não mudam o tipo de GPU da F3, o código de avaliação, as
listas, a regra dos limiares nem a execução única, e continuam as conferências de peso,
divisões e reprodução do desenvolvimento (que cobre diferenças de PyTorch e CUDA, registradas
na sessão). Mudam:

- o pacote das bases e os pesos (em base64) vão para um dataset **privado** do autor;
- todas as imagens restauradas são conferidas com `configs/divisoes/manifesto.csv`; as de
  `cppe6`, cópias das de `cppe`, são recriadas se a extração do Kaggle as perder;
- `desenvolvimento.json`, marcadores e predições ficam em `/kaggle/working`, que **não
  persiste** como o Drive. As duas passagens são feitas na mesma sessão e os resultados
  baixados após cada uma. Se a sessão cair antes do teste, o desenvolvimento é refeito e o
  teste é recusado caso o limiar mude. Se cair depois de um teste concluído, ele **não é
  repetido** sem decisão do autor, com registro. Essa última regra não é imposta pelo código: o notebook só recusa o teste quando o Kaggle
  informa execução em lote (`KAGGLE_KERNEL_RUN_TYPE`, variável a confirmar).

### Entregas e critério de pronto
| Entrega | Onde fica | Como verificar |
|---|---|---|
| Avaliação, faixas e tabelas | `src/epi/avaliacao.py`, `tests/test_avaliacao.py` | testes com caixas sintéticas: limiar, cortes de faixa, faixa vazia, médias, marcador |
| Limiares e argumentos | `configs/avaliacao.yaml` | commit anterior ao teste |
| Notebook | `notebooks/04_avaliacao.ipynb` | executa local no desenvolvimento e no Colab completo |
| Predições e curvas | Drive `epi-sistema/f4/` e cópia local, fora do git | SHA-256 no registro |
| Registro e tabelas | `experimentos/f4/` | commit, `codigo_modificado: false`, GPU, versões, SHA-256 dos pesos e das listas, limiares |

**Critério de pronto:** as quatro execuções concluídas uma vez, tabelas publicadas com as
classes principais separadas das exploratórias e revisadas pelo autor.

### Passos
1. `avaliacao.py`, testes e dependência fixada.
2. Notebook `04`; execução local em modo curto (`data/preparado_curto`, sem valor de
   resultado). Commit e envio, com autorização do autor.
3. Colab, só desenvolvimento: restaurar, conferir pesos e listas, reproduzir as métricas da
   F3 e escolher os limiares.
4. Gravar os limiares em `configs/avaliacao.yaml`; commit e envio.
5. Colab: rodar o teste.
6. Baixar os resultados, publicar tabelas e encerrar a fase.

### Riscos e plano B
- Sessão do Colab cai: repetir só as execuções sem marcador.
- Colab sem GPU disponível: esperar; rodar na máquina local exige baixar o pacote e é
  mudança a registrar.
- Poucas caixas em alguma faixa (colete, capacete): mostrar a contagem e não concluir sobre
  ela.
- `faster-coco-eval` falha ao instalar ou importar: parar e propor alternativa antes do
  teste.
- A metodologia pede P, R, F1 e AP "por classe e por tamanho"; por faixa saem só R e AP.
  Aprovar este detalhamento inclui registrar essa precisão na metodologia (v1.4).

### Observação para a F6
O ponto de controle usa o padrão de predição da versão, com supressão de caixas repetidas
em 0,5, diferente do 0,7 da avaliação. Definir o valor do sistema na calibração.

### Aprovação
- **Aprovado pelo usuário em:** 27/11/2026, com a dependência `faster-coco-eval` e commit e
  push a cada etapa testada.

## Parte 2 — Encerramento

- **Encerrada em:** pendente (falta a revisão das tabelas pelo autor)

### O que foi feito
Módulo `avaliacao`, testes e notebook `04`. No Kaggle (Tesla T4, execução `Interactive`,
28/11/2026), em duas passagens:

1. Desenvolvimento no commit `8da5abd`: F3 reproduzida, com diferenças de AP, P e R abaixo
   de 0,000002; limiares de confiança escolhidos e publicados no commit `1e4b72c`
   (E1 = 0,251 e E2 = 0,411).
2. **Teste executado uma única vez**, no commit `1e4b72c`, sem código modificado: as quatro
   execuções terminaram, cada uma com um só registro de sessão. **Não repetir.**

Conferido no computador local, sem inferência: SHA-256 das predições, marcações e curvas;
pesos, limiares, impressão do relatório das divisões, número de imagens, commit e sessão de
cada execução; e tabelas remontadas a partir dos arquivos salvos, idênticas às do Kaggle.

### O que mudou em relação ao detalhamento (e por quê)
- Kaggle no lugar do Colab, sem GPU disponível (ajuste do local, acima).
- Persistência do notebook em *Files only*: `/kaggle/working` sobreviveu ao desligamento da
  sessão antes e depois do teste, ao contrário do previsto no ajuste do local.
- As duas passagens rodaram em **sessões diferentes**, e não na mesma, com o mesmo tipo de
  GPU (Tesla T4) e as mesmas versões registradas. A reprodução da F3 foi feita na primeira
  sessão e **não foi repetida** antes do teste, que reaproveitou o `desenvolvimento.json`
  salvo, com o mesmo peso.
- `KAGGLE_KERNEL_RUN_TYPE` confirmada: valeu `Interactive` na execução.
- Predições e curvas **não estão no Drive**: ficam em `runs/kaggle/entrega.zip` (cópia local
  fora do git, 7.657.889 bytes, SHA-256
  `93e11d7743e068581be0b04f17f5233c40284889eff2a6a1fc36624ce3697782`) e na saída do notebook
  privado no Kaggle.

### Decisões tomadas
| Decisão | Motivo | Permanente? (copiar para o plano) |
|---|---|---|
| Avaliação no Kaggle (Tesla T4), com dataset privado | Colab sem GPU; escolha do autor | sim (já no plano) |
| Persistência *Files only* no notebook do Kaggle | não depender de uma única sessão entre as passagens | não |
| Teste da F4 encerrado no commit `1e4b72c`; não repetir | execução única | sim |

### Resultados
Tabelas completas: [por classe](../../experimentos/f4/por_classe.md) e
[por tamanho](../../experimentos/f4/por_tamanho.md) (também em CSV). Registro com commit,
versões, GPU, pesos, limiares e SHA-256:
[resumo.json](../../experimentos/f4/resumo.json) e
[desenvolvimento.json](../../experimentos/f4/desenvolvimento.json).

Média simples de pessoa, capacete, colete e luvas. P, R e F1 no limiar fixado no
desenvolvimento. **Estes números não escolhem modelo, limiar nem N.**

| Execução | Imagens | P | R | F1 | mAP@0,5 | mAP@0,5:0,95 |
|---|---|---|---|---|---|---|
| E1, interno (SH17) | 1.620 | 0,692 | 0,605 | 0,638 | 0,618 | 0,431 |
| E1, entre bases (Construction-PPE) | 1.000 | 0,879 | 0,707 | 0,779 | 0,781 | 0,562 |
| E2, interno (Construction-PPE) | 200 | 0,950 | 0,819 | 0,879 | 0,877 | 0,696 |
| E2, entre bases (SH17) | 1.620 | 0,386 | 0,526 | 0,381 | 0,361 | 0,232 |

**E1 e E2 no mesmo conjunto (teste do SH17, 1.620 imagens).** Só esta comparação usa as
mesmas imagens; E1 é teste interno e E2, entre bases.

| Classe | Caixas | E1 mAP@0,5 | E2 mAP@0,5 | E1 mAP@0,5:0,95 | E2 mAP@0,5:0,95 |
|---|---|---|---|---|---|
| pessoa | 2.734 | 0,894 | 0,741 | 0,720 | 0,467 |
| capacete | 154 | 0,699 | 0,390 | 0,484 | 0,268 |
| colete | 97 | 0,391 | 0,173 | 0,222 | 0,114 |
| luvas | 529 | 0,486 | 0,142 | 0,298 | 0,080 |
| média | — | 0,618 | 0,361 | 0,431 | 0,232 |

**E1 teve valores maiores entre bases do que no interno.** Os conjuntos são diferentes.
Nas classes principais, as caixas pequenas são 523 de 3.514 (15%) no interno e 3.175 de
7.764 (41%) entre bases. Nas faixas pequena e média, a média das principais foi maior entre
bases (R 0,454 e 0,892; no interno, 0,286 e 0,670), com poucas caixas de colete no interno
(36 pequenas e 41 médias). A causa não foi investigada.

**Faixas com poucas caixas** não sustentam conclusão, por exemplo luvas grandes na
Construction-PPE (6 entre bases de E1, 1 no interno de E2) e óculos grandes (13 no SH17,
1 na Construction-PPE completa, nenhuma no interno de E2). A média das principais por faixa
inclui as luvas; óculos fica fora dela.

| Exp. | SHA-256 do peso | Limiar |
|---|---|---|
| E1 | `be63f8282c23856dd99c015998262b055f41462410fdae164a68820ad94203e4` | 0,251 |
| E2 | `3699e24794547147570842171f4b2a8f4137085071249ad89d846d77ad949d8b` | 0,411 |

### Limitações
- Teste interno de E1 provavelmente otimista: 92% das imagens são de fotógrafos do treino.
- Teste interno de E2 com só 200 imagens, em base com forte indício de imagens geradas.
- Poucas caixas de capacete (154) e colete (97, em 45 imagens) no teste do SH17.
- Uma semente por experimento e sem intervalos de confiança (F8).
- Bases públicas: nada aqui mede o desempenho no ambiente das gravações.

### Pendências
- Revisão das tabelas pelo autor, para encerrar a fase.
- A célula de texto do notebook `04` ainda diz que os resultados do Kaggle se perdem ao fim
  da sessão.
- Opcional: guardar uma cópia de `entrega.zip` no Drive (`epi-sistema/f4/`).

### O que a próxima fase precisa saber
- Modelo, limiares do ponto de controle e N são escolhidos na calibração da F6, sem usar
  estes resultados.
- Os limiares de `configs/avaliacao.yaml` servem só ao relato desta fase.
- A avaliação usou supressão de caixas repetidas em 0,7; o ponto de controle usa 0,5.

### Atualizações feitas
- [ ] Status no plano (após a revisão do autor)
- [x] Decisões acumuladas no plano
- [x] Metodologia: nada
