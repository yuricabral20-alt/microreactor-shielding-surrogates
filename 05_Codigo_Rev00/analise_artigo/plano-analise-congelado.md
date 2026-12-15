# Plano de análise congelado do Artigo 3 (BJRS)

**Versão:** APROVADA pelo Yuri em 25/11/2026, 20h18 (horário de Brasília). Erro-alvo do custo amostral aprovado em 0,70.
**Congelamento:** os hashes SHA-256 desta versão e dos arquivos da seção 9 estão em `05_Codigo_Rev00/analise_artigo/CONGELAMENTO_2026-11-25.txt`. Nenhum item abaixo muda depois disso. Mudança forçada por erro de código é registrada como desvio, com data, motivo e efeito, na seção 10.
**Estado do teste reservado na data deste plano:** não aberto (nenhum `TESTE_RESERVADO_USADO.json` e nenhum `metricas_teste*.csv` na pasta `Artigo_IA`, conferido em 25/11/2026). Nenhuma dose das 80 configurações reservadas foi lida ou citada.

Fontes das decisões: `claude/decisoes-sem-reuniao-2026-11-25.md` (D1, D2, D3), `claude/estado-2026-11-11-campanha-e-ressalvas.md` (R4, R5, R6), `claude/00-PONTO-DE-PARTIDA.md` (escopo do professor).

---

## 1. Dados

1. Grandeza: taxa de equivalente de dose ambiente H*(10), coeficientes da ICRP 74 dobrados nos espectros gravados nos detectores (`hstar10.py`, `rev00/icrp74_hstar10.py`), a mesma do pôster. Alvo dos modelos: log10 de H*(10) em mSv/h, separadamente em cada detector. As doses dos dois detectores nunca se somam.
2. Base de rótulos: `03_OpenMC/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv` (campanha mais refinamento do pôster), lida por `experimento.carregar_base(..., normalizacao="Hstar")`.
3. Desenvolvimento: 183 de 200 configurações com dose nos dois detectores. As 17 sem dose (dentro do teto de tempo) ficam fora e são relatadas como limite do domínio de validade.
4. Teste reservado: 80 configurações. As sem dose ficam fora pela mesma regra, e o número excluído é relatado.
5. Variância de cada rótulo: σ_log10 = RSD / ln 10, usada como ruído por ponto no GP.

## 2. Modelos e representações (sem mudança em relação ao pôster)

1. GP: Matérn 5/2 com ARD nas variáveis contínuas padronizadas × núcleo categórico de correlação constante entre ordens (R4), hiperparâmetros por máxima verossimilhança com 5 reinícios (`rev00/modelos.py`, `GPDose`, padrão).
2. CatBoost: grade fixa (profundidade 3, 4, 6 e l2 1, 3, 10), escolha por validação cruzada de 5 dobras interna ao treino, 500 iterações, taxa 0,05 (`CatBoostDose`).
3. Representações: bruta (6), controle polinomial com interações (15), física (15) com os coeficientes de `rev00/coeficientes.json` no estado atual.
4. Ablação: física sem o bloco de geometria (massa), sem o bloco de material (4 frações) e sem o bloco de transporte (4 espessuras ópticas).
5. Padronização ajustada só no treino, dentro do `fit`.
6. As métricas de validação usadas no artigo são recalculadas no ambiente da seção 9, para que validação e teste venham do mesmo ambiente. Diferenças em relação ao pôster são relatadas se ocorrerem.

## 3. Avaliação no teste reservado (uso único)

1. Comando único: `aprender.py experimento --avaliacao teste --normalizacao Hstar --resultados <base da seção 1>`. O código grava a trava e se recusa a rodar de novo.
2. Treino: as mesmas 10 sequências aninhadas de 25, 50 e 100 configurações (`doe/sequencias.csv`) e o conjunto completo de 183, com as mesmas sementes da validação. Avaliação nas configurações de teste com dose.
3. Métrica principal: RMSE do log10 da taxa de H*(10) em cada detector. Secundárias: MAE e R², na mesma escala. O fator 10^RMSE pode acompanhar o RMSE no texto.
4. Comparações principais (confirmatórias): física − controle e física − bruta, por tamanho (25, 50, 100), detector e modelo. Diferença pareada do RMSE por sequência, teste de Wilcoxon exato bilateral. Correção de Holm dentro de cada família de 12 testes (3 tamanhos × 2 detectores × 2 modelos), uma família por comparação. Nível de 0,05 no p corrigido.
5. Ablação (secundária): física sem bloco − física, mesma estatística, uma família de 12 por bloco.
6. Treino com 183: só descritivo, porque as sequências coincidem.
7. Custo amostral: menor tamanho de treino cuja mediana do RMSE atinge o erro-alvo de 0,70 no log10 (fator de cerca de 5 na taxa de dose), por detector, modelo e representação. O valor foi escolhido em 25/11/2026 com base na validação interna, para discriminar entre as combinações (0,48 não seria atingido por nenhuma e 0,85 por quase todas), antes da abertura do teste.
8. Análise exploratória (rotulada como tal): RMSE só nos pontos de teste com RSD ≤ 20 %.
9. Relato: todas as células, com RMSE absoluto, mediana das diferenças, número de sequências favoráveis, p bruto e p de Holm. O resumo e as conclusões só destacam diferenças com p de Holm < 0,05. A ausência de diferença não é apresentada como equivalência.
10. O resultado do teste é relatado como sair, mesmo se for pior que o da validação. Nada é ajustado depois.

## 4. Otimização (D2, D3)

1. Substituto: GP da seção 2, treinado nas 183 configurações de desenvolvimento, um por detector e por representação (`aprender.py otimizar`). O teste reservado não entra no treino.
2. NSGA-II (pymoo, variáveis mistas): população 100, 200 gerações, semente 1. Objetivos: massa (t) e volume (m³) exatos da caixa (`geometria.py`). Espessuras de 23 a 67 cm por camada e ordem categórica de 6 níveis.
3. Restrição principal (R5): μ + 1,645σ ≤ log10(0,1 mSv/h) em cada detector, separadamente, com σ latente do GP.
4. Três rodadas, uma por representação (bruta, controle, física), com a mesma representação nos dois detectores.
5. Sensibilidade: as mesmas três rodadas com k = 0 (média). Essas frentes não são confirmadas no OpenMC.
6. Verificação de convergência do NSGA-II: a mesma rodada repetida com 150 gerações (mesma semente, mesma trajetória até a geração 150) e hipervolume das duas frentes calculado com o mesmo ponto de referência nas três representações. Diferença relativa relatada. Feita em script de análise separado, sem alterar o código congelado.
7. A comparação entre as três frentes é descritiva.

## 5. Seleção das confirmações (R6)

1. 20 projetos: 7 da frente física, 7 da de controle e 6 da bruta, espaçados uniformemente em volume sobre cada frente com k = 1,645, extremos incluídos (`otimizacao.selecionar_confirmacoes`). Sobra redistribuída se uma frente tiver menos pontos que a cota.
2. Ordem de execução, fixada antes da primeira rodada: dentro de cada frente, menor volume, maior volume e, depois, os intermediários em volume crescente. As frentes alternam na ordem física, controle, bruta. A lista com a ordem é gravada em `confirmacoes_20.csv` antes da primeira sessão.

## 6. Execução das confirmações (D1)

1. Mesmo modelo em dois estágios da campanha (`rodar.py estagio2`), mesma fonte de superfície do estágio 1, mesmas janelas de peso, 20 000 partículas por lote, sementes novas e distintas das da campanha.
2. Orçamento fixo de 6 h de relógio por confirmação (`--tempo-max 21600`), em 28 threads. A rodada termina antes só se atingir RSD de 2 % nos dois detectores.
3. Sessões de no máximo 12 h seguidas a partir do início manual, com retomada do último statepoint e aviso na tela ao fim, sem desligar o PC.
4. Data de corte: nenhuma confirmação nova começa depois de 08/12/2026. O artigo relata quantas foram feitas.
5. H*(10) calculado pelo mesmo pós-processamento da seção 1.

## 7. Análise das confirmações

1. Classe de cada projeto: factível (os dois detectores abaixo da meta), não factível (algum detector acima) ou ambíguo (|log10 D + 1| < 2σ_log10 em algum detector, com σ_log10 = RSD obtido / ln 10). A classe ambígua prevalece sobre as outras duas.
2. Por representação: número de projetos em cada classe, erro previsto − recalculado do log10 em cada detector (média e média do valor absoluto), e fração de recalculados abaixo de μ + 1,645σ (cobertura), comparada com a cobertura medida na validação (81 a 86 %).
3. Relato projeto a projeto: ordem, espessuras, massa, volume, μ, σ, dose recalculada, RSD obtido e classe em cada detector.
4. Comparação entre representações só descritiva, sem teste de hipótese.
5. A conclusão do objetivo (iii) diz quantos projetos confirmados atenderam à meta em cada detector. Nada de conclusão sobre projetos ótimos sem simulação.
6. A classificação em três classes é feita em script de análise separado, sem alterar `otimizacao.avaliar_confirmacoes`.

## 8. O que não é permitido depois do congelamento

Trocar representações, coeficientes, atributos, núcleo ou hiperparâmetros dos modelos, sequências, sementes, k, regra de seleção, ordem de execução, orçamento das confirmações, erro-alvo ou critério de classe. Abrir o teste mais de uma vez. Usar o teste para qualquer escolha. Aumento sintético de dados, transferência de aprendizado e aquisição ativa continuam proibidos.

## 9. Ambiente e rastreabilidade

1. Hash SHA-256, na data do congelamento, de `rev00/*.py`, `rev00/coeficientes.json`, `aprender.py`, `rodar.py`, `hstar10.py`, `doe/doe_rev00.csv`, `doe/sequencias.csv`, da base de rótulos da seção 1 e deste plano, gravados em `05_Codigo_Rev00/analise_artigo/CONGELAMENTO_2026-11-25.txt`.
2. Ambiente do aprendizado (treino final, NSGA-II, validação recalculada e teste): Python 3.10.12, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2, CatBoost 1.2.10, pymoo 0.6.2. Os 29 testes automáticos de `05_Codigo_Rev00/testes` passaram nesse ambiente em 25/11/2026. Versões fixadas em `05_Codigo_Rev00/analise_artigo/requirements_artigo.txt`.
3. Ambiente do OpenMC (confirmações): o mesmo contêiner Docker da campanha (`openmc/openmc:latest` em uso em 11/11/2026), versão registrada na primeira sessão de confirmação.

## 10. Desvios registrados após o congelamento

**Desvio 1 (D13), aprovado pelo Yuri em 25/11/2026, 21h39, antes de qualquer confirmação no OpenMC.**
- O que muda: a seleção da seção 5 (7/7/6 só com k = 1,645) passa a 3 projetos por frente nas 6 frentes (física, controle e bruta, com k = 1,645 e k = 0), 18 no total. Em cada frente, menor volume, maior volume e o mais próximo do volume central (`otimizacao._espacados` com n = 3). A seção 4.5 deixa de valer na parte "essas frentes não são confirmadas".
- Ordem de execução: rodada 1 com o menor volume das 6 frentes, rodada 2 com o maior volume, rodada 3 com o central. Dentro de cada rodada, física, controle e bruta com k = 1,645 e depois as mesmas com k = 0. Ids 1001 a 1018 em `analise_artigo/doe_confirmacoes_d13.csv` e `analise_artigo/confirmacoes_18.csv`, gerados por `analise_artigo/selecionar_confirmacoes_d13.py`.
- Motivo: as frentes saíram estreitas (dentro de cada frente com k = 1,645, no máximo 21 t e 9 m³ de diferença), de modo que 6 ou 7 projetos por frente seriam quase réplicas. Todas as frentes estão na ordem 5 (p-a-c) e entre 1 053 e 1 201 t, abaixo da configuração factível de desenvolvimento mais leve (1 454 t). Confirmar também as frentes com k = 0 testa no OpenMC o efeito da margem do R5, que é a principal limitação declarada (calibração de 81 a 86 %).
- Por que é aceitável: a mudança usa só propriedades das frentes, observáveis sem simulação, e foi feita antes de qualquer resultado de confirmação. A análise da seção 7 passa a comparar também k = 1,645 e k = 0, sempre de forma descritiva.
- Efeito: 18 confirmações em vez de 20, cerca de 9 sessões de 12 h em vez de 10.

**Desvio 2 (pedido escrito do orientador). Uso das análises novas autorizado pelo Yuri em 10/12/2026, 10h55, e registro neste plano autorizado em 10/12/2026, 15h04 (horário de Brasília).**
- Origem: revisão escrita do orientador ("Revisão inicial.docx", itens B, C, D e F) e mensagem de WhatsApp de 10/12/2026, 00h48: "toda análise nova no conjunto de teste (inclusive a Tweedie)". Pela hierarquia do projeto, o texto escrito do orientador prevalece sobre a regra de uso único da seção 3.
- O que muda: o conjunto de teste, aberto uma vez em 28/11/2026, volta a ser usado só para análises novas pedidas pelo orientador. Os modelos da seção 2 são treinados de novo com as mesmas sementes, sequências, representações e hiperparâmetros e preveem os 68 casos de teste com escore. Escopo autorizado:
  1. bootstrap pareado dos 68 casos, com IC de 95 % das diferenças de RMSE;
  2. erro por faixa de RSD e repetição das comparações só com rótulos de RSD < 50 %;
  3. métricas sem as ordens C-P-S e P-C-S;
  4. massas placebo, volumes por material, controle só com interações e ablação por grupos, incluindo os produtos;
  5. calibração do GP no teste por ordem, faixa de RSD e distância ao treino, com cobertura unilateral de μ + 1,645σ e cobertura conjunta dos dois detectores;
  6. regressão ridge polinomial;
  7. CatBoost com perda Tweedie e ligação logarítmica;
  8. SHAP do CatBoost, com o pacote shap instalado só para essa análise.
- O que não muda: os resultados confirmatórios da seção 3 (abertura de 28/11/2026, Wilcoxon e Holm em famílias de 12) continuam os relatados. Nenhuma representação, coeficiente, hiperparâmetro, semente, k, seleção ou critério de classe é alterado. Nada é escolhido com base no teste.
- Rótulo: todas as análises acima são post hoc e são relatadas como tal, qualquer que seja o resultado.
- Reprodutibilidade: a reexecução do GP não reproduz exatamente o resultado congelado (por exemplo, RMSE 0,529 contra 0,547 em n = 183, axial, física), porque a otimização dos hiperparâmetros cai em ótimos locais diferentes entre máquinas (até 0,07, checagem de 02/12/2026). O artigo informa que os intervalos de bootstrap vêm da reexecução. O CatBoost reproduz exatamente.
- Sem transporte novo: as séries de H*(10) por statepoint das 18 verificações e da E11 foram lidas dos arquivos existentes (`02_Entregas/3_Artigo_BJRS/analises_professor_2026-12-10/convergencia_18_hstar/`). O último ponto de cada série reproduz o valor final gravado (diferença máxima de 2e-16 em log10).
- Por que é aceitável: o desvio atende a pedido explícito do orientador, preserva os resultados confirmatórios e não muda modelo, frente ou seleção de projetos.

**Nota ao Desvio 2 (15/12/2026), sem alterar o texto acima.**
- Reprodutibilidade: depois do registro do Desvio 2, a diferença do GP foi atribuída ao BLAS multithread. Com OMP_NUM_THREADS, OPENBLAS_NUM_THREADS e MKL_NUM_THREADS iguais a 1, a reexecução reproduziu os 372 valores de RMSE de teste pré-especificados do GP e os 372 do CatBoost (diferença máxima de 4 × 10⁻¹⁶ em log10). As análises post hoc do artigo usam a reexecução com 1 thread (`02_Entregas/3_Artigo_BJRS/analises_posthoc_2026-12-10/`).
- SHAP (item 8 do escopo): foram usados os valores SHAP nativos do CatBoost (`get_feature_importance(type="ShapValues")`), e não o pacote shap.

**Desvio 3 (15/12/2026, a pedido do orientador no parecer final de 14/12/2026).**
- O que muda: a regra da seção 7 dizia que a classe ambígua prevalece quando uma das pontuações fica a menos de 2σ_MC da meta. Depois dos resultados, um projeto acima da meta por mais de 2σ_MC em um local passou a ser contado como não confirmado mesmo que seja ambíguo no outro, porque exceder a meta em um local basta para a falha.
- Efeito: os projetos 1009 e 1016 passam de ambíguos a não confirmados, e a contagem fica 18 não confirmados, 0 ambíguos e 0 confirmados.
- Declaração: a regra original e a mudança estão declaradas na Seção 2.6 do artigo. O texto anterior deste plano não foi alterado.
