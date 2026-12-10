# Ambiente de simulacao fixado (27/10/2026)

## O que foi fixado

| Item | Valor |
|---|---|
| Codigo | OpenMC 0.15.3 |
| Imagem Docker | `openmc/openmc:latest` |
| Digest (identificador imutavel) | `sha256:efe6796f94fd0c0341f8a419603f97d7d66bc8a02acdfb4bd14c589d2d51ca7b` |
| Dados nucleares | ENDF/B-VII.1 local, 967 entradas em `03_OpenMC/dados_nucleares/endfb71/cross_sections.xml` |
| Maquina do Yuri | 28 threads logicos visiveis ao Docker |

A tag `latest` e um nome movel. O que identifica a imagem de forma permanente e o digest acima.
Para garantir a mesma versao em outra maquina (inclusive a do professor), usar:

    docker pull openmc/openmc@sha256:efe6796f94fd0c0341f8a419603f97d7d66bc8a02acdfb4bd14c589d2d51ca7b

## Rotina para abrir o ambiente (PowerShell, Windows)

1. Abrir o Docker Desktop e esperar "Engine running".
2. Entrar no conteiner com a pasta do projeto montada em /work:

    docker run -it --rm -v "C:\Users\yuric\Desktop\Artigo_IA:/work" -w /work openmc/openmc:latest bash

3. Ja dentro do conteiner, apontar a biblioteca (precisa ser refeito a cada entrada):

    export OPENMC_CROSS_SECTIONS=/work/03_OpenMC/dados_nucleares/endfb71/cross_sections.xml

4. Para sair: `exit`.

## Teste de fumaca no PC, 27/10/2026

Comando (uma linha):

    python3 /work/01_Professor/Scripts_OpenMC/simulate_reutilizavel.py --config-csv /work/03_OpenMC/trabalho/A2D011.csv --output-base /work/03_OpenMC/trabalho/smoke_20261027 --config-id 1 --batches 5 --inactive 2 --particles 50000 --threads 8 --random-seed 2026114011

Resultado:

| Grandeza | PC, OpenMC 0.15.3, 8 threads | Colab, OpenMC 0.16.0, 2 threads (19/10) |
|---|---|---|
| k-effective (track-length) | 0,98535 +/- 0,03332 | 0,98584 +/- 0,02864 |
| Fracao de fuga | 0,03277 +/- 0,00661 | 0,03245 |
| Taxa, lotes inativos | 62 589,7 particulas/s | 4 209,86 particulas/s |
| Taxa, lotes ativos | 27 038,8 particulas/s | 2 627,59 particulas/s |
| Tempo total | 23,6 s | nao registrado |

k por lote: 0,25208 / 0,75264 / 0,92025 / 1,00552 / 1,03028. Confirma que a fonte nao converge
com 2 lotes inativos, a explicacao ja dada ao professor em 19/10.

Doses do teste: radial 7,743e+07 mSv/s com erro relativo de 81,52 %; axial exatamente 0,000e+00
(nenhuma particula chegou ao detector de extremidade com 50 000 particulas). Os valores absolutos
nao sao fisicos e decorrem dos erros de normalizacao do script, listados abaixo.

## Erros do script confirmados nesta execucao

1. O filtro de particulas nao e aplicado. O proprio OpenMC emitiu, 19 vezes, o aviso
   "You are tallying the 'flux' score and haven't used a particle filter. This score will include
   contributions from all particles." Confirma o erro 1 da secao 8.2 do ponto de partida: o tally
   "_n" soma neutrons e fotons com o coeficiente de neutron.
2. k_eff e as metricas de malha saem N/A no relatorio e NaN no CSV, porque o statepoint e apagado
   antes de ser relido ("Statepoint removido (5.3 MB)"). Erro 5 da secao 8.2.
3. As doses de malha saem N/A pelo mesmo motivo.
4. Nenhum aviso sobre `settings.threads` apareceu nesta versao; as threads vieram do argumento
   --threads normalmente.

## Pendencia aberta

Confirmar com o professor que a maquina de 72 threads vai rodar a mesma imagem, pelo digest.
Se ela ja tiver outra instalacao do OpenMC, decidir qual versao fixar antes da campanha.
