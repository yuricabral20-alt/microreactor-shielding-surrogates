# Physics-informed features and Monte Carlo dose-estimate reliability in surrogate models of microreactor shielding

Code, data, OpenMC inputs and SHA-256 hashes supporting the article of the same title submitted to the Brazilian Journal of Radiation Sciences (BJRS).

Authors: Yuri Cabral Cordeiro, Camylla Soares Koswoski, Wallace Vallory Nunes and João Vitor Mendes da Silva. Instituto Militar de Engenharia (IME), Rio de Janeiro, Brazil.

## Contents

The folder tree keeps the paths used during the study, so that the hash records can be checked directly from the repository root.

| Path | Content |
|---|---|
| `05_Codigo_Rev00/rev00/` | Study package: geometry, materials, OpenMC model and weight windows (`modelo_openmc.py`), dose post-processing, input representations (`atributos.py`), Gaussian process and CatBoost surrogates (`modelos.py`), NSGA-II (`otimizacao.py`), statistics and experiments |
| `05_Codigo_Rev00/*.py` | Drivers: transport campaign (`rodar.py`), label extension (`refinar.py`), H*(10) folding (`hstar10.py`), learning, optimization and verification (`aprender.py`, `confirmar.py`), replicate study (`e11.py`), DOE generation (`gerar_doe.py`) and environment validation |
| `05_Codigo_Rev00/testes/` | Automated tests (pytest) |
| `05_Codigo_Rev00/doe/` | Design of experiments (`doe_rev00.csv`, 200 development and 80 test configurations) and the ten nested training sequences (`sequencias.csv`). The `*_lhs.csv` files are an unused variant |
| `05_Codigo_Rev00/analise_artigo/` | Prespecified analysis plan (`plano-analise-congelado.md`, in Portuguese), hash record (`CONGELAMENTO_2026-11-25.txt`), environment (`requirements_artigo.txt`), validation and test metrics, Pareto fronts, the 18 verified designs and the single opening of the test set |
| `03_OpenMC/trabalho/rev00/campanha/` | Labels: `hstar10_refinado_poster_2026-11-15.csv` (H*(10) labels used by the models), `hstar10_campanha_2026-11-14.csv` (900 s values before extension) and effective-dose results (`resultados*.csv`). Per-run `resultado.json` and OpenMC `geometry.xml`, `materials.xml` and `tallies.xml` for the 280 configurations |
| `03_OpenMC/trabalho/rev00/estagio1/` | Eigenvalue stage inputs and summary (k_eff, normalization, recorded surface source) |
| `03_OpenMC/trabalho/rev00/confirmacao/` | Transport verification of the 18 optimized designs (ids 1001 to 1018) |
| `03_OpenMC/trabalho/e11_replicas/` | Replicate runs of development configurations 54 and 126 and the 6 h run of id 54 |
| `03_OpenMC/trabalho/rev00/teste_fonte_*/` | Results of the matching-shield source test |
| `02_Entregas/3_Artigo_BJRS/exploratorias_*/` | Sensitivity and exploratory analyses (scripts and outputs) |
| `02_Entregas/3_Artigo_BJRS/analises_professor_2026-12-10/convergencia_18_hstar/` | Running H*(10) estimates of the verification and replicate runs, read from existing statepoints |
| `02_Entregas/3_Artigo_BJRS/analises_posthoc_2026-12-10/` | Post hoc analyses on validation and test data (Deviation 2 of the plan): case bootstrap, filters, variants, ridge, Tweedie loss, GP coverage, SHAP, reproducibility refits |
| `02_Entregas/3_Artigo_BJRS/figuras_e_tabela_s8_2026-12-15/` | Scripts and images of Figs. 2, 3, S3 and S4 and the script of Table S8 |
| `supplementary_material/supplementary_material.pdf` | Supplementary material of the article (Tables S1 to S9, Figs. S1 to S4) |
| `SHA256SUMS.txt` | SHA-256 of every file in this repository |

## Not included

- OpenMC statepoints (`*.h5`, about 0.6 GB) and the recorded surface source of the eigenvalue stage (129 MB). They exceed GitHub limits and can be deposited separately on Zenodo on request.
- The `settings.xml` of each fixed-source run (about 27 MB each), because it embeds the weight windows. Weight windows are regenerated deterministically by `rev00/modelo_openmc.py` (`janelas_analiticas`) from the configuration.
- OpenMC `openmc.log` and `tallies.out` files.

## Environment

- Transport: OpenMC 0.15.3 in the Docker image `openmc/openmc@sha256:efe6796f94fd0c0341f8a419603f97d7d66bc8a02acdfb4bd14c589d2d51ca7b`, with ENDF/B-VII.1 cross sections (`03_OpenMC/AMBIENTE-FIXADO.md`).
- Surrogates and optimization: Python 3.10.12 with the versions in `05_Codigo_Rev00/analise_artigo/requirements_artigo.txt` (numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2, CatBoost 1.2.10, pymoo 0.6.2).

## Checking the files

From the repository root:

```bash
sha256sum -c SHA256SUMS.txt
grep -E '^[0-9a-f]{64}  ' 05_Codigo_Rev00/analise_artigo/CONGELAMENTO_2026-11-25.txt | sha256sum -c
```

In the second check, three lines for `plano-analise-congelado.md` fail by design. They record earlier versions of the plan, which later received documented deviations (Section 10 of the plan and the addenda of the hash record). The last hash of the plan in that record matches the current file.

## Reproducing

1. Learning curves and tests: `python aprender.py experimento --resultados ../03_OpenMC/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv --normalizacao Hstar --avaliacao validacao --saida saida_validacao` from `05_Codigo_Rev00/`. The prespecified test-set evaluation was run once, on 28 November 2026, and is recorded in `TESTE_RESERVADO_USADO.json`. Analyses added later on the same test set are post hoc (Deviation 2 of the plan) and are in `02_Entregas/3_Artigo_BJRS/analises_posthoc_2026-12-10/`.
2. Optimization: `analise_artigo/passo_nsga_e_validacao.sh`.
3. Transport: `rodar.py` (eigenvalue stage and campaign) and `confirmar.py` (verification runs) inside the OpenMC container. A full campaign took about 58 h on a 28-thread workstation.

Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before refitting. With single-thread BLAS, refits on a second machine reproduced all 372 Gaussian process and 372 CatBoost prespecified test RMSE values (maximum difference 4 × 10⁻¹⁶ in log10). With multithreaded BLAS, the Gaussian process hyperparameter optimizer can reach other local optima (validation RMSE within 0.005 in 166 of 180 cells, up to 0.07). CatBoost reproduces exactly in both cases.

The exploratory `comum.py` scripts and some shell scripts keep the absolute paths of the machines where they ran. Adjust them before running. The Windows launchers used during the campaign are not included.

## License

Code: MIT License (`LICENSE`). Data and documentation: Creative Commons Attribution 4.0 International (`LICENSE-DATA`).

## Citation

See `CITATION.cff`. The Zenodo DOI of each release is shown on its Zenodo record.
