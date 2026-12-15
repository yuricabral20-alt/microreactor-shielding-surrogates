# Post hoc analyses (Deviation 2 of the analysis plan)

Analyses added after the prespecified test evaluation, at the written request of the supervisor (Section 10 of `05_Codigo_Rev00/analise_artigo/plano-analise-congelado.md`, Deviation 2). They reuse the prespecified sequences, seeds, representations and hyperparameters and are reported in the article as post hoc, without multiplicity adjustment (Table S4 and Tables S7 and S9 of the supplementary material).

| Script | Analysis | Main outputs in `saida/` |
|---|---|---|
| `replay_teste.py` | Refit of the prespecified models and test predictions (reproducibility check) | `pred_teste_gp*.csv`, `pred_teste_cb.csv` |
| `conf_gp_n183.py`, `conf_gp_controle.py` | GP refit with single-thread BLAS | `log_gp_n183_1thr.txt`, `pred_teste_gp_n183_1thr.csv` |
| `analise_teste_caso.py`, `filtros_teste.py` | Paired case bootstrap on the 68 test cases, RSD and layer-order filters | `ph_*_comparacoes.csv`, `todos_filtros.csv`, `gp_filtros.csv` |
| `variantes_posthoc.py`, `analise_variantes.py` | Volumes, placebo masses, reduced controls, ablation, ridge regression, Tweedie loss | `ph_*.csv` |
| `analise_tweedie.py` | CatBoost with Tweedie loss (log link, variance power 1.5) against the prespecified loss | `ph_tw_comparacoes.csv` |
| `item28_unilateral.py` | One-sided coverage of the GP upper bound on test | `gp_item28_*.csv` |
| `item29.py` | Distance of test and verified designs to the training set | `item29_distancia.csv` |
| `item30.py` | CatBoost predictions for the 18 verified designs | `item30_catboost_18.csv` |
| `shap_catboost.py` | CatBoost SHAP values (native `get_feature_importance(type="ShapValues")`) | `log_shap.txt` |
| `hipervolume_geracoes.py` | NSGA-II hypervolume by generation (Fig. S3) | `hv_geracoes.csv` |
| `descritivas.py` | Descriptive statistics of labels and RSD | `log_*.txt` |
| `cadeia.sh`, `cadeia2.sh` | Order in which the scripts were run | `log_cadeia.txt`, `cadeia_fim.txt` |

## Running

The scripts ran on a Linux machine where `~/an/cod` pointed to `05_Codigo_Rev00` and `~/an/openmc` to `03_OpenMC` of this repository. Create the same links, or edit the paths at the top of each script. `item30.py` reads the verification table from an absolute path of that machine. The same data are in `03_OpenMC/trabalho/rev00/confirmacao/` and `05_Codigo_Rev00/analise_artigo/confirmacoes_18.csv`.

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` before running (as in `cadeia2.sh`). With single-thread BLAS, the refits reproduced all 372 GP and 372 CatBoost prespecified test RMSE values (maximum difference 4 × 10⁻¹⁶ in log10). With multithreaded BLAS, the GP hyperparameter optimizer can reach other local optima (`pred_teste_gp_multithread_original.csv`).
