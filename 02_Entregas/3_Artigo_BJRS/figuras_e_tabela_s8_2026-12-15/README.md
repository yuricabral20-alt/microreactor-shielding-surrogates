# Article figures and Table S8

| File | Produces |
|---|---|
| `fig_pareadas_teste.py`, `fig_pareadas_teste_dados.csv` | Fig. 2, paired differences in test RMSE (`fig2_paired_differences_test.png`) |
| `fig_pareto_3paineis.py`, `classificacao_oficial_18_2026-12-07.csv` | Fig. 3, Pareto fronts and transport verification (`fig3_pareto_verification.png`) |
| `figS3_hipervolume.py` | Fig. S3, hypervolume by generation, from `../analises_posthoc_2026-12-10/saida/hv_geracoes.csv` |
| `figS4_convergencia.py` | Fig. S4, running H*(10) estimates, from `../analises_professor_2026-12-10/convergencia_18_hstar/` |
| `tab_s8_18_projetos.py` | Table S8, one row per verified design, from `05_Codigo_Rev00/analise_artigo/confirmacoes_18.csv` and `03_OpenMC/trabalho/rev00/confirmacao/hstar10_confirmacao.csv` (`python tab_s8_18_projetos.py <repository root> <output.json>`) |
| `comum.py` | Shared plotting style |

`classificacao_oficial_18_2026-12-07.csv` keeps the classes of the prespecified rule (Section 7 of the plan), in which designs 1009 and 1016 are "ambiguo". The article counts them as not confirmed (Deviation 3 of the plan, Section 2.6 of the article). Fig. 3 draws them with a separate marker labeled "Not confirmed, within 2σMC at one location".

Some scripts keep absolute input and output paths of the machine where they ran. Edit them at the top of each file before running.
