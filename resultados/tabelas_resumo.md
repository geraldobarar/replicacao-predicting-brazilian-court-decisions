# Tabelas de resumo (geradas automaticamente)


## Cenário 1: nosso resultado contra o artigo (F1 macro / acurácia)

| Modelo | F1 nosso | F1 artigo | Acc nossa | Acc artigo |
|---|---|---|---|---|
| Classe majoritária | 0,249 ± 0,000 | - | 0,597 ± 0,000 | - |
| XGBoost | 0,725 ± 0,021 | 0,702 | 0,790 ± 0,013 | 0,770 |
| Regressão logística | 0,689 ± 0,015 | - | 0,748 ± 0,012 | - |
| Gaussian NB | 0,473 ± 0,012 | 0,477 | 0,540 ± 0,013 | 0,545 |
| Árvore de decisão | 0,619 ± 0,018 | 0,626 | 0,693 ± 0,015 | 0,720 |
| SVM (RBF) | 0,685 ± 0,016 | 0,684 | 0,760 ± 0,014 | 0,760 |
| Random Forest (prof. máx. 5, como no artigo) | 0,305 ± 0,010 | 0,295 | 0,615 ± 0,004 | 0,612 |
| Random Forest (sem limite de profundidade) | 0,648 ± 0,023 | - | 0,748 ± 0,013 | - |
| MLP (1 camada oculta) | 0,659 ± 0,021 | - | 0,738 ± 0,017 | - |
| BERT-Imbau (só no artigo) | - | 0,734 | - | 0,734 |

## Cenário 2: nosso resultado contra o artigo (F1 macro / acurácia)

| Modelo | F1 nosso | F1 artigo | Acc nossa | Acc artigo |
|---|---|---|---|---|
| Classe majoritária | 0,172 ± 0,000 | - | 0,347 ± 0,000 | - |
| Gaussian NB | 0,522 ± 0,024 | 0,546 | 0,523 ± 0,025 | 0,546 |
| Árvore de decisão | 0,625 ± 0,012 | 0,631 | 0,627 ± 0,013 | 0,632 |
| SVM (RBF) | 0,692 ± 0,015 | 0,697 | 0,693 ± 0,014 | 0,698 |
| Random Forest (prof. máx. 5, como no artigo) | 0,620 ± 0,013 | 0,606 | 0,637 ± 0,015 | 0,625 |
| Random Forest (sem limite de profundidade) | 0,706 ± 0,022 | - | 0,707 ± 0,022 | - |
| XGBoost | 0,723 ± 0,021 | 0,715 | 0,725 ± 0,022 | 0,716 |
| Regressão logística | 0,698 ± 0,011 | - | 0,700 ± 0,010 | - |
| MLP (1 camada oculta) | 0,665 ± 0,013 | - | 0,668 ± 0,013 | - |
| BERT-Imbau (só no artigo) | - | 0,628 | - | 0,628 |

## Cenário 3: nosso resultado contra o artigo (F1 macro / acurácia)

| Modelo | F1 nosso | F1 artigo | Acc nossa | Acc artigo |
|---|---|---|---|---|
| Classe majoritária | 0,374 ± 0,000 | - | 0,597 ± 0,000 | - |
| Gaussian NB | 0,612 ± 0,008 | 0,603 | 0,614 ± 0,009 | 0,606 |
| Árvore de decisão | 0,756 ± 0,011 | 0,750 | 0,766 ± 0,009 | 0,761 |
| SVM (RBF) | 0,817 ± 0,012 | 0,791 | 0,828 ± 0,011 | 0,805 |
| Random Forest (prof. máx. 5, como no artigo) | 0,514 ± 0,023 | 0,487 | 0,652 ± 0,011 | 0,642 |
| Random Forest (sem limite de profundidade) | 0,809 ± 0,014 | - | 0,823 ± 0,012 | - |
| XGBoost | 0,825 ± 0,007 | 0,802 | 0,835 ± 0,008 | 0,814 |
| Regressão logística | 0,817 ± 0,014 | - | 0,823 ± 0,013 | - |
| MLP (1 camada oculta) | 0,791 ± 0,020 | - | 0,801 ± 0,019 | - |
| BERT-Imbau (só no artigo) | - | 0,783 | - | 0,783 |

## Cenário 1: efeito do mascaramento (F1 macro)

| Modelo | original | mascarado | queda (pontos) |
|---|---|---|---|
| Classe majoritária | 0,249 | 0,249 | 0,0 |
| XGBoost | 0,725 | 0,670 | 5,5 |
| Regressão logística | 0,689 | 0,654 | 3,5 |
| Gaussian NB | 0,473 | 0,474 | -0,1 |
| Árvore de decisão | 0,619 | 0,583 | 3,6 |
| SVM (RBF) | 0,685 | 0,652 | 3,3 |
| Random Forest (prof, máx, 5, como no artigo) | 0,305 | 0,305 | -0,0 |
| Random Forest (sem limite de profundidade) | 0,648 | 0,609 | 3,9 |
| MLP (1 camada oculta) | 0,659 | 0,622 | 3,7 |

## Cenário 3: efeito do mascaramento (F1 macro)

| Modelo | original | mascarado | queda (pontos) |
|---|---|---|---|
| Classe majoritária | 0,374 | 0,374 | 0,0 |
| Gaussian NB | 0,612 | 0,613 | -0,1 |
| Árvore de decisão | 0,756 | 0,695 | 6,2 |
| SVM (RBF) | 0,817 | 0,786 | 3,1 |
| Random Forest (prof, máx, 5, como no artigo) | 0,514 | 0,500 | 1,5 |
| Random Forest (sem limite de profundidade) | 0,809 | 0,763 | 4,5 |
| XGBoost | 0,825 | 0,775 | 5,0 |
| Regressão logística | 0,817 | 0,780 | 3,7 |
| MLP (1 camada oculta) | 0,791 | 0,772 | 1,9 |

## Validação temporal (treino nos 80% mais antigos, teste nos 20% mais recentes)

|   cenario | versao    | modelo                                       |   n_treino |   n_teste | data_corte   |   f1_macro |   acuracia | hiperparametros                              |
|----------:|:----------|:---------------------------------------------|-----------:|----------:|:-------------|-----------:|-----------:|:---------------------------------------------|
|         1 | original  | Classe majoritária                           |       3234 |       809 | 2019-03-21   |     0.2502 |     0.6007 | {}                                           |
|         1 | original  | Gaussian NB                                  |       3234 |       809 | 2019-03-21   |     0.45   |     0.5093 | {}                                           |
|         1 | original  | Árvore de decisão                            |       3234 |       809 | 2019-03-21   |     0.6161 |     0.6885 | {"max_depth": null, "min_samples_split": 10} |
|         1 | original  | SVM (RBF)                                    |       3234 |       809 | 2019-03-21   |     0.699  |     0.7701 | {"C": 10, "gamma": 0.1}                      |
|         1 | original  | Random Forest (prof. máx. 5, como no artigo) |       3234 |       809 | 2019-03-21   |     0.3037 |     0.6193 | {"max_depth": 5}                             |
|         1 | original  | Random Forest (sem limite de profundidade)   |       3234 |       809 | 2019-03-21   |     0.6708 |     0.7713 | {"min_samples_leaf": 1}                      |
|         1 | original  | XGBoost                                      |       3234 |       809 | 2019-03-21   |     0.7231 |     0.7874 | {"learning_rate": 0.3, "max_depth": 3}       |
|         1 | original  | Regressão logística                          |       3234 |       809 | 2019-03-21   |     0.6987 |     0.7503 | {"C": 10, "class_weight": "balanced"}        |
|         1 | original  | MLP (1 camada oculta)                        |       3234 |       809 | 2019-03-21   |     0.6883 |     0.7577 | {"alpha": 0.0001}                            |
|         1 | mascarado | Classe majoritária                           |       3234 |       809 | 2019-03-21   |     0.2502 |     0.6007 | {}                                           |
|         1 | mascarado | Gaussian NB                                  |       3234 |       809 | 2019-03-21   |     0.45   |     0.5093 | {}                                           |
|         1 | mascarado | Árvore de decisão                            |       3234 |       809 | 2019-03-21   |     0.5859 |     0.6601 | {"max_depth": null, "min_samples_split": 10} |
|         1 | mascarado | SVM (RBF)                                    |       3234 |       809 | 2019-03-21   |     0.6652 |     0.7466 | {"C": 10, "gamma": 0.1}                      |
|         1 | mascarado | Random Forest (prof. máx. 5, como no artigo) |       3234 |       809 | 2019-03-21   |     0.3017 |     0.6193 | {"max_depth": 5}                             |
|         1 | mascarado | Random Forest (sem limite de profundidade)   |       3234 |       809 | 2019-03-21   |     0.6286 |     0.7491 | {"min_samples_leaf": 1}                      |
|         1 | mascarado | XGBoost                                      |       3234 |       809 | 2019-03-21   |     0.6596 |     0.7441 | {"learning_rate": 0.3, "max_depth": 3}       |
|         1 | mascarado | Regressão logística                          |       3234 |       809 | 2019-03-21   |     0.6517 |     0.7108 | {"C": 10, "class_weight": "balanced"}        |
|         1 | mascarado | MLP (1 camada oculta)                        |       3234 |       809 | 2019-03-21   |     0.6519 |     0.7379 | {"alpha": 0.0001}                            |
|         3 | original  | Classe majoritária                           |       3234 |       809 | 2019-03-21   |     0.3753 |     0.6007 | {}                                           |
|         3 | original  | Gaussian NB                                  |       3234 |       809 | 2019-03-21   |     0.5771 |     0.5773 | {}                                           |
|         3 | original  | Árvore de decisão                            |       3234 |       809 | 2019-03-21   |     0.734  |     0.7454 | {"max_depth": null, "min_samples_split": 10} |
|         3 | original  | SVM (RBF)                                    |       3234 |       809 | 2019-03-21   |     0.797  |     0.8072 | {"C": 10, "gamma": 0.1}                      |
|         3 | original  | Random Forest (prof. máx. 5, como no artigo) |       3234 |       809 | 2019-03-21   |     0.5314 |     0.665  | {"max_depth": 5}                             |
|         3 | original  | Random Forest (sem limite de profundidade)   |       3234 |       809 | 2019-03-21   |     0.8194 |     0.8319 | {"min_samples_leaf": 1}                      |
|         3 | original  | XGBoost                                      |       3234 |       809 | 2019-03-21   |     0.8191 |     0.8294 | {"learning_rate": 0.1, "max_depth": 6}       |
|         3 | original  | Regressão logística                          |       3234 |       809 | 2019-03-21   |     0.8071 |     0.8133 | {"C": 10, "class_weight": "balanced"}        |
|         3 | original  | MLP (1 camada oculta)                        |       3234 |       809 | 2019-03-21   |     0.7943 |     0.801  | {"alpha": 0.01}                              |
|         3 | mascarado | Classe majoritária                           |       3234 |       809 | 2019-03-21   |     0.3753 |     0.6007 | {}                                           |
|         3 | mascarado | Gaussian NB                                  |       3234 |       809 | 2019-03-21   |     0.5771 |     0.5773 | {}                                           |
|         3 | mascarado | Árvore de decisão                            |       3234 |       809 | 2019-03-21   |     0.7014 |     0.7132 | {"max_depth": null, "min_samples_split": 10} |
|         3 | mascarado | SVM (RBF)                                    |       3234 |       809 | 2019-03-21   |     0.7576 |     0.7689 | {"C": 10, "gamma": 0.1}                      |
|         3 | mascarado | Random Forest (prof. máx. 5, como no artigo) |       3234 |       809 | 2019-03-21   |     0.5227 |     0.6601 | {"max_depth": 5}                             |
|         3 | mascarado | Random Forest (sem limite de profundidade)   |       3234 |       809 | 2019-03-21   |     0.7866 |     0.801  | {"min_samples_leaf": 1}                      |
|         3 | mascarado | XGBoost                                      |       3234 |       809 | 2019-03-21   |     0.7676 |     0.7812 | {"learning_rate": 0.1, "max_depth": 6}       |
|         3 | mascarado | Regressão logística                          |       3234 |       809 | 2019-03-21   |     0.765  |     0.7726 | {"C": 10, "class_weight": "balanced"}        |
|         3 | mascarado | MLP (1 camada oculta)                        |       3234 |       809 | 2019-03-21   |     0.7755 |     0.7862 | {"alpha": 0.01}                              |

## Curva de aprendizado

| modelo                                     |   fracao_treino |   n_treino |   f1_macro_media |   f1_macro_dp |
|:-------------------------------------------|----------------:|-----------:|-----------------:|--------------:|
| Regressão logística                        |            0.05 |        161 |           0.5122 |        0.0261 |
| Regressão logística                        |            0.1  |        323 |           0.5564 |        0.0345 |
| Regressão logística                        |            0.2  |        647 |           0.6133 |        0.0132 |
| Regressão logística                        |            0.4  |       1294 |           0.6465 |        0.0148 |
| Regressão logística                        |            0.6  |       1941 |           0.6682 |        0.0109 |
| Regressão logística                        |            0.8  |       2588 |           0.6809 |        0.0084 |
| Regressão logística                        |            1    |       3235 |           0.6893 |        0.0155 |
| SVM (RBF)                                  |            0.05 |        161 |           0.4795 |        0.0292 |
| SVM (RBF)                                  |            0.1  |        323 |           0.5294 |        0.0331 |
| SVM (RBF)                                  |            0.2  |        647 |           0.5848 |        0.0179 |
| SVM (RBF)                                  |            0.4  |       1294 |           0.6262 |        0.0175 |
| SVM (RBF)                                  |            0.6  |       1941 |           0.652  |        0.0153 |
| SVM (RBF)                                  |            0.8  |       2588 |           0.6715 |        0.0089 |
| SVM (RBF)                                  |            1    |       3235 |           0.6853 |        0.0164 |
| Random Forest (sem limite de profundidade) |            0.05 |        161 |           0.3814 |        0.0384 |
| Random Forest (sem limite de profundidade) |            0.1  |        323 |           0.4641 |        0.0547 |
| Random Forest (sem limite de profundidade) |            0.2  |        647 |           0.5231 |        0.0224 |
| Random Forest (sem limite de profundidade) |            0.4  |       1294 |           0.5926 |        0.0286 |
| Random Forest (sem limite de profundidade) |            0.6  |       1941 |           0.6233 |        0.0233 |
| Random Forest (sem limite de profundidade) |            0.8  |       2588 |           0.6322 |        0.0201 |
| Random Forest (sem limite de profundidade) |            1    |       3235 |           0.6479 |        0.0229 |

## Pré-processamento (regressão logística, cenário 1)

| pre_processamento               |   vocabulario |   f1_macro_media |   f1_macro_dp |   acuracia_media |
|:--------------------------------|--------------:|-----------------:|--------------:|-----------------:|
| Porter (inglês, como no artigo) |         13258 |           0.6844 |        0.0147 |           0.7576 |
| RSLP (português)                |         10783 |           0.6777 |        0.0048 |           0.7522 |
| sem stemmer                     |         14030 |           0.687  |        0.0107 |           0.7584 |

## Expressões que antecipam o resultado

| expressao                                 |   documentos |   pct_base |   pct_nao_provido |   pct_parcial |   pct_provido |
|:------------------------------------------|-------------:|-----------:|------------------:|--------------:|--------------:|
| sentença mantida / manutenção da sentença |          376 |        9.3 |              90.7 |           6.1 |           3.2 |
| sentença reformada / reforma da sentença  |          257 |        6.4 |              12.5 |          33.9 |          53.7 |
| não provido / desprovido / improvido      |          263 |        6.5 |              70.7 |          16   |          13.3 |
| provido (qualquer forma)                  |          304 |        7.5 |              38.2 |          37.5 |          24.3 |
| parcialmente provido / parcial provimento |          102 |        2.5 |              22.5 |          71.6 |           5.9 |
| recurso conhecido                         |          327 |        8.1 |              60.2 |          24.8 |          15   |
| merece / não merece reforma               |           23 |        0.6 |              47.8 |          34.8 |          17.4 |
| qualquer expressão da lista               |         1629 |       40.3 |              55.2 |          22   |          22.7 |

## Termos de maior peso (regressão logística)


**original, classe não provido:** mantida, manutencao, nao, recursai, improvido, oficio, garantia, 1022, protelatorio, saud, impossibilidad, 1026, interno, limitada, juntada

**original, classe parcialmente provido:** parcialment, parcial, reduzido, patamar, dosimetria, periodicidad, culpabilidad, valoracao, abstencao, ncodigo, 00, parte, apena, minoracao, limitacao

**original, classe provido:** reformada, inversao, reforma, provido, anulada, extincao, modificada, retorno, autorai, embargo, fundef, deixou, declaracao, orgao, favor

**mascarado, classe não provido:** mantida, nao, recursai, oficio, garantia, 1022, interno, juntada, protelatorio, limitada, saud, 1026, devidament, estabelecida, alegacao

**mascarado, classe parcialmente provido:** parcialment, parcial, reduzido, dosimetria, patamar, culpabilidad, abstencao, valoracao, ncodigo, periodicidad, 00, apena, parte, reducao, minoracao

**mascarado, classe provido:** inversao, retorno, extincao, autorai, apelo, modificada, prosseguimento, deixou, 500, indeferiu, fundef, surpresa, declaracao, aberto, embargo
