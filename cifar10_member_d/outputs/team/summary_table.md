| model | member | notes | validation_accuracy | validation_macro_f1 | validation_n | validation_worst_class | test_accuracy | test_macro_f1 | test_n | test_worst_class |
|---|---|---|---|---|---|---|---|---|---|---|
| PCA + kNN | A | PCA 32, k=11, distance weights | 41.68% | 0.4138 | 10000 | cat (17.7%) | 42.48% | 0.4205 | 10000 | cat (18.5%) |
| Logistic regression | B | StandardScaler + PCA 128, C=0.01 | 40.11% | 0.3974 | 10000 | bird (26.5%) | 40.43% | 0.4001 | 10000 | bird (25.8%) |
| Linear SVM | B | StandardScaler + PCA 128, C=0.1 | 39.03% | 0.3759 | 10000 | bird (15.2%) | 39.44% | 0.3806 | 10000 | bird (16.9%) |
| MLP | C | 2048-1024-512, dropout 0.2, wd 5e-3, flip, 80 epochs | 61.41% | 0.6126 | 10000 | cat (43.1%) | 60.79% | 0.6068 | 10000 | cat (41.7%) |
| ResNet-18 (CNN) | D | selected by validation accuracy | 94.05% | 0.9403 | 10000 | cat (84.3%) | 93.24% | 0.9322 | 10000 | cat (82.7%) |
