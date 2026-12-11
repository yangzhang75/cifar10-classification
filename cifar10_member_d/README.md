# CIFAR-10: Member D (ResNet-18 CNN + data augmentation + team results)

D 负责：
1. **CNN**：ResNet-18（CIFAR 版 3×3 stem、无 max-pool，从零训练，约 11.2M 参数）；
2. **数据增强对比**：同一组超参数下比较 5 种增强，并对"无增强"和"crop+flip"分别做学习率 × weight decay 搜索；
3. **最终 test 评估脚本**（封存、一次性）；
4. **全组汇总**：总表、柱状图、"不同模型是否错在同样样本上"的错误重叠分析。

**当前状态**：15 个 run 已在 Colab（Tesla T4）跑完，结果已提交在 `outputs/`。选中的模型是 crop+flip+Cutout、lr 0.1、wd 5e-4，validation accuracy 为 94.05%。`outputs/team/` 是全组 5 个模型（A、B、C、D）的 validation 汇总。一次性 test 评估已于 2026-12-10 在 Colab 完成：test accuracy 93.24%，macro-F1 0.9322（`outputs/final_test/`，`cnn_selected.json` 中 `test_evaluated: true`）。全组 5 个模型的 test 预测都已提交，`aggregate_results.py --include-test --strict` 已通过，`outputs/team/` 现在同时包含 validation 和 test 的汇总（test accuracy：kNN 42.48%，LR 40.43%，SVM 39.44%，MLP 60.79%，CNN 93.24%）。

## 遵守 A 的数据协议

- 数据与划分**全部来自 A**：`d_cnn/a_bridge.py` 导入 `cifar10_member_a/src/data.py` 的 `load_split`，读取 A 的 `splits/indices.npz`，并把 A 的 train/val 索引 SHA-256 写死核对（被重新划分就报错）。D 不修改 A 的任何文件。
- 40,000 training 用于训练；10,000 validation 只用于选超参数；不把 validation 并入训练（与 A 一致）。
- 归一化用 A 在 training 上算的 RGB mean/std（`cifar10_member_a/outputs/eda_stats.json`）。
- 随机增强只作用于训练 batch；validation/test 只做归一化。
- 搜索脚本和默认的汇总都**不读取 test_batch**；只有 final test 之后用 `--include-test` 汇总时，才读取 test 图片来画"所有模型都分错的 test 图片"示例图。`final_test_cnn.py` 需要 `--confirm-team-final-evaluation`；只要 `outputs/final_test/`、Drive 上的 `$RUNS/final_test/` 任一存在，或 `cnn_selected.json` 标记了 `test_evaluated: true`，就拒绝再跑（Colab 重置后也锁着）；搜索没跑完时默认拒绝；打开 test 前先校验 checkpoint 哈希并写下 `evaluation_started.json`。
- 预测文件格式与 A 相同：`sample_id,y_true,y_pred`。validation 的 sample_id 是官方 training 行号（0–49,999 的子集）；test 的是官方 test 行号 0–9,999。汇总脚本按 sample_id 合并，不依赖行序，并检查：ID 集合、无重复、全是整数、各模型 `y_true` 一致；validation 的 `y_true` 与 CIFAR-10 真实标签一致（本地有数据压缩包时）；test 每类正好 1,000 张。

## 在 Colab 上跑

打开 `notebooks/member_d_colab.ipynb`（GPU 选 T4），按顺序运行。要点：

```bash
# 在仓库根目录（本地运行时先 pip install -r cifar10_member_d/requirements.txt；Colab 不需要安装）
python cifar10_member_a/scripts/prepare_data.py                       # 下载并校验数据、核对划分
python cifar10_member_d/scripts/run_cnn_search.py --smoke             # 1 epoch / 512 张，测试流程
python cifar10_member_d/scripts/run_cnn_search.py --list --runs-dir $RUNS
python cifar10_member_d/scripts/run_cnn_search.py --runs-dir $RUNS    # 全部 15 个配置
python cifar10_member_d/scripts/summarize_cnn.py --runs-dir $RUNS     # 选模型 + 表格 + 图
python cifar10_member_d/scripts/aggregate_results.py                  # 全组 validation 汇总
```

`$RUNS` 建议放在 Google Drive（如 `/content/drive/MyDrive/cs178_cifar10/cnn_runs`）。每个 epoch 存一次 checkpoint，断线后重跑同一命令即可续跑；已完成的配置自动跳过；Drive 上没同步完的损坏 checkpoint 会被移开并从头重跑该配置。`--max-runs N` 可以分几次跑完。没有 GPU 时搜索脚本会拒绝开始（防止 Colab GPU 额度用完后悄悄用 CPU 跑），确实要用 CPU 请加 `--device cpu`。

### 实验设计（`configs/cnn_search.json`）

公共设置：SGD（momentum 0.9，Nesterov），batch 128，1 epoch 线性 warm-up 后 cosine 衰减到 0，30 epochs，AMP 混合精度，seed 0。最终模型取**最后一个 epoch** 的权重（固定训练预算，不在 validation 上挑 epoch）。

| 阶段 | 变化的量 | 目的 |
|---|---|---|
| `aug_ablation` | augment ∈ {none, flip, crop, crop_flip, crop_flip_cutout}；lr 0.1，wd 5e-4 | 控制变量的增强对比 |
| `hparam` | augment ∈ {none, crop_flip} × lr ∈ {0.05, 0.1, 0.2} × wd ∈ {5e-4, 1e-3} | 有/无增强各自调参，避免"无增强只是没调好"的质疑 |

两个阶段共有 2 个配置相同，只训练一次，所以共 15 个 run。在 T4 上每个 run 预计约 10 分钟（实际时间记录在 `metrics.json` 的 `train_seconds`，报告里请用实测值）。

选模型规则与 A 一致：validation accuracy 最高；平手比 macro-F1；再平手取计划中靠前的。

增强定义（`d_cnn/data.py`）：flip = 水平翻转 p=0.5；crop = 四周补 4 像素 0 后随机裁 32×32；cutout = 每张图随机一个 16×16 方块置为训练均值色（DeVries & Taylor, 2017）。

### 输出（`summarize_cnn.py` 写入 `cifar10_member_d/outputs/`，请提交）

- `cnn_validation_search.csv`：所有完成的 run 及其 validation accuracy / macro-F1 / 干净训练集 accuracy / 泛化差距 / 训练时间。
- `cnn_selected.json`：冻结的选择（run_id、配置、checkpoint SHA-256、划分哈希、`test_evaluated`；final test 之后为 `true`）。
- `cnn_validation_predictions.csv`、`cnn_validation_confusion.npy`、`cnn_validation_classification_report.csv`、`cnn_selected_history.csv`。
- `cnn_augmentation_comparison.csv`：每种增强的控制变量结果和调参后最佳结果。
- `figures/cnn_augmentation_comparison.png`（训练 vs validation accuracy，看过拟合差距）、`figures/cnn_augmentation_curves.png`（无增强 vs crop+flip 的 loss / accuracy 曲线）。

checkpoint（`*.pt`）留在 Drive 的 `$RUNS` 中，不提交到 git；final test 需要它，且会核对哈希。

## 全组汇总（Experimental Results + Insights）

`configs/team_models.json` 登记每个最终模型的预测文件路径（相对仓库根目录）。A、B 已登记，C 交付后把路径填进去即可；缺文件的模型会被跳过并提示（`--strict` 则报错）。

```bash
python cifar10_member_d/scripts/aggregate_results.py                 # 只用 validation
python cifar10_member_d/scripts/aggregate_results.py --include-test  # 全组 final test 之后
```

输出到 `cifar10_member_d/outputs/team/`：

| 文件 | 内容 |
|---|---|
| `summary_table.{csv,md,tex}` | 每个模型的 accuracy、macro-F1、最差类别（validation，及 test） |
| `figures/accuracy_by_model.png` | 柱状图（有 test 时 validation/test 并排） |
| `<split>_per_class_recall.csv` | 每类 recall |
| `<split>_error_overlap_pairs.csv` | 两两比较：双方都错的数量、错误 Jaccard、P(B 错 \| A 错)、独立假设下的期望重叠及 lift、错误相关系数 φ、都错时是否错成同一类、预测一致率 |
| `<split>_error_containment.csv` | 课程要求的问题："较准的模型的错误有多少也是另一个模型的错误？"每对模型一行 |
| `<split>_error_overlap_summary.json` | 每张图被几个模型分错的分布、所有模型都错的数量（按类别）、oracle accuracy（至少一个模型对）、多数投票 accuracy（≥3 个模型时）、每个模型独有的错误数 |
| `figures/<split>_error_jaccard.png`、`figures/<split>_p_col_wrong_given_row_wrong.png`、`figures/<split>_number_of_models_wrong.png` | 对应热力图 / 柱状图 |
| `<split>_all_models_wrong.csv`、`figures/<split>_all_models_wrong_examples.png` | 所有模型都分错的图片及示例（validation；`--include-test` 时也有 test） |

解读提示：错误率高的模型之间 Jaccard 天然会大。所以要同时看 `overlap_lift_vs_independent`（实际"都错"数 / 独立时的期望数，>1 说明错误集中在同一批难样本上）和 `p_b_wrong_given_a_wrong`。

## 最终 test（只在全组冻结超参数后运行一次）

```bash
python cifar10_member_d/scripts/final_test_cnn.py --runs-dir $RUNS --confirm-team-final-evaluation
```

输出 `outputs/final_test/`：`cnn_test_predictions.csv`、`cnn_test_confusion.npy`、`metrics.json`、`evaluation_started.json`，同时备份到 Drive 的 `$RUNS/final_test/`，并把 `cnn_selected.json` 改为 `test_evaluated: true`。**跑完立即提交 `cifar10_member_d/outputs/`。**之后 `summarize_cnn.py` 会拒绝运行（选择已冻结）。A 的 kNN 测试用 A 的 `cifar10_member_a/scripts/final_test_knn.py`（需要与 A 相同的 scikit-learn 1.8 来加载 joblib）。

## 测试

```bash
cd cifar10_member_d && python -m unittest discover -s tests -v
```

覆盖增强的正确性与可复现性、模型结构、搜索计划去重、学习率曲线、端到端小规模训练（合成图片 + 真实 ID）、断点续跑与不间断结果一致、DEBUG run 不可被选中、选择规则与平手规则、final test 的各道保护（无 flag、重复运行、Colab 重置后在 Drive 上的记录、选择已标记为已评估、搜索未完成、checkpoint 哈希不符时都不会打开 test）、只跑完部分配置时汇总不崩溃、损坏 checkpoint 自动重跑、无 GPU 时拒绝开始、汇总脚本的统计量与各种错误文件的拒绝（错位、重复、非整数、标签与真实标签不符、test 类别数不对）。下载了 CIFAR-10 时还会额外核对 D 的张量与 A 的 PyTorch adapter 逐像素一致。

## 把 Colab 的结果放回仓库

Colab 的 `/content` 会被清空，所以 notebook 把 `outputs/` 打包到 Drive（`member_d_outputs_validation.zip`，final test 后是 `member_d_outputs_final.zip`）。在本地仓库运行：

```bash
cd cifar10_member_d && unzip -o ~/Downloads/member_d_outputs_validation.zip && cd ..
git add cifar10_member_d/outputs && git commit -m "Member D: CNN search results" && git push
```

## 当前状态

- CNN 搜索（15/15 个 run）和全组 validation 汇总（A、B、C、D 共 5 个模型）都已完成并提交，见开头的"当前状态"。
- D 交叉检查时发现的两个 B 的问题已由 B 在提交 `e83f9ba` 中修好：`final_test_lr_svm.py` 补上了与 `run_member_b.py` 相同的 PCA(128) 步骤；`outputs/lr_selected.json` 的 solver 记录改为实际使用的 `lbfgs`。
- 一次性 test 评估已全部完成（2026-12-10/11）：各成员运行了自己的 `final_test_*.py`，`aggregate_results.py --include-test --strict` 通过，test 数字已填进报告草稿。实验部分没有剩余工作；剩下的是全组合稿。
