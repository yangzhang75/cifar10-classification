# CIFAR-10: Member B (Logistic Regression + Linear SVM)

B 负责：
1. **Logistic Regression**（scikit-learn `LogisticRegression`，L-BFGS，multinomial）；
2. **Linear SVM**（scikit-learn `LinearSVC`，one-vs-rest）；
3. 两个模型的正则化参数 C 网格搜索、学习曲线、混淆矩阵；
4. 最终 test 评估脚本（封存、一次性）；
5. 报告 **§4 Experimental Setup** 和 §3 中 LR / SVM 的介绍（`report/Member_B_draft.md`）。

**当前状态**：搜索已完成，超参数已冻结（LR C=0.01，SVM C=0.1）。官方 test 集尚未打开（`outputs/final_test/` 不存在）。

## 遵守 A 的数据协议

- 数据与划分**全部来自 A**：`src/data.py` 与 A 的相同，`splits/indices.npz` 与 `cifar10_member_a/splits/indices.npz` 完全一致；`tests/test_protocol.py` 写死核对 train/val 索引的 SHA-256（`6331e6d2…` / `f7e66096…`）。B 不修改 A 的任何文件。
- 40,000 training 用于训练；10,000 validation 只用于选超参数；不把 validation 并入训练。
- 预处理全部**只在 training 上 fit**，再应用到 validation / test：像素 /255 → `StandardScaler` → `PCA(128)`（保留 91.65% 方差，3,072 → 128 维）。
- 搜索脚本**不读取 test_batch**。
- 预测文件格式与 A 相同：`sample_id,y_true,y_pred`，已登记在 `cifar10_member_d/configs/team_models.json`。

## 运行

```bash
# 在仓库根目录
pip install -r cifar10_member_b/requirements.txt
python cifar10_member_b/scripts/run_member_b.py      # 预处理 + LR/SVM 网格搜索 + 学习曲线 + 图，约 2 分钟（CPU）
```

第一次运行时 `src/data.py` 会自动下载 CIFAR-10 到 `cifar10_member_b/data/raw/` 并校验 MD5（`data/` 不提交）。

## 实验设计（`configs/protocol.json`）

| 模型 | 搜索的超参数 | 固定设置 |
|---|---|---|
| Logistic Regression | C ∈ {0.001, 0.01, 0.1, 1.0} | L-BFGS，L2，max_iter 300，seed 1234 |
| Linear SVM | C ∈ {0.001, 0.01, 0.1, 1.0} | `dual='auto'`，max_iter 300，seed 1234 |

选模型规则：validation accuracy 最高；平手比 macro-F1；再平手取较小的 C。

学习曲线：用选中的 C，在 training 的 20% / 40% / 80% / 100%（分层抽样）上训练，在同一个 validation 上评估。

## 输出（`run_member_b.py` 写入 `outputs/`，已提交）

- `lr_validation_search.csv`、`svm_validation_search.csv`：每个 C 的 validation accuracy / macro-F1 / 训练时间 / 是否收敛。
- `lr_selected.json`、`svm_selected.json`：冻结的选择（C、solver、PCA 维数、validation 结果、seed）。
- `lr_validation_predictions.csv`、`svm_validation_predictions.csv`（`sample_id,y_true,y_pred`）。
- `*_validation_confusion.npy`、`*_validation_classification_report.csv`。
- `learning_curves.csv`、`run_log.txt`。
- `figures/lr_confusion_matrix.png`、`figures/svm_confusion_matrix.png`、`figures/learning_curves.png`、`figures/model_comparison_bar.png`。

## 最终 test（只在全组冻结超参数后运行一次）

```bash
python cifar10_member_b/scripts/final_test_lr_svm.py --confirm-team-final-evaluation
```

脚本的保护：
- 没有 `--confirm-team-final-evaluation` 时拒绝运行；`outputs/final_test/` 已存在时拒绝再跑。
- 在 40,000 张 training 上按 `lr_selected.json` / `svm_selected.json` 重新 fit（StandardScaler + PCA128 + 模型，与搜索时完全一致）。
- **打开 test 之前**，先用重训的模型在 validation 上预测，确认 accuracy 等于选择时记录的值（LR 0.4011、SVM 0.3903）；对不上就报错退出，test 集保持不打开。
- 通过后才读取 test_batch。

输出 `outputs/final_test/`：`lr_test_predictions.csv`、`svm_test_predictions.csv`、`*_test_confusion.npy`、`*_test_classification_report.csv`、`summary.json`。整个过程约 1–2 分钟。**跑完立即提交 `cifar10_member_b/outputs/final_test/`**，然后 D 运行 `aggregate_results.py --include-test`。

## 测试

```bash
cd cifar10_member_b && python -m pytest tests -v
```

测试用 pytest 写成（不是 unittest），所以要用 `pytest` 运行，`python -m unittest` 会显示 0 tests。共 14 个测试，覆盖：split 哈希与 A 一致、train/val 无重叠、大小与 seed；StandardScaler 只在 training 上 fit；LR / SVM 网格搜索返回的字段和选中的 C 在网格内；SVM 没有 `predict_proba`；学习曲线的形状与分层抽样；预测 CSV 格式；混淆矩阵形状。

## 结果（validation，10,000 张；详见 `report/Member_B_draft.md`）

| 模型 | 选中的 C | Validation accuracy | Macro-F1 |
|---|---|---|---|
| Logistic Regression | 0.01 | **40.11%** | 0.397 |
| Linear SVM | 0.1 | **39.03%** | 0.376 |

- C 在 0.001–1.0 之间对结果几乎没有影响（LR 40.06–40.11%，SVM 39.02–39.03%），说明 PCA(128) 后模型的瓶颈是线性决策边界本身，而不是正则化强度。
- 学习曲线：LR 从 8,000 张的 37.54% 升到 40,000 张的 40.11%，SVM 从 37.08% 升到 39.03%，仍在缓慢上升。
- 与全组对比：kNN 41.68%，LR 40.11%，SVM 39.03%，MLP 60.22%，CNN 94.05%。三个线性 / 浅层方法都在 40% 左右，与非线性模型差距明显。
