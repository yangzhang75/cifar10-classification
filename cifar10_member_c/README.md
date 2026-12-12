# CIFAR-10: Member C (MLP + regularisation study)

C 负责：
1. **MLP（全连接网络）**：把 32×32×3 图片展平成 3,072 维向量，经过若干 Linear → ReLU（→ Dropout）层输出 10 类；
2. **超参数搜索**：网络结构（深度 / 宽度）× 学习率，再对选中的结构做 weight decay × dropout 搜索；
3. **正则化分析**：weight decay、dropout 对训练 / validation 准确率和过拟合差距的影响（报告附录图）；
4. **数据增强对 MLP 是否有用**：与 D 的 CNN 增强结果对照；
5. 报告 **§3 Classifiers**（全组四类方法的简介、超参数范围、软件）。

**当前状态**：见本文件末尾“结果”一节和 `outputs/mlp_selected.json`。官方 test 集尚未打开（`test_evaluated: false`）。

## 与 A、D 的衔接

- **数据与划分全部来自 A**：`c_mlp/bridge.py` 通过 D 的 `d_cnn/a_bridge.py` 调用 A 的 `load_split`，读取 `cifar10_member_a/splits/indices.npz`，并核对写死的 train/val 索引 SHA-256。C 不重新划分，也不修改 A、D 的任何代码。
- **预处理与 D 一致**：复用 D 的 `BatchTransform`（像素 /255 后用 A 在 40k training 上算的 RGB mean/std 标准化；随机增强只作用于训练 batch）。
- **训练流程与 D 对齐**：SGD（Nesterov momentum 0.9）、batch 128、1 epoch 线性 warm-up + cosine 衰减到 0、固定 epoch 数、取最后一个 epoch 的权重（不在 validation 上挑 epoch）。
- **选模型规则与 A、D 相同**：validation accuracy 最高；平手比 macro-F1；再平手取计划中靠前的。
- **预测文件格式相同**：`sample_id,y_true,y_pred`，已登记到 `cifar10_member_d/configs/team_models.json`，D 的 `aggregate_results.py` 会自动把 MLP 加进总表和错误重叠分析。

## 运行

本地（Mac 自动用 Apple GPU `mps`，NVIDIA 用 `cuda`，否则 CPU）：

```bash
# 在仓库根目录
python -m venv .venv && .venv/bin/pip install -r cifar10_member_c/requirements.txt
.venv/bin/python cifar10_member_a/scripts/prepare_data.py               # 下载并校验数据（A 的脚本）
.venv/bin/python cifar10_member_c/scripts/run_mlp_search.py --smoke     # 2 epoch / 512 张，测试流程
.venv/bin/python cifar10_member_c/scripts/run_mlp_search.py --list      # 查看计划与完成情况
.venv/bin/python cifar10_member_c/scripts/run_mlp_search.py             # 跑所有已有 base 的阶段
.venv/bin/python cifar10_member_c/scripts/summarize_mlp.py              # 选模型 + 表格 + 图
.venv/bin/python cifar10_member_d/scripts/aggregate_results.py          # 全组 validation 汇总（D 的脚本）
```

已完成的 run 会自动跳过。`runs/`（权重）不提交；final test 需要它，并会核对哈希。

## 实验设计（`configs/mlp_search.json`）

公共设置：SGD（momentum 0.9，Nesterov），batch 128，40 epochs，1 epoch warm-up 后 cosine 衰减，seed 0，交叉熵损失。

| 阶段 | 变化的量 | 其他设置 | 目的 |
|---|---|---|---|
| `architecture` | hidden ∈ {[512], [2048], [1024, 512], [2048, 1024, 512]} × lr ∈ {0.005, 0.01, 0.05, 0.1} | wd 5e-4，dropout 0，无增强 | 深度 / 宽度和学习率 |
| `regularization` | weight decay ∈ {0, 1e-4, 5e-4, 1e-3, 5e-3} × dropout ∈ {0, 0.2, 0.5} | 第 1 阶段选出的结构和 lr | 正则化强度与过拟合 |
| `augmentation` | augment ∈ {none, flip, crop_flip} | 前两阶段最好的配置 | 增强对 MLP 是否有用 |
| `epochs` | epochs ∈ {40, 60, 80} | 前三阶段最好的配置 | 选中配置到第 40 epoch 时 validation 还在上升，检查更长的训练（在打开 test 之前加入） |

第 2、3 阶段的 `base` 在前一阶段跑完后才填入（`--list` 会显示 `[wait]`），填入的值即前一阶段 validation accuracy 最高的配置。所有阶段只看 validation，不碰 test。

## 输出（`summarize_mlp.py` 写入 `outputs/`，请提交）

- `mlp_validation_search.csv`：所有完成的 run 及其 validation accuracy / macro-F1 / 干净训练集 accuracy / 泛化差距 / 训练时间。
- `mlp_selected.json`：冻结的选择（run_id、配置、checkpoint SHA-256、划分哈希、`test_evaluated: false`）。
- `mlp_validation_predictions.csv`、`mlp_validation_confusion.npy`、`mlp_validation_classification_report.csv`、`mlp_selected_history.csv`。
- `figures/mlp_architecture_lr.png`、`figures/mlp_regularization.png`、`figures/mlp_training_curves.png`、`figures/mlp_validation_confusion.png`。
- `figures/mlp_hidden_units.png`：选中模型第一隐藏层中权重范数最大的 48 个单元，把每个单元的 3,072 个输入权重画成 32×32 彩色图（`scripts/plot_hidden_units.py`，只读 checkpoint，不碰 test）。
- `figures/team_validation_confusions.png`：全组 5 个模型的 validation 混淆矩阵并排画在同一色标上（`scripts/plot_team_confusions.py`，只读各成员已提交的 `*_validation_confusion.npy`）。
- `figures/team_test_confusions.png`：同一张图的 test 版本（`scripts/plot_team_confusions.py --split test`，读各成员 `outputs/final_test/` 里的 test 混淆矩阵，全组 final test 之后生成）。

## 最终 test（只在全组冻结超参数后运行一次）

```bash
.venv/bin/python cifar10_member_c/scripts/final_test_mlp.py --confirm-team-final-evaluation
```

与 D 的脚本有相同的保护：没有 flag、已经跑过、搜索未完成、checkpoint 哈希不符时都拒绝打开 test。输出 `outputs/final_test/`，之后 `summarize_mlp.py` 拒绝再运行。

## 测试

```bash
cd cifar10_member_c && ../.venv/bin/python -m unittest discover -s tests -v
```

覆盖模型结构与参数量、run ID、搜索计划展开与去重、选模型平手规则、端到端小规模训练（合成图片 + 真实 team ID，CPU 与 Apple GPU）、CPU 可复现性、DEBUG run 不可被选中、final test 的保护。

## 结果（validation，10,000 张；详见 `report/Member_C_draft.md`）

选中的模型：**2048–1024–512，dropout 0.2，weight decay 5e-3，lr 0.05，水平翻转增强，80 epochs**，validation accuracy **61.41%**，macro-F1 0.613（890 万参数，Apple M4 GPU 上训练约 6 分钟）。34 个配置全部跑完，其中 2 个发散。

| 阶段 | 结论 |
|---|---|
| 结构 × lr | 越深越宽越好：1 层最好 55.95%，2 层 56.44%，3 层 58.10%。lr 0.1 时两个单隐层网络发散。所有配置训练集准确率都在 97–100%，说明主要问题是过拟合 |
| 正则化 | 无正则 56.80%，wd 5e-3 加 dropout 0.2 时 58.85%；dropout 0.5 在 40 epoch 内欠拟合（训练集只有 59–72%） |
| 数据增强 | 水平翻转 +1.37 → 60.22%；random crop 反而 −5.5 → 53.31%。MLP 没有平移不变性，正好和 CNN 的结果相反 |
| 训练轮数 | 40 → 60 → 80 epochs：60.22% → 60.94% → 61.41%，提升在变小但还没停 |

全组汇总（D 的 `aggregate_results.py`）已加入 MLP：kNN 41.68%，LR 40.11%，SVM 39.03%，**MLP 61.41%**，CNN 94.05%。CNN 的错误中有 76.1% 也是 MLP 的错误；5 个模型都分错的图片有 344 张。
