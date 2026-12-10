# CIFAR-10: Member A handoff

这份代码负责 A 的任务：统一数据加载/划分、训练集 EDA、PCA + kNN 验证实验，以及英文 Data Description。它不替代 B 的全组评估脚本，也不包含 C/D 的模型结果。

## 先共享给全组的约定

- 数据：官方 CIFAR-10 Python archive；校验 MD5 后才读取。
- 官方 50,000 张训练图片，以原始 `data_batch_1` 到 `data_batch_5` 顺序编号，ID 为 0–49,999。
- 随机种子 **1234**；分层划分为 **40,000 training / 10,000 validation**。
- `splits/indices.npz` 是全组唯一划分依据。不要各自在自己的 notebook 再划一次。
- `splits/manifest.json` 记录索引 SHA-256、顺序、每类样本数和随机种子。与队友比较哈希可检查是否用了同一划分。
- 官方另外 **10,000 test** 保持封存。这里所有结果、错误样例和调参指标均来自 validation，不是 test。
- PCA、scaler、RGB mean/std 等任何数据驱动预处理都只在 training 拟合。C/D 仍用原始图片，不使用 A 的 PCA 特征。
- A 的模型选择使用 validation accuracy，平手时比较 macro-F1。

## 快速开始

在解压后的目录运行：

```bash
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/run_member_a.py
python -m unittest discover -s tests -v
```

首次运行从官方地址下载约 163 MB 压缩文件，后续复用缓存。数据没有打进交付压缩包。严格复现本次环境可使用 `environment-lock.txt`；本次实际版本另见 `outputs/environment.json`。预训练 joblib 文件应在匹配版本中加载；版本不同请重新运行脚本训练，不要忽略 sklearn 的版本警告。

`src/data.py` 不依赖 PyTorch，默认不读取 `test_batch`。同一进程里缓存官方训练集，避免重复解析。

## B：NumPy / sklearn 接口

```python
from src.data import load_split
X_train, y_train, train_ids = load_split('train', flatten=True, unit_scale=True)
X_val, y_val, val_ids = load_split('val', flatten=True, unit_scale=True)
```

- 输入为 float32、0–1 像素；展平顺序是 **NHWC/HWC**，每行 3,072 维。
- 原始图片：`load_split('train')` 返回 uint8 `(N,32,32,3)`、标签、原始 sample ID。
- 模型可以有不同预处理，但必须使用同一批 sample IDs。
- A 导出的 `knn_validation_predictions.csv` 每行是 `sample_id,y_true,y_pred`。比较不同模型错误时按 sample_id 合并，不能假设文件行序相同。validation 的 ID 属于官方 training 的 0–49,999；最终 test 的 ID 则是官方 test 的 0–9,999，两个命名空间不能混合。
- `knn_validation_classification_report.csv`、`knn_validation_confusion.npy` 是 A 的验证结果，可供统一脚本核对。

## C / D：PyTorch 接口

在你们已有的 PyTorch/Colab 环境中安装需要的依赖（必要时用 `requirements-torch.txt`）：

```python
from src.torch_data import CIFAR10Subset
from torch.utils.data import DataLoader

train_data = CIFAR10Subset('train')
val_data = CIFAR10Subset('val', return_id=True)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True, num_workers=0)
val_loader = DataLoader(val_data, batch_size=128, shuffle=False, num_workers=0)
```

默认每张图转为 float32 RGB `(3,32,32)` / 255。训练集返回 `(image, label)`；`return_id=True` 返回 `(image,label,sample_id)`。验证推理不要 shuffle；或者保留 sample_id 后排序/合并。

传入 torchvision `transform` 可替换默认转换。训练增强只应用于 training；validation 不应用随机增强。需要 channel normalization 时，从 `outputs/eda_stats.json` 读取 training RGB mean/std。**此交付环境没有安装 PyTorch；可选 adapter 尚未在真实 PyTorch 中做运行测试，NumPy/sklearn 核心流程已实际运行验证。**

## A：PCA + kNN 实验

24 个组合：PCA 维数 32/64/128，k 为 1/3/5/11，投票方式 uniform/distance。每个 PCA 均只在 40,000 training 上拟合，像素缩放到 [0,1]，不 whiten。每个维数只查询一次最大 k 的邻居，再复用同一邻居结果计算各个 k 的投票；另用 sklearn 的选中模型直接预测验证，核对结果完全一致。

- `outputs/knn_validation_search.csv`：全部候选和实际验证指标。
- `outputs/knn_selected.json`：冻结的选择与划分哈希。
- `outputs/pca_knn_model.joblib`：已拟合 PCA 和 kNN（若压缩包包含此文件）。
- `outputs/figures/`：训练样例、类别计数、像素分布、PCA 方差、验证结果比较、混淆矩阵和错误样例。
- 查询耗时是每个 PCA 维度共享的最大 k 查询，不是每个候选的独立端到端耗时，不能直接拿来比较全组模型训练速度。

## 全组最终评估时才运行

等所有成员都冻结超参数之后，B/D 组织统一评估。需要单独取得 A 的最终测试输出时：

```bash
python scripts/final_test_knn.py --confirm-team-final-evaluation
```

该命令会明确打开 test_batch，且 `outputs/final_test/` 已存在时拒绝重复运行。交付前没有运行这个命令。本版本保持选中模型仅用 40,000 training 拟合，不把 validation 合并进训练；如全组决定最终重训 50,000，应一起修改协议，并在一次性测试之前完成。

## 原始论文阅读（A 负责）

Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009), Chapter 3, especially Sections 3.1–3.2. 原文：https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf

第 3 章解释了 CIFAR 标签的收集方式，并比较原始像素、白化像素、RBM 学到的特征及神经网络微调。与本组最相关的启发是：分类效果不仅取决于分类器，也依赖输入表示。PCA 是本组 A 的线性降维基线，并不等同于论文中的 RBM 方法；本实验也不是复现论文全部模型。原文是技术报告，不应标成期刊论文。

官方数据说明：https://www.cs.toronto.edu/~kriz/cifar.html

## 报告与贡献说明

`report/` 内提供 A 的英文 Data Description 及供其他章节整合的基线说明；图可直接放进全组报告。数字必须标为 validation，最终 test 指标由全组后续统一评估填写。请按实际工作更新 Contributions 和 AI 协作披露；不要把其他成员尚未完成的实验写成已完成。

## 给 Insights 的 A 组实测结论

- 最佳设置：PCA 32 维、k=11、distance voting；validation accuracy 41.68%，macro-F1 0.4138。
- 增加 PCA 维数并没有改善本次 kNN：32/64/128 维各自最佳验证准确率分别为 41.68% / 40.56% / 38.59%。保留更多方差不等于保留了更有用的类别信息。
- 验证集中最大的单个错分方向是 cat -> frog（249/1,000 只猫）；cat recall 为 17.7%，ship recall 为 66.3%。这说明仅看总准确率会漏掉很大的类别差异。
- 结合错误样例，低分辨率下的颜色和背景相似可能影响像素距离邻居；这是一种解释，尚未通过背景干预实验验证。
- 后续与 B/C/D 比较错误时，使用同一批 sample_id。不同模型是否错在相同图片上，要实际合并预测后再判断。

English paragraph for adaptation: The best validation accuracy was obtained with 32 PCA components rather than 64 or 128. Thus, retaining more training variance did not improve this kNN baseline. Performance also varied markedly by class: cat recall was 17.7%, compared with 66.3% for ships, and 249 of 1,000 validation cats were predicted as frogs. The examples suggest that low-resolution appearance and background similarity can affect pixel-distance neighborhoods; a causal explanation would require further experiments.
