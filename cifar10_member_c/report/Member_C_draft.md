# Member C Draft: §3 Classifiers (all methods), MLP setup, MLP results, MLP insights, §7 Contribution

> **Update.** After this draft, a fourth stage tried 60 and 80 epochs for the selected configuration; 80 epochs won (61.41% validation). The submission report in the team Google Doc uses the updated numbers; the numbers below are the 40-epoch ones.
>
> **Status.** The MLP search is finished (32 configurations, 30 trained to completion and 2 that diverged) and every
> number below is a **validation** number copied from the committed files in `cifar10_member_c/outputs/`
> and `cifar10_member_d/outputs/team/`. `[[...]]` marks values that need the one-time team test evaluation.

---

## §3 Classifiers

All five classifiers use the same 40,000 training and 10,000 validation images (Member A's split), and
every hyperparameter was chosen on the validation set only.

**k-nearest neighbours on PCA features (PCA + kNN).**
kNN stores the training images and labels a new image by a vote among the *k* training images closest to
it in Euclidean distance; it has no training phase and makes no assumption about the shape of the
decision boundary. Images are first projected onto their leading principal components (PCA, fitted on the
training images), which removes pixel-level noise and makes the distance search faster.
Hyperparameters: number of PCA components ∈ {32, 64, 128}; *k* ∈ {1, 3, 5, 11}; vote weighting ∈
{uniform, inverse distance} (24 combinations). Software: scikit-learn (`PCA`, `KNeighborsClassifier`).

**Logistic regression.**
A linear classifier that models the probability of each class with a softmax over a linear function of
the input features, trained by minimising cross-entropy plus an L2 penalty whose strength is set by C
(smaller C = stronger regularisation). Inputs are standardised pixels reduced to 128 PCA components.
Hyperparameter: C ∈ {0.001, 0.01, 0.1, 1}. Software: scikit-learn (`LogisticRegression`).

**Linear support vector machine (SVM).**
Finds, for each class against the rest (one-vs-rest), the separating hyperplane with the largest margin;
C trades margin width against training errors (larger C = less regularisation). Same 128 PCA features as
logistic regression. Hyperparameter: C ∈ {0.001, 0.01, 0.1, 1}. Software: scikit-learn (`LinearSVC`).

**Multi-layer perceptron (MLP, fully connected neural network).**
An MLP flattens each 32×32×3 image into a 3,072-dimensional vector and passes it through several hidden
layers, each a learned linear map followed by the non-linear ReLU function, before a final linear layer
gives one score per class. Unlike the linear models it can learn non-linear combinations of pixels, but
unlike a CNN it treats every pixel position separately: a pattern learned in one place of the image is not
recognised when it appears somewhere else. Dropout (randomly zeroing a fraction of hidden units during
training) and weight decay (an L2 penalty on the weights) are used to limit over-fitting.
Hyperparameters searched: hidden layers ∈ {[512], [2048], [1024, 512], [2048, 1024, 512]};
learning rate ∈ {0.005, 0.01, 0.05, 0.1}; weight decay ∈ {0, 10⁻⁴, 5·10⁻⁴, 10⁻³, 5·10⁻³};
dropout ∈ {0, 0.2, 0.5}; data augmentation ∈ {none, horizontal flip, random crop + flip}.
Fixed: SGD with Nesterov momentum 0.9, batch size 128, 40 epochs, 1-epoch linear warm-up then cosine
learning-rate decay. Software: PyTorch; trained on an Apple M4 laptop GPU (PyTorch `mps` back-end),
about 1.5–3.5 minutes per configuration and 69 minutes for the whole search.

**Convolutional neural network (ResNet-18).** *(Member D's blurb, see `cifar10_member_d/report/Member_D_draft.md`.)*
Hyperparameters: augmentation ∈ {none, flip, crop, crop + flip, crop + flip + Cutout}; learning rate ∈
{0.05, 0.1, 0.2}; weight decay ∈ {5·10⁻⁴, 10⁻³}. Software: PyTorch / torchvision on a Colab T4 GPU.

---

## §4 Experimental Setup: MLP-specific additions

**Preprocessing.** Same as the CNN (shared code): pixels scaled to [0, 1] and each RGB channel
standardised with the mean and standard deviation of the 40,000 training images; the image is then
flattened. Random augmentation is applied to training mini-batches only.

**Hyperparameter search.** Three stages; each later stage starts from the best configuration of the
stage before it, chosen by validation accuracy:

```
base = {lr: 0.05, weight_decay: 5e-4, dropout: 0, augment: none, epochs: 40, batch: 128, seed: 0}

# Stage 1: architecture x learning rate (16 runs)
for hidden in [[512], [2048], [1024,512], [2048,1024,512]]:
    for lr in [0.005, 0.01, 0.05, 0.1]:
        train(base with hidden, lr); record validation accuracy, macro-F1, clean training accuracy
best1 = argmax validation accuracy                    -> [2048,1024,512], lr 0.05

# Stage 2: regularisation for best1 (15 runs, one shared with stage 1)
for wd in [0, 1e-4, 5e-4, 1e-3, 5e-3]:
    for dropout in [0, 0.2, 0.5]:
        train(best1 with wd, dropout)
best2 = argmax validation accuracy                    -> wd 5e-3, dropout 0.2

# Stage 3: augmentation for best2 (3 runs, one shared with stage 2)
for augment in [none, flip, crop+flip]:
    train(best2 with augment)

selected = argmax over all runs of validation accuracy
           (tie-break: validation macro-F1, then earlier run in the plan)
```

A run whose training loss becomes NaN is recorded as *diverged* and cannot be selected. As for the CNN,
each run keeps the weights after the last epoch (no early stopping on validation) and is not retrained
on training + validation data. "Clean training accuracy" is the trained network's accuracy on the
un-augmented training images in evaluation mode (dropout off), used to measure over-fitting.

**Reproducibility.** Code: `cifar10_member_c/`; plan: `configs/mlp_search.json`; every run stores its
configuration, per-epoch history and validation predictions; the selected checkpoint's SHA-256 is frozen
in `outputs/mlp_selected.json`. Runs on the CPU are bit-for-bit reproducible (unit-tested); on the Apple
GPU repeated runs can differ in the last digits.

---

## §5 Experimental Results: MLP

**Row for the team table** (`cifar10_member_d/outputs/team/summary_table.md`):

| Method | Selected hyperparameters | Validation acc. | Test acc. | Test macro-F1 |
|---|---|---|---|---|
| MLP (C) | 2048–1024–512, dropout 0.2, weight decay 5·10⁻³, lr 0.05, flip | 60.22% | [[test]] | [[test]] |

**Stage 1: architecture and learning rate** (Figure: `outputs/figures/mlp_architecture_lr.png`).
Deeper and wider networks did better: the best one-hidden-layer network reached 55.95% (2048 units),
the best two-layer 56.44% and the best three-layer 58.10% (2048–1024–512, lr 0.05). The learning rate
mattered less than depth (within 1–2 points for lr 0.005–0.05), but lr 0.1 made both one-hidden-layer
networks diverge (training loss became NaN in the second epoch) and lowered the accuracy of the deeper
ones. Every configuration in this stage fits the training set almost perfectly (96.6–100% clean training
accuracy), so the 40+ point gap to validation accuracy is over-fitting, not lack of capacity.

**Stage 2: regularisation** (Figure: `outputs/figures/mlp_regularization.png`).

| Weight decay → / Dropout ↓ | 0 | 10⁻⁴ | 5·10⁻⁴ | 10⁻³ | 5·10⁻³ |
|---|---|---|---|---|---|
| 0   | 56.80 | 56.84 | 58.10 | 58.01 | 58.45 |
| 0.2 | 57.45 | 58.15 | 57.99 | 58.71 | **58.85** |
| 0.5 | 49.50 | 50.87 | 55.00 | 56.58 | 56.29 |

(validation accuracy, %; 2048–1024–512, lr 0.05, no augmentation)

- Moderate regularisation helps: from 56.80% with none to 58.85% with weight decay 5·10⁻³ and dropout
  0.2 (+2.05 points). With both, clean training accuracy falls from 100% to 82.3% and the
  training–validation gap shrinks from 43.2 to 23.5 points.
- Too much regularisation hurts: with dropout 0.5 the network no longer fits the training data in 40
  epochs (clean training accuracy 59–72%) and validation accuracy drops to 49.5–56.6%, i.e. it
  under-fits. A smaller gap is therefore not the goal in itself.
- Weight decay and dropout partly substitute for each other: with dropout 0.5, increasing weight decay
  *raises* training accuracy up to 10⁻³ (stronger L2 keeps the weights small, which seems to make
  optimisation with heavy dropout easier), while with dropout 0 it lowers it only at 5·10⁻³.

**Stage 3: data augmentation** (same network, wd 5·10⁻³, dropout 0.2).

| Augmentation | Validation acc. | Clean train acc. | Gap (points) |
|---|---|---|---|
| None | 58.85% | 82.33% | 23.5 |
| Horizontal flip | **60.22%** | 70.20% | 10.0 |
| Random crop + flip | 53.31% | 53.46% | 0.1 |

Horizontal flips add 1.37 points, but random crops (shifts of up to ±4 pixels) *lower* accuracy by 5.5
points. For the CNN the same crops were the single most helpful augmentation (+4.35 points alone; see
Member D's table). The difference follows from the architectures: a CNN applies the same filters at every
position, so a shifted object produces shifted but identical features; an MLP has a separate weight for
every pixel position, so a shifted object looks like a different input and the network has to learn each
position separately. With crops the MLP cannot even fit its training data (53.5%) in 40 epochs.

**Training curves** (`outputs/figures/mlp_training_curves.png`). Without regularisation the training
loss reaches about zero by epoch 25 while the validation loss rises from 1.41 (epoch 5) to 4.56, and
validation accuracy stops improving at about 57%: the network becomes very confident on the validation
images it gets wrong. The selected network's training and validation losses stay close (0.93 vs 1.15)
and its validation accuracy is still rising at epoch 40, so a longer budget might help it a little.

**Per class (selected MLP).** Recall is highest for ship (74.3%), automobile (72.4%) and frog (69.6%) and
lowest for bird (43.9%), cat (44.2%) and dog (45.9%). The largest confusions are dog → cat (218 of 1,000),
cat → dog (186), bird → deer (153), truck → automobile (141) and automobile → truck (118): animals that
share shape and background, and the two vehicle classes. Source:
`outputs/mlp_validation_classification_report.csv`, `outputs/mlp_validation_confusion.npy`,
`outputs/figures/mlp_validation_confusion.png`.

---

## §6 Insights: MLP (add to Member D's error-overlap section)

Source: `cifar10_member_d/outputs/team/validation_error_containment.csv`,
`validation_error_overlap_pairs.csv`, `validation_error_overlap_summary.json` (now with all five models).

- **The MLP sits between the classical models and the CNN, also in which images it gets wrong.** 80.6%
  of the MLP's 3,978 errors are also errors of PCA + kNN, 83.9% of logistic regression and 85.3% of the
  linear SVM (about 1.4 times the overlap expected if errors were independent). In the other direction,
  76.1% of the CNN's 595 errors are also MLP errors (1.9 times the independent expectation), but the MLP
  gets wrong 3,525 images that the CNN classifies correctly.
- **Five models together.** 346 validation images (3.5%) are misclassified by all five models, most often
  cats (87) and dogs (65); 2,017 (20.2%) are classified correctly by all. A plurality vote of the five
  reaches 56.11%, below both the MLP and the CNN, and an oracle that picks a correct model whenever one
  exists would reach 96.54%, 2.5 points above the CNN alone.
- **What the MLP shows about the CNN's advantage.** The MLP has a similar number of parameters to
  ResNet-18 (8.9 M vs 11.2 M), fits the training data perfectly without regularisation, and benefits
  from regularisation, yet it stays 34 points below the CNN. Model size is not what limits it; the
  missing assumption that the same pattern means the same thing anywhere in the image is. The crop
  experiment shows this directly: the augmentation that helped the CNN most hurt the MLP.
- **Surprise.** We expected dropout 0.5 to be the "safe" choice for such a large network; instead it
  under-fit badly within our 40-epoch budget, and the best dropout rate was the small one (0.2).

Caveats: each configuration was trained once (seed 0), so differences of a few tenths of a point may be
noise; the stage 2 and 3 grids were searched only around the stage 1 winner.

---

## §7 Contribution (Member C, edit as needed)

Member C implemented and tuned the fully connected neural network (MLP) on the team's shared data split
and preprocessing, ran the 32-configuration architecture, regularisation and augmentation study, and
analysed over-fitting (weight decay × dropout, training curves). C also added the MLP to the team-wide
results and error-overlap analysis and wrote Section 3 (Classifiers).
