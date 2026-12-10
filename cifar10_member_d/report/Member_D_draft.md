# Member D Draft: §3 CNN blurb, §4 CNN setup, §5 Experimental Results, §6 Insights (error overlap), §7 Contribution

> **Status.** The CNN search is finished (15/15 runs on a Tesla T4) and every **validation** number below is
> filled in from the committed files in `cifar10_member_d/outputs/` (copied, not typed). What is still a
> `[[...]]` placeholder needs a test number that has not been delivered yet. The one-time test evaluation
> was run on 2026-12-10 for the CNN (D: 93.24%) and for LR/SVM (B: 40.43% / 39.44%); A's kNN and C's MLP
> test numbers are still to come. The §6 statistics are validation numbers for all five classifiers (C's MLP
> was added on 2026-12-09); recompute them on the test set (`aggregate_results.py --include-test`) and
> update the numbers before submission.

---

## For §3 — Classifiers (CNN blurb, to be merged with the other members' blurbs)

**Convolutional neural network (ResNet-18).**
A convolutional neural network learns its own image features: stacked convolution layers apply small
learned filters across the image, so the same pattern detector is reused at every position, and deeper
layers combine simple patterns (edges, colours) into object parts. ResNet-18 (He et al., 2016) adds
*residual* (skip) connections that let very deep networks train reliably. Because CIFAR-10 images are only
32×32 pixels, we use the common CIFAR variant: the first layer is a 3×3 convolution with stride 1 and the
initial max-pooling is removed, so the image is not down-sampled before the residual stages
(11.17 M parameters, trained from scratch, no pretrained weights).
Hyperparameters searched: data augmentation ∈ {none, horizontal flip, random crop, crop + flip,
crop + flip + Cutout}; learning rate ∈ {0.05, 0.1, 0.2}; weight decay ∈ {5·10⁻⁴, 10⁻³}.
Fixed: SGD with Nesterov momentum 0.9, batch size 128, 30 epochs, 1-epoch linear warm-up then cosine
learning-rate decay to zero, cross-entropy loss.
Software: PyTorch and torchvision (network definition), trained on Google Colab (NVIDIA Tesla T4 GPU)
with mixed precision; one 30-epoch run takes about 6 minutes, the whole search about 90 minutes.

---

## For §4 — Experimental Setup (CNN-specific additions)

**Data and preprocessing.** The CNN uses the team's split (40,000 training / 10,000 validation images,
seed 1234, identical index hashes) and the raw 32×32×3 images rather than PCA features. Pixels are scaled
to [0, 1] and each channel is standardised with the mean and standard deviation computed on the 40,000
training images only (mean 0.4916/0.4822/0.4465, std 0.2471/0.2436/0.2615).

**Data augmentation.** Random augmentation is applied to training batches only; validation and test
images are never augmented. *Flip*: mirror the image left–right with probability 0.5. *Crop*: pad the
image with 4 black pixels on each side and cut out a random 32×32 window (shifts of up to ±4 pixels).
*Cutout* (DeVries & Taylor, 2017): set one randomly placed 16×16 square (clipped at the border) to the
training mean colour.

**Hyperparameter search.** Two stages, all scored on the validation set (15 distinct configurations;
two configurations are shared by both stages and were trained once):

```
base = {lr: 0.1, weight_decay: 5e-4, augment: crop+flip, epochs: 30, batch: 128, seed: 0}

# Stage 1: controlled augmentation comparison (only the augmentation changes)
for aug in [none, flip, crop, crop+flip, crop+flip+cutout]:
    train(base with augment = aug); record validation accuracy, macro-F1, clean training accuracy

# Stage 2: tune lr and weight decay separately with and without augmentation
for aug in [none, crop+flip]:
    for lr in [0.05, 0.1, 0.2]:
        for wd in [5e-4, 1e-3]:
            train(base with augment = aug, lr = lr, weight_decay = wd); record the same metrics

selected = argmax over all runs of validation accuracy
           (tie-break: validation macro-F1, then earlier run in the plan)
```

Each run uses the weights after the last epoch; we do not pick the epoch with the best validation score.
The selected network is not retrained on training + validation data, matching the other members.
Stage 2 tunes the no-augmentation network as carefully as the augmented one, so the augmentation
comparison is not biased by an untuned baseline.

**Metrics.** Accuracy (primary), macro-F1, per-class recall and the confusion matrix, as for the other
classifiers. For the CNN we also measure *clean* training accuracy (the trained network applied to the
un-augmented training images) to quantify over-fitting as training minus validation accuracy.

**Reproducibility.** Code: `cifar10_member_d/`. Search plan: `configs/cnn_search.json`. Every run stores
its full configuration, per-epoch history, validation predictions and a checkpoint whose SHA-256 is
frozen in `outputs/cnn_selected.json` before the test set is opened. GPU training uses cuDNN autotuning,
so repeated runs can differ slightly in the last digits.

---

## §5 — Experimental Results (to be completed after the one-time test evaluation)

**Table [[n]]. Test results of the selected model of each method** (source:
`cifar10_member_d/outputs/team/summary_table.md`, or `summary_table.tex` for LaTeX; generated by
`python cifar10_member_d/scripts/aggregate_results.py --include-test`).

| Method | Selected hyperparameters | Validation acc. | Test acc. | Test macro-F1 |
|---|---|---|---|---|
| PCA + kNN (A) | 32 PCA components, k = 11, distance weights | 41.68% | [[test]] | [[test]] |
| Logistic regression (B) | PCA 128, C = 0.01 | 40.11% | 40.43% | 0.4001 |
| Linear SVM (B) | PCA 128, C = 0.1 | 39.03% | 39.44% | 0.3806 |
| MLP (C) | 2048–1024–512, dropout 0.2, weight decay 5·10⁻³, flip | 60.22% | [[test]] | [[test]] |
| ResNet-18 CNN (D) | crop + flip + Cutout, lr = 0.1, weight decay = 5·10⁻⁴ | 94.05% | 93.24% | 0.9322 |

**Figure [[n]].** `cifar10_member_d/outputs/team/figures/accuracy_by_model.png` — validation and test
accuracy of each method.

Interpretation (fill the brackets; keep the sentence only if the numbers support it):
the three methods that work on PCA features of raw pixels reach about 40% accuracy, the MLP on raw pixels reaches [[MLP test acc]] (60.22% on validation), and
the CNN reaches 93.24% (94.05% on validation). Test accuracy is within [[max |validation − test| gap]] points of
validation accuracy for every method, so the validation set gave a reliable estimate of performance on
new images.

**Data augmentation (CNN).** Table [[n]] (source: `cifar10_member_d/outputs/cnn_augmentation_comparison.csv`)
and Figure [[n]] (`outputs/figures/cnn_augmentation_comparison.png`, `cnn_augmentation_curves.png`).

**Table [[n]]. ResNet-18 with each augmentation** (lr = 0.1, weight decay = 5·10⁻⁴, 30 epochs, seed 0
unless stated; gap = clean training accuracy − validation accuracy).

| Augmentation | Val. acc. (same hyperparameters) | Clean train acc. | Gap (points) | Best val. acc. after lr/wd tuning |
|---|---|---|---|---|
| None | 87.86% | 100.00% | 12.14 | 89.13% (lr 0.1, wd 10⁻³) |
| Flip | 90.61% | 100.00% | 9.39 | — |
| Crop | 92.21% | 99.99% | 7.78 | — |
| Crop + flip | 93.36% | 99.78% | 6.42 | 93.55% (lr 0.2, wd 5·10⁻⁴) |
| Crop + flip + Cutout | **94.05%** | 98.47% | 4.42 | — |

Findings (validation set, 10,000 images):

- **Augmentation is the largest single factor.** With identical hyperparameters, accuracy rises from
  87.86% without augmentation to 94.05% with crop + flip + Cutout (+6.19 points). Each component helps:
  flip alone +2.75, crop alone +4.35, both +5.50, and Cutout adds a further +0.69.
- **The gain is not an artefact of an untuned baseline.** Tuning lr and weight decay helps the network
  without augmentation more (its six settings span 86.14–89.13%) than the one with crop + flip
  (92.98–93.55%), and the no-augmentation network prefers the stronger weight decay (10⁻³), i.e. it needs
  explicit regularisation. Even so, the best tuned network without augmentation (89.13%) stays 4.42 points
  below the best tuned crop + flip network (93.55%) and 4.92 points below the selected one.
- **Augmentation reduces over-fitting.** Without augmentation or with flip only, the network classifies
  every training image correctly (100%) and the training–validation gap is 12.1 and 9.4 points. Each
  stronger augmentation lowers clean training accuracy slightly and the gap steadily, down to 4.4 points
  with Cutout.
- **Loss curves** (`cnn_augmentation_curves.png`, none vs crop + flip). Without augmentation the
  training loss reaches about zero around epoch 20, after which validation loss and accuracy barely
  improve (final validation loss 0.41, accuracy 87.9%). With crop + flip the training loss stays above
  zero for longer and validation loss keeps falling to 0.23 (accuracy 93.4%). Validation loss does not
  climb back up in later epochs in either run (the cosine schedule ends with a near-zero learning rate);
  over-fitting shows as a validation loss that stalls at a higher level, not as one that rises.

Caveats to state with this table: each configuration was trained once (seed 0), so differences of a
few tenths of a point may be noise. In particular, Cutout's +0.69 over crop + flip (+0.50 over the best
tuned crop + flip) is about as large as the spread among crop + flip's six lr/wd settings (0.57 points),
so it is suggestive rather than conclusive; Cutout was run only with the base lr and weight decay.
"After lr/wd tuning" is the best of six settings for *none* and *crop + flip*, while the other
augmentations have one run each. In the loss-curve figure the training curve is the running mean over
augmented mini-batches (training mode), whereas the validation curve uses clean images, so their
absolute levels are not directly comparable; compare their trends.

**Per-class (selected CNN, validation).** Recall is lowest for cat (84.3%) and dog (89.7%) and highest
for automobile (98.1%), ship (97.6%) and truck (97.5%). The two most frequent confusions are cat → dog
(78 images) and dog → cat (54). Source: `outputs/cnn_validation_classification_report.csv`,
`outputs/cnn_validation_confusion.npy` (rows = true class).
On the test set the pattern is the same: recall is lowest for cat (82.7%) and dog (89.5%) and highest for
automobile (97.5%) and ship (96.8%), and the most frequent confusions are again cat → dog (84) and
dog → cat (56). Source: `outputs/final_test/metrics.json`, `outputs/final_test/cnn_test_confusion.npy`.

---

## §6 — Insights: do different classifiers make the same errors? (Member D leads)

Method (for the report): for every pair of classifiers we join their predictions by `sample_id` and
count the images that both misclassify. We compare that count with the number expected if the two
classifiers erred independently (errors_A × errors_B / N), and we report the share of the more accurate
classifier's errors that the other classifier also makes, which is the question posed in the project
description. Source: `outputs/team/<split>_error_containment.csv`, `<split>_error_overlap_pairs.csv`,
`<split>_error_overlap_summary.json`, and the figures in `outputs/team/figures/`.

**Results so far (validation set, 10,000 images; all five classifiers).** The MLP's own bullet is in
`cifar10_member_c/report/Member_C_draft.md` (§6); merge it here. Recompute on the test set before the
final report.

*Among the three classical classifiers (PCA + kNN, logistic regression, linear SVM).*

- Logistic regression and the linear SVM behave almost like one classifier: 94.4% of the logistic
  regression's 5,989 errors are also made by the SVM, they predict the same label for 84.7% of images,
  and when both are wrong they choose the same wrong class 86.8% of the time. Both are linear
  classifiers trained on the same 128 standardised PCA features, so this is expected.
- PCA + kNN disagrees with the linear models on most predictions (about 39% agreement), yet 72.6–73.6%
  of its 5,832 errors are also errors of the linear models, 1.21 times the overlap expected under
  independence. When both are wrong they usually pick *different* wrong classes (35.6% same class).
  So the methods find the same images hard but are confused in different ways.
- 4,050 images (40.5%) are misclassified by all three; cats (611 of 1,000) and dogs (526) are the most
  frequent, ships (218) and frogs (250) the least.

*Adding the CNN (ResNet-18, 595 errors).*

- **The CNN's errors are mostly a subset of the classical models' errors.** 83.4% of the CNN's errors
  are also errors of PCA + kNN, 80.3% of logistic regression and 82.2% of the linear SVM, 1.34–1.43
  times what independent errors would give. Only 30 of its 595 errors (5.0%) are on images that all
  three classical models classify correctly.
- **Images that are hard for the classical models are also harder for the CNN.** The CNN's error rate
  grows with the number of classical models that fail on an image: 1.4% when none fails (2,210 images),
  4.3% when one fails (1,712), 4.2% when two fail (2,028) and 10.0% when all three fail (4,050). As a
  result, 68.2% of the CNN's errors (406) fall on the 40.5% of images that all three classical models
  get wrong. Difficulty is therefore partly shared across very different models, not only an artefact of
  the PCA features.
- **But the CNN fixes most of their errors.** It classifies correctly 90.0% (3,644) of the images that
  all three classical models miss, and 91.5% (5,336) of kNN's errors. When the CNN and a classical
  model are both wrong, they choose the same wrong class only 28–30% of the time.
- **Combining models does not help.** A plurality vote of all five classifiers reaches 56.11%, far
  below the CNN alone (94.05%), because the weaker models outvote it. An oracle that picks a correct
  model whenever one exists would reach 96.54%, only 2.5 points above the CNN, so the other four models
  contain little the CNN does not already capture. Only 23 of the CNN's errors are on images that all
  four other models classify correctly.
- **Where all five fail.** 346 images (3.5%) are misclassified by every model, most often cats (87)
  and dogs (65); 2,017 (20.2%) are classified correctly by all five. In the sample in
  `figures/validation_all_models_wrong_examples.png` most images are still recognisable to a person, but
  the object is shown close up or only in part (the heads of two ostriches, labelled *bird*, predicted as
  truck and dog), in unusual colours, or against a background that suggests another class: a deer's head
  against blue sky is predicted *airplane* by all five models, and a horse standing in water mostly
  *ship*. A few are hard to recognise even for a person (a blurred frog, a dark cat). This is a
  qualitative observation from 16 examples, not a measured result.

*What surprised us, and what it suggests for real use* (the course asks for this; the last two points
are our expectations, not measured results).

- The representation matters far more than the classifier. Nearest neighbours and two linear models work
  on very different principles, yet on PCA features of raw pixels all three reach about 40% and fail on
  the same 40.5% of images. Learned convolutional features, by contrast, add more than 50 points.
- Data augmentation was the cheapest large gain: +6.2 points with the same network and hyperparameters,
  more than any learning-rate or weight-decay setting gave, and it costs nothing at prediction time.
- On a real camera we would expect lower accuracy than 94%: images there differ in lighting, viewpoint
  and resolution, may contain objects outside the ten classes, and are not cropped around one centred
  object as CIFAR-10 images are. Unusual colours, lighting and poses are exactly where all five of our
  models fail, so augmentations that imitate them (colour jitter, rotation) would be a natural next step.
- The pixel-based models would also be impractical there: kNN must keep and search all 40,000 training
  images for every prediction, and both kNN and the linear models compare pixels position by position,
  so a small shift of the object changes their input a lot. The CNN needs a GPU to train (about 6
  minutes per run here) but predicts quickly.

*Still to add:* the same statistics on the test set.

---

## For §7 — Contributions (Member D)

Member D implemented and ran the ResNet-18 CNN experiments, including the controlled data-augmentation
comparison and the learning-rate/weight-decay search; wrote the team-wide evaluation tooling (sealed
one-time test evaluation, summary table and bar chart, and the error-overlap analysis); and led the
Experimental Results section and the error-overlap part of the Insights section.

---

## References for the bibliography

- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- T. DeVries, G. W. Taylor. *Improved Regularization of Convolutional Neural Networks with Cutout.*
  arXiv:1708.04552, 2017.
- A. Paszke et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS 2019.
