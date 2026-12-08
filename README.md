# cifar10-classification

CS178 final project (4 members), CIFAR-10.

| Folder | Member | Content |
|---|---|---|
| `cifar10_member_a/` | A | Team data protocol (official archive + MD5, seed-1234 stratified 40k/10k split, sealed test), EDA, PCA + kNN baseline. **Read its README first.** |
| `cifar10_member_d/` | D | ResNet-18 CNN, data-augmentation comparison and hyperparameter search (Colab), final CNN test script, team-wide results (summary table, bar chart, error-overlap analysis). |

B (logistic regression / linear SVM) and C (MLP) use the same split via `cifar10_member_a/src/data.py` and
export predictions as `sample_id,y_true,y_pred`. To add them to the team table, register the file
paths in `cifar10_member_d/configs/team_models.json`.

The official test set stays sealed until the whole team has frozen its hyperparameters.
