# cifar10-classification

CS178 final project (4 members), CIFAR-10.

| Folder | Member | Content |
|---|---|---|
| `cifar10_member_a/` | A | Team data protocol (official archive + MD5, seed-1234 stratified 40k/10k split, sealed test), EDA, PCA + kNN baseline. **Read its README first.** |
| `cifar10_member_b/` | B | Logistic regression and linear SVM (StandardScaler + PCA 128), grid search over C, learning curves, report draft (`report/Member_B_draft.md`). |
| `cifar10_member_c/` | C | MLP (fully connected network, PyTorch): architecture × learning-rate search, weight decay × dropout regularisation study, augmentation check, one-time final test script, report §3 Classifiers draft (`report/Member_C_draft.md`). |
| `cifar10_member_d/` | D | ResNet-18 CNN, data-augmentation comparison and hyperparameter search (Colab), final CNN test script, team-wide results (summary table, bar chart, error-overlap analysis). |

Every member uses A's split (same index hashes) and exports predictions as `sample_id,y_true,y_pred`.
A, B, C and D are registered in `cifar10_member_d/configs/team_models.json`. `docs/` holds the course project overview and B's implementation plan.

The official test set stays sealed until the whole team has frozen its hyperparameters.
