# Pneumonia linear probe

`pneumonia_probe.json` is a logistic-regression probe on the RAD-DINO CLS embedding. The server and the Python API apply it when the request asks for it and return `p_pneumonia`. It shows that the embedding separates two classes on one public dataset. It is not a diagnostic classifier.

| field | meaning |
|---|---|
| `mean`, `scale` | per-dimension standardisation of the 768-value CLS embedding |
| `coef`, `intercept` | logistic-regression weights on the standardised embedding |
| `C` | the inverse regularisation strength chosen by 5-fold cross-validation on AUROC |
| `fit_on` | the embeddings it was fit on |

`logit = ((cls - mean) / scale) . coef + intercept`, and `p_pneumonia = 1 / (1 + exp(-logit))`.

How it was fit: scikit-learn `StandardScaler` and `LogisticRegressionCV` (Cs `logspace(-4, 2, 13)`, 5 folds, `max_iter=5000`, `random_state=0`) on the fp32 CPU CLS embeddings of 600 training images, 300 NORMAL and 300 PNEUMONIA, from the Kermany pediatric chest X-ray train split (CC BY 4.0, mirror `hf-vision/chest-xray-pneumonia@c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc`). The images are chosen by sha256 of the file name. `code/scripts/eval.py` wrote it. The same probe scores every backend unchanged.

Licence: the probe coefficients are released under Apache-2.0 with the port code. They were fit on embeddings of `microsoft/rad-dino` (MIT) computed from Kermany images (CC BY 4.0; Kermany, Zhang, Goldbaum 2018, doi:[10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2)).

Research use only. Not for diagnosis.
