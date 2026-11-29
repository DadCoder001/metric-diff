# metric-diff: newer metrics on real model predictions

MCC, Cohen's kappa, balanced accuracy, specificity, Brier score, log loss, ECE, multilabel metrics and segmentation `ignore_index`, run on real predictions with no new downloads. Reproduce with `python benchmarks/new_metrics.py` (SST-2 and ADE20K rows need the cache written by `benchmarks/hf_data.py`).

- breast_cancer, digits, wine: logistic regression on 70% of the data, scored on the other 30%.
- digits multilabel: the digit images with three derived labels (even, greater than 4, prime) and one logistic regression per label. The images and model are real; the labels are derived from the digit.
- SST-2: `distilbert-base-uncased-finetuned-sst-2-english` on the validation split.
- ADE20K: `segformer-b0-finetuned-ade-512-512`, unmapped pixels as void (255) with `ignore_index=255`.

Versions: sklearn 1.9.1, torchmetrics 1.9.0, torcheval 0.0.7, keras 3.15.1, evaluate 0.4.6, monai 1.6.2, sacrebleu 2.6.0, nltk 3.10.4, rouge_score 0.1.2, pytrec_eval 0.5.11, uncertainty_calibration 0.1.4

| Data | Metric | Input | Settings | sklearn | torchmetrics | torcheval | keras | evaluate | uncertainty_calibration | monai | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| breast_cancer (171) | mcc | probabilities |  | 0.9129 | 0.9129 | skipped | skipped | 0.9129 |  |  | agree |
| breast_cancer (171) | cohen_kappa | probabilities |  | 0.9129 | 0.9129 | skipped | skipped | skipped |  |  | agree |
| breast_cancer (171) | balanced_accuracy | probabilities |  | 0.9579 | 0.9579 | 0.9579 | skipped | skipped |  |  | agree |
| breast_cancer (171) | specificity | probabilities |  | 0.9531 | 0.9531 | skipped | skipped | 0.9531 |  |  | agree |
| breast_cancer (171) | brier | probabilities |  | 0.0265 | skipped | skipped | skipped | 0.0265 |  |  | agree |
| breast_cancer (171) | log_loss | probabilities |  | 0.0846 | skipped | skipped | 0.0846 | skipped |  |  | agree |
| breast_cancer (171) | ece | probabilities |  | skipped | 0.0418 | skipped | skipped | skipped | 0.0418 |  | agree |
| breast_cancer (171) | log_loss | logits |  | error | skipped | skipped | 0.5882 | skipped |  |  | `probability_logits` |
| breast_cancer (171) | ece | logits |  | skipped | 0.0418 | skipped | skipped | skipped | 7.0829 |  | `probability_logits` |
| breast_cancer (171) | log_loss | labels |  | 1.4755 | skipped | skipped | 0.6567 | skipped |  |  | `log_loss_clipping` |
| SST-2, DistilBERT (872) | mcc | probabilities |  | 0.8215 | 0.8215 | skipped | skipped | 0.8215 |  |  | agree |
| SST-2, DistilBERT (872) | cohen_kappa | probabilities |  | 0.8209 | 0.8209 | skipped | skipped | skipped |  |  | agree |
| SST-2, DistilBERT (872) | balanced_accuracy | probabilities |  | 0.9102 | 0.9102 | 0.9102 | skipped | skipped |  |  | agree |
| SST-2, DistilBERT (872) | specificity | probabilities |  | 0.8902 | 0.8902 | skipped | skipped | 0.8902 |  |  | agree |
| SST-2, DistilBERT (872) | brier | probabilities |  | 0.0834 | skipped | skipped | skipped | 0.0834 |  |  | agree |
| SST-2, DistilBERT (872) | log_loss | probabilities |  | 0.3902 | skipped | skipped | 0.3902 | skipped |  |  | agree |
| SST-2, DistilBERT (872) | ece | probabilities |  | skipped | 0.0803 | skipped | skipped | skipped | 0.0803 |  | agree |
| SST-2, DistilBERT (872) | ece | probabilities | n_bins=10 | skipped | 0.0784 | skipped | skipped | skipped | 0.0784 |  | agree |
| SST-2, DistilBERT (872) | log_loss | logit margin |  | error | skipped | skipped | 1.4205 | skipped |  |  | `probability_logits` |
| SST-2, DistilBERT (872) | ece | logit margin |  | skipped | 0.0803 | skipped | skipped | skipped | 6.4040 |  | `probability_logits` |
| SST-2, DistilBERT (872) | log_loss | 2-column probabilities |  | 0.3902 | skipped | skipped | 0.3902 | skipped |  |  | agree |
| SST-2, DistilBERT (872) | ece | 2-column probabilities |  | skipped | 0.0800 | skipped | skipped | skipped | 0.0800 |  | agree |
| digits (540) | mcc | labels |  | 0.9692 | 0.9692 | skipped | skipped | 0.9692 |  |  | agree |
| digits (540) | cohen_kappa | labels |  | 0.9691 | 0.9691 | skipped | skipped | skipped |  |  | agree |
| digits (540) | balanced_accuracy | labels |  | 0.9721 | 0.9721 | 0.9721 | skipped | skipped |  |  | agree |
| digits (540) | cohen_kappa | labels | weights='quadratic' | 0.9587 | 0.9587 | skipped | skipped | skipped |  |  | agree |
| digits (540) | specificity | labels | average='macro' | skipped | 0.9969 | skipped | skipped | skipped |  |  | single |
| digits (540) | brier | probabilities |  | 0.0499 | skipped | skipped | skipped | skipped |  |  | single |
| digits (540) | log_loss | probabilities |  | 0.1023 | skipped | skipped | 0.1023 | skipped |  |  | agree |
| digits (540) | ece | probabilities |  | skipped | 0.0222 | skipped | skipped | skipped | 0.0222 |  | agree |
| digits (540) | log_loss | logits |  | error | skipped | skipped | 6.6263 | skipped |  |  | `softmax` |
| digits (540) | ece | logits |  | skipped | 0.0222 | skipped | skipped | skipped | 9.0241 |  | `softmax` |
| wine (54) | mcc | labels |  | 1.0000 | 1.0000 | skipped | skipped | 1.0000 |  |  | agree |
| wine (54) | cohen_kappa | labels |  | 1.0000 | 1.0000 | skipped | skipped | skipped |  |  | agree |
| wine (54) | balanced_accuracy | labels |  | 1.0000 | 1.0000 | 1.0000 | skipped | skipped |  |  | agree |
| wine (54) | cohen_kappa | labels | weights='quadratic' | 1.0000 | 1.0000 | skipped | skipped | skipped |  |  | agree |
| wine (54) | specificity | labels | average='macro' | skipped | 1.0000 | skipped | skipped | skipped |  |  | single |
| wine (54) | brier | probabilities |  | 0.0144 | skipped | skipped | skipped | skipped |  |  | single |
| wine (54) | log_loss | probabilities |  | 0.0417 | skipped | skipped | 0.0417 | skipped |  |  | agree |
| wine (54) | ece | probabilities |  | skipped | 0.0370 | skipped | skipped | skipped | 0.0370 |  | agree |
| wine (54) | log_loss | logits |  | error | skipped | skipped | 1.7909 | skipped |  |  | `softmax` |
| wine (54) | ece | logits |  | skipped | 0.0370 | skipped | skipped | skipped | 3.2061 |  | `softmax` |
| digits multilabel (540, 3 labels) | accuracy | probabilities |  | 0.7852 | 0.9185 | 0.7852 | 0.9185 | 0.7852 |  |  | `multilabel_accuracy` |
| digits multilabel (540, 3 labels) | accuracy | probabilities | exact_match=True | 0.7852 | 0.7852 | 0.7852 | skipped | 0.7852 |  |  | agree |
| digits multilabel (540, 3 labels) | precision | probabilities |  | error | 0.9129 | skipped | 0.9102 | error |  |  | `average` |
| digits multilabel (540, 3 labels) | precision | probabilities | average='macro' | 0.9129 | 0.9129 | skipped | 0.9129 | 0.9129 |  |  | agree |
| digits multilabel (540, 3 labels) | recall | probabilities |  | error | 0.9169 | skipped | 0.9150 | error |  |  | `average` |
| digits multilabel (540, 3 labels) | recall | probabilities | average='macro' | 0.9169 | 0.9169 | skipped | 0.9169 | 0.9169 |  |  | agree |
| digits multilabel (540, 3 labels) | f1 | probabilities |  | error | 0.9149 | skipped | error | error |  |  | `keras_f1_threshold`, `average` |
| digits multilabel (540, 3 labels) | f1 | probabilities | average='macro' | 0.9149 | 0.9149 | skipped | 0.7218 | 0.9149 |  |  | `keras_f1_threshold` |
| digits multilabel (540, 3 labels) | auroc | probabilities |  | 0.9694 | 0.9694 | skipped | 0.9721 | 0.9694 |  |  | `keras_bins`, `average` |
| digits multilabel (540, 3 labels) | auroc | probabilities | average='macro' | 0.9694 | 0.9694 | skipped | 0.9696 | 0.9694 |  |  | `keras_bins` |
| digits multilabel (540, 3 labels) | average_precision | probabilities |  | 0.9623 | 0.9623 | 0.9623 | 0.9648 | skipped |  |  | `keras_pr`, `average` |
| digits multilabel (540, 3 labels) | average_precision | probabilities | average='macro' | 0.9623 | 0.9623 | 0.9623 | 0.9637 | skipped |  |  | `keras_pr` |
| digits multilabel (540, 3 labels) | f1 | probabilities | average='micro' | 0.9126 | 0.9126 | skipped | 0.7208 | 0.9126 |  |  | `keras_f1_threshold` |
| digits multilabel (540, 3 labels) | f1 | probabilities | average='samples' | 0.8081 | skipped | skipped | skipped | 0.8081 |  |  | agree |
| digits multilabel (540, 3 labels) | f1 | logits | average='macro' | 0.9114 | 0.9149 | skipped | 0.7218 | 0.9114 |  |  | `logits`, `keras_f1_threshold` |
| digits multilabel (540, 3 labels) | auroc | logits | average='macro' | 0.9694 | 0.9694 | skipped | 0.9304 | 0.9694 |  |  | `keras_logits` |
| ADE20K, SegFormer (200 images) | dice | label maps | ignore_index=255, aggregation='dataset' | 0.2844 | 0.2844 |  | skipped | skipped |  | skipped | agree |
| ADE20K, SegFormer (200 images) | dice | label maps | ignore_index=255, aggregation='per_image' | 0.3882 | 0.3882 |  | skipped | skipped |  | 0.5383 | `monai_ignore_empty` |
| ADE20K, SegFormer (200 images) | iou | label maps | ignore_index=255, aggregation='dataset' | 0.2092 | skipped |  | 0.2092 | 0.2092 |  | skipped | agree |
| ADE20K, SegFormer (200 images) | iou | label maps | ignore_index=255, aggregation='per_image' | 0.3350 | 0.3350 |  | 0.3350 | 0.3350 |  | 0.4639 | `monai_ignore_empty` |
| ADE20K, SegFormer (200 images) | iou | label maps | ignore_index=255 | 0.2092 | 0.3350 |  | 0.2092 | 0.2092 |  | 0.4639 | `monai_ignore_empty`, `seg_aggregation` |
| ADE20K, SegFormer (200 images) | iou | label maps (no ignore_index) | aggregation='dataset' | 0.2056 |  |  | 0.2056 | 0.2056 |  |  | agree |

Blank: library not compared on this metric. skipped: the library has no such metric or setting.

## Per-batch averaging vs the whole set

| Data | Metric | Batch size | Whole set | Mean of batches | Batch-size weighted | Batches left out | Findings |
|---|---|---|---|---|---|---|---|
| SST-2, DistilBERT (872) | ece | 32 | 0.0803 | 0.0950 | 0.0936 | 0 of 28 | `batch_average` |
| SST-2, DistilBERT (872) | mcc | 32 | 0.8215 | 0.8204 | 0.8217 | 0 of 28 | `batch_average` |
| digits multilabel (540, 3 labels) | f1 | 32 | 0.9149 | 0.9123 | 0.9122 | 0 of 17 | `batch_average` |

Total run time: 858s.
