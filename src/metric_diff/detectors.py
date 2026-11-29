"""Known causes of metric disagreement.

Each detector knows how to *align* one setting across all libraries (by transforming the
inputs and/or passing an explicit option). metric-diff re-runs every library with the
alignment applied: a cause is only reported as **confirmed** when the libraries then agree.
"""

from __future__ import annotations

import numpy as np

from .backends import DEFAULT_AVERAGE, DEFAULT_AVERAGE_MULTILABEL
from .inputs import LABEL_METRICS, NO_AVERAGE_METRICS, PROBABILITY_METRICS, RANKING_METRICS, Case


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64) - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _rank01(y_pred: np.ndarray) -> np.ndarray:
    """Monotone rescale into (0, 1] (per column for multilabel): rankings unchanged, nothing saturates."""
    from scipy.stats import rankdata

    return rankdata(y_pred, method="average", axis=0) / len(y_pred)


def _fmt_set(values) -> str:
    return "{" + ", ".join(str(int(v)) for v in values) + "}"


class Detector:
    key = ""
    title = ""
    reference: str | None = None
    opts: dict = {}
    requires: str | None = None  # only relevant when this backend is being compared
    # Libraries whose result this cause explains (None = any). Used to pick the best
    # explanation when several alignments reproduce agreement.
    affects: frozenset | None = None

    def relevant(self, case: Case, metric: str) -> bool:
        raise NotImplementedError

    def affected(self, case: Case, metric: str, names) -> set:
        """Libraries whose result this cause changes (for choosing the best explanation)."""
        return set(self.affects) & set(names) if self.affects is not None else set(names)

    def options(self, case: Case, metric: str) -> dict:
        return dict(self.opts)

    def transform(self, y_true, y_pred, case: Case):
        return y_true, y_pred

    def explain(self, case: Case, metric: str, backends: list[str]) -> tuple[str, str]:
        raise NotImplementedError


class PositiveLabel(Detector):
    key = "pos_label"
    title = "Binary labels are not {0, 1}"
    reference = "huggingface/evaluate#869"

    def _labels(self, case):
        labels = np.unique(case.y_true)
        if case.pred_kind == "labels":
            labels = np.union1d(labels, case.y_pred)
        return labels

    def relevant(self, case, metric):
        return case.task == "binary" and not set(self._labels(case).tolist()) <= {0, 1}

    def transform(self, y_true, y_pred, case):
        pos = int(self._labels(case).max())
        y_true = (y_true == pos).astype(np.int64)
        if y_pred.dtype.kind in "iu":
            y_pred = (y_pred == pos).astype(np.int64)
        return y_true, y_pred

    def explain(self, case, metric, backends):
        labels = self._labels(case)
        pos = int(labels.max())
        detail = (
            f"The labels are {_fmt_set(labels)}. sklearn treats 1 as the positive class by "
            "default (pos_label=1), torchmetrics only accepts {0, 1} and raises, and torcheval"
            + (" and Keras do" if "keras" in backends else " does")
            + " not validate the labels and can return impossible values such as F1 > 1. "
            f"To compare like with like, metric-diff mapped {pos} -> 1 and everything else -> 0."
        )
        fix = (
            f"Map the labels to {{0, 1}} before computing any metric: y = (y == {pos}).astype(int). "
            f"In sklearn you can also pass pos_label={pos}; in metric-diff, compare(..., pos_label={pos})."
        )
        return detail, fix


class RowNormalisation(Detector):
    key = "row_sum"
    title = "Class probabilities do not sum to 1"

    def relevant(self, case, metric):
        if not (case.task == "multiclass" and case.pred_kind == "probs"
                and (metric in RANKING_METRICS or metric == "log_loss")):
            return False
        return not np.allclose(case.y_pred.sum(axis=1), 1.0, atol=1e-6)

    def transform(self, y_true, y_pred, case):
        s = y_pred.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return y_true, y_pred / s

    def explain(self, case, metric, backends):
        if metric == "log_loss":
            detail = ("The rows of y_pred are in [0, 1] but do not sum to 1. sklearn's log_loss requires "
                      "probabilities that sum to 1 and raises; Keras divides each row by its sum first.")
        else:
            detail = (
                "The rows of y_pred are in [0, 1] but do not sum to 1. sklearn requires probabilities "
                "that sum to 1 for multiclass AUROC and raises; torch libraries accept them as-is."
            )
        fix = "Normalise each row (p / p.sum(axis=1, keepdims=True)) or use softmax outputs."
        return detail, fix


class Softmax(Detector):
    key = "softmax"
    title = "Multiclass logits vs probabilities"

    def relevant(self, case, metric):
        return (case.task == "multiclass" and case.pred_kind == "logits"
                and (metric in RANKING_METRICS or metric in ("log_loss", "ece")))

    def transform(self, y_true, y_pred, case):
        return y_true, _softmax(y_pred)

    def explain(self, case, metric, backends):
        if metric == "ece":
            detail = ("The scores are logits (values outside [0, 1]). torchmetrics applies softmax before "
                      "taking the top-class confidence; uncertainty-calibration uses the largest raw logit as "
                      "the confidence, which can give an ECE above 1.")
            return detail, "Apply softmax yourself first: torch.softmax(logits, dim=1)."
        if metric == "log_loss":
            detail = ("The scores are logits (values outside [0, 1]). sklearn's log_loss needs "
                      "probabilities and raises; Keras CategoricalCrossentropy treats its input as "
                      "probabilities unless from_logits=True, so it divides by the row sum and clips.")
            fix = ("Apply softmax first (torch.softmax(logits, dim=1)), or use "
                   "keras.metrics.CategoricalCrossentropy(from_logits=True).")
            return detail, fix
        detail = (
            "The scores are logits (values outside [0, 1]). torchmetrics applies softmax "
            "automatically, torcheval ranks the raw logits per class (which changes one-vs-rest "
            "rankings), and sklearn requires probabilities that sum to 1 and raises."
        )
        if "keras" in backends:
            detail += " Keras AUC treats the scores as probabilities and clips them to [0, 1]."
        fix = "Apply softmax yourself before every library: torch.softmax(logits, dim=1)."
        return detail, fix


class BinaryLogits(Detector):
    key = "logits"
    title = "Logits vs probabilities"
    reference = "Lightning-AI/torchmetrics#2329"

    def relevant(self, case, metric):
        return (case.task in ("binary", "multilabel") and case.pred_kind == "logits"
                and metric in LABEL_METRICS)

    def transform(self, y_true, y_pred, case):
        return y_true, _sigmoid(y_pred)

    def explain(self, case, metric, backends):
        detail = (
            "Predictions contain values outside [0, 1], so they look like logits. torchmetrics "
            "detects this and applies sigmoid before thresholding at 0.5. torcheval"
            + (", Keras" if "keras" in backends else "")
            + " and the usual `y_pred >= 0.5` for sklearn threshold the raw logits at 0.5, which "
            "is a probability of about 0.62."
        )
        fix = (
            "Convert to probabilities yourself before every library (torch.sigmoid(logits)), "
            "or threshold logits at 0: y_hat = (logits > 0)."
        )
        return detail, fix


class SigmoidSaturation(Detector):
    affects = frozenset({"torchmetrics", "keras"})
    key = "saturation"
    title = "Large logits saturate when squashed to probabilities"
    reference = "Lightning-AI/torchmetrics#2819"

    def _collapsed(self, case) -> tuple[int, int]:
        raw = len(np.unique(case.y_pred))
        with np.errstate(over="ignore"):
            squashed = 1.0 / (1.0 + np.exp(-case.y_pred.astype(np.float32)))
        return raw, len(np.unique(squashed.astype(np.float32)))

    def relevant(self, case, metric):
        if not (case.task in ("binary", "multilabel") and case.pred_kind == "logits"
                and metric in RANKING_METRICS):
            return False
        raw, squashed = self._collapsed(case)
        return squashed < raw

    def transform(self, y_true, y_pred, case):
        return y_true, _rank01(y_pred)

    def explain(self, case, metric, backends):
        raw, squashed = self._collapsed(case)
        detail = (
            f"torchmetrics applies sigmoid to logits in float32: the {raw} distinct scores collapse "
            f"to {squashed} distinct value{'s' if squashed != 1 else ''} (large logits all become 1.0), "
            "so their ranking is lost "
            f"and {metric} drifts toward 0.5. sklearn and torcheval rank the raw scores."
        )
        if "keras" in backends:
            detail += (" Keras AUC also assumes probabilities and clips values outside [0, 1] "
                       "(use from_logits=True).")
        fix = (
            "For ranking metrics pass the raw scores to sklearn, or rescale monotonically before "
            "torchmetrics, e.g. torch.sigmoid((logits - logits.mean()).double())."
        )
        return detail, fix


def _threshold(case: Case) -> float:
    return case.settings.common.get("threshold", 0.5)


def _thresholds_by_backend(case: Case) -> dict[str, float]:
    return {b: case.settings.value(b, "threshold", 0.5) for b in case.backends}


class ThresholdMismatch(Detector):
    key = "threshold"
    title = "Different decision thresholds"

    def relevant(self, case, metric):
        if not (case.task in ("binary", "multilabel") and case.pred_kind != "labels"
                and metric in LABEL_METRICS):
            return False
        return len(set(_thresholds_by_backend(case).values())) > 1

    def options(self, case, metric):
        return {"threshold": _threshold(case)}

    def explain(self, case, metric, backends):
        per = "; ".join(f"{b}: {t}" for b, t in _thresholds_by_backend(case).items())
        detail = f"The libraries turn scores into labels at different thresholds ({per})."
        fix = ("Use the same threshold everywhere (threshold= in torchmetrics/torcheval/Keras, "
               "y_pred >= t for sklearn).")
        return detail, fix


class ThresholdTie(Detector):
    key = "threshold_tie"
    title = "Scores exactly on the decision threshold"

    def _probs(self, case):
        return case.y_pred if case.pred_kind == "probs" else _sigmoid(case.y_pred)

    def relevant(self, case, metric):
        if not (case.task in ("binary", "multilabel") and case.pred_kind != "labels"
                and metric in LABEL_METRICS):
            return False
        return bool(np.any(self._probs(case) == _threshold(case)))

    def transform(self, y_true, y_pred, case):
        return y_true, (self._probs(case) >= _threshold(case)).astype(np.int64)

    def explain(self, case, metric, backends):
        t = _threshold(case)
        k = int(np.sum(self._probs(case) == t))
        detail = (
            f"{k} prediction(s) are exactly {t}. torchmetrics"
            + (" and Keras count" if "keras" in backends else " counts")
            + f" a sample as positive when score > {t}, torcheval when score >= {t} "
            f"(and so does `y_pred >= {t}` for sklearn)."
        )
        fix = f"Threshold explicitly yourself, y_hat = (scores >= {t}), and pass labels to every library."
        return detail, fix


class BinaryAverage(Detector):
    key = "binary_average"
    title = "sklearn `average` on binary data"
    requires = "sklearn"

    def relevant(self, case, metric):
        return (case.task == "binary" and metric in ("precision", "recall", "f1")
                and case.settings.value("sklearn", "average") is not None)

    def options(self, case, metric):
        return {"average": None}

    def explain(self, case, metric, backends):
        avg = case.settings.value("sklearn", "average")
        extra = " (micro = plain accuracy)" if avg == "micro" else ""
        detail = (f"With average={avg!r} on binary data, sklearn scores both classes (0 and 1) and "
                  f"averages them{extra}. torchmetrics, torcheval and Keras binary metrics score "
                  "only the positive class.")
        fix = ("For binary data leave sklearn's average at its default 'binary' (choose the positive "
               "class with pos_label), or use the multiclass metrics in every library if you want "
               "both classes averaged.")
        return detail, fix


class AbsentClasses(Detector):
    key = "absent_classes"
    title = "Classes that never occur"

    def _present(self, case):
        pred = case.y_pred if case.y_pred.ndim == 1 else case.y_pred.argmax(axis=1)
        return np.union1d(case.y_true, pred)

    def relevant(self, case, metric):
        return (case.task == "multiclass" and metric in ("precision", "recall", "f1")
                and case.settings.explicit_classes and len(self._present(case)) < case.num_classes)

    def transform(self, y_true, y_pred, case):
        present = self._present(case)
        index = np.full(case.num_classes, -1, dtype=np.int64)
        index[present] = np.arange(len(present))
        y_true = index[y_true]
        y_pred = index[y_pred] if y_pred.ndim == 1 else y_pred[:, present]
        return y_true, y_pred

    def options(self, case, metric):
        return {"num_classes": len(self._present(case))}

    def explain(self, case, metric, backends):
        absent = sorted(set(range(case.num_classes)) - set(self._present(case).tolist()))
        counted = ["sklearn (labels=range(num_classes))"] + (["Keras"] if "keras" in backends else [])
        detail = (f"num_classes={case.num_classes}, but class(es) {absent} appear in neither y_true "
                  f"nor y_pred. {' and '.join(counted)} count them as 0 in the average; torchmetrics "
                  "and torcheval leave them out.")
        fix = ("Decide whether unseen classes should count. To leave them out, pass only the classes "
               "that occur (sklearn labels=[...]); to count them, compute per-class scores "
               "(average=None) and average them yourself.")
        return detail, fix


class KerasLogits(Detector):
    affects = frozenset({"keras"})
    key = "keras_logits"
    title = "Keras AUC expects probabilities"
    requires = "keras"

    def relevant(self, case, metric):
        return (case.task in ("binary", "multilabel") and case.pred_kind == "logits"
                and metric in RANKING_METRICS)

    def transform(self, y_true, y_pred, case):
        return y_true, _rank01(y_pred)

    def explain(self, case, metric, backends):
        detail = ("The scores are logits (values outside [0, 1]). keras.metrics.AUC treats its "
                  "input as probabilities, so values outside [0, 1] are clipped and their ranking "
                  "is lost. sklearn, torchmetrics and torcheval handle raw scores.")
        fix = "Pass from_logits=True: keras.metrics.AUC(from_logits=True), or apply sigmoid first."
        return detail, fix


class KerasThresholdBins(Detector):
    affects = frozenset({"keras"})
    key = "keras_bins"
    title = "Keras approximates AUC with 200 thresholds"
    requires = "keras"
    opts = {"exact_thresholds": True}

    def relevant(self, case, metric):
        return metric in RANKING_METRICS

    def explain(self, case, metric, backends):
        detail = ("keras.metrics.AUC estimates the curve from num_thresholds=200 evenly spaced "
                  "thresholds; the other libraries use every distinct score, so Keras is off by "
                  "a small, data-dependent amount.")
        fix = ("Raise num_thresholds (e.g. AUC(num_thresholds=2000)), pass the sorted unique scores "
               "as thresholds=..., or report the final number with sklearn.")
        return detail, fix


class KerasPRSummation(Detector):
    affects = frozenset({"keras"})
    key = "keras_pr"
    title = "Keras PR-AUC is not average precision"
    requires = "keras"
    opts = {"exact_thresholds": True, "pr_summation": "majoring"}

    def relevant(self, case, metric):
        return metric == "average_precision"

    def explain(self, case, metric, backends):
        detail = ("keras.metrics.AUC(curve='PR') integrates an interpolated precision-recall curve "
                  "(summation_method='interpolation', 200 thresholds). sklearn, torchmetrics and "
                  "torcheval compute average precision, a step-wise sum, which is a different number.")
        fix = ("Use AUC(curve='PR', summation_method='majoring', thresholds=<sorted unique scores>) "
               "to match average precision, or compute it with sklearn.")
        return detail, fix


class KerasF1Threshold(Detector):
    affects = frozenset({"keras"})
    key = "keras_f1_threshold"
    title = "Keras F1Score has no threshold by default"
    requires = "keras"
    opts = {"threshold": 0.5}

    def relevant(self, case, metric):
        return case.task in ("binary", "multilabel") and metric == "f1"

    def explain(self, case, metric, backends):
        if case.task == "multilabel":
            detail = ("keras.metrics.F1Score(threshold=None) treats the columns as mutually exclusive "
                      "classes and marks only the highest-scoring label of each sample as positive, so "
                      "samples with several labels lose all but one.")
            return detail, "Pass a threshold: keras.metrics.F1Score(threshold=0.5)."
        detail = ("keras.metrics.F1Score(threshold=None) assumes one column per class and marks "
                  "the highest column of each sample as positive. With a single binary column, "
                  "every sample counts as positive.")
        fix = "Pass a threshold: keras.metrics.F1Score(threshold=0.5)."
        return detail, fix


class MapePercent(Detector):
    affects = frozenset({"keras"})
    key = "mape_percent"
    title = "Keras MAPE is a percentage"
    requires = "keras"
    opts = {"mape_fraction": True}

    def relevant(self, case, metric):
        return metric == "mape"

    def explain(self, case, metric, backends):
        detail = ("keras.metrics.MeanAbsolutePercentageError returns a percentage (e.g. 28.0); "
                  "sklearn and torchmetrics return a fraction (0.28).")
        fix = "Divide the Keras value by 100 (or multiply the others by 100) before comparing."
        return detail, fix


class MapeZeroTarget(Detector):
    key = "mape_zero_target"
    title = "MAPE with zero targets"

    def _zeros(self, case):
        yt = case.y_true if case.y_true.ndim == 1 else case.y_true.reshape(len(case.y_true), -1)
        return (yt == 0) if yt.ndim == 1 else (yt == 0).any(axis=1)

    def relevant(self, case, metric):
        return metric == "mape" and bool(self._zeros(case).any())

    def transform(self, y_true, y_pred, case):
        keep = ~self._zeros(case)
        return y_true[keep], y_pred[keep]

    def explain(self, case, metric, backends):
        n = int(self._zeros(case).sum())
        detail = (f"{n} target(s) are exactly 0, so the percentage error divides by zero. Each library "
                  "divides by max(|y|, eps) with a different eps (sklearn about 2.2e-16, torchmetrics "
                  "1.17e-6, Keras 1e-7), so the result is huge and different in every library.")
        fix = ("MAPE is undefined when targets can be 0. Drop those samples, or use a metric that "
               "handles zeros, such as WAPE (sum|y - p| / sum|y|) or symmetric MAPE.")
        return detail, fix


class R2ConstantTarget(Detector):
    affects = frozenset({"torcheval", "evaluate"})
    key = "r2_constant_target"
    title = "R2 with a constant target"
    opts = {"r2_force_finite": True}

    def relevant(self, case, metric):
        if metric != "r2" or not ({"torcheval", "evaluate"} & set(case.backends)):
            return False
        yt = case.y_true if case.y_true.ndim == 2 else case.y_true[:, None]
        return bool(np.any(yt.max(axis=0) == yt.min(axis=0)))

    def explain(self, case, metric, backends):
        inf_libs = " and ".join(b for b in ("torcheval", "evaluate") if b in backends)
        detail = (f"y_true has zero variance, so R2 = 1 - SSE / 0. {inf_libs} return(s) -inf (torcheval "
                  "returns NaN for a perfect prediction); sklearn (force_finite=True), torchmetrics "
                  "and Keras return 0.0 (1.0 if perfect).")
        fix = ("R2 is not meaningful for a constant target: report MSE/MAE instead, or evaluate on a "
               "split where the target varies.")
        return detail, fix


class EvaluateR2Rounding(Detector):
    affects = frozenset({"evaluate"})
    key = "evaluate_r2_rounding"
    title = "evaluate rounds R2 to 3 decimals"
    requires = "evaluate"
    opts = {"round_digits": 3}

    def relevant(self, case, metric):
        return metric == "r2"

    def explain(self, case, metric, backends):
        detail = ("evaluate's r_squared metric rounds its result to 3 decimal places (e.g. 0.959 "
                  "instead of 0.9595); the other libraries return full precision.")
        fix = "Use sklearn.metrics.r2_score when you need more than 3 decimals."
        return detail, fix


class Float32Precision(Detector):
    key = "float32_precision"
    title = "Float32 rounding on large values"
    reference = "Lightning-AI/torchmetrics#3077"

    def _ratio(self, case):
        yt = case.y_true
        spread = max(float(np.std(yt)), float(np.mean(np.abs(case.y_pred - yt))), 1e-300)
        return float(np.max(np.abs(yt))) / spread

    def relevant(self, case, metric):
        return case.task == "regression" and metric != "mape" and self._ratio(case) > 100

    def transform(self, y_true, y_pred, case):
        # Shifting both by the same constant leaves R2, MAE, MSE and RMSE unchanged mathematically.
        c = y_true.mean(axis=0)
        return y_true - c, y_pred - c

    def explain(self, case, metric, backends):
        f32 = [b for b in backends if b != "sklearn"]
        detail = (f"The values are large compared with their spread (max |y| is about {self._ratio(case):.0f}x "
                  f"the spread). {', '.join(f32)} compute in float32, which keeps about "
                  "7 significant digits, so the small differences that decide the metric are lost to "
                  "rounding. sklearn computes in float64.")
        fix = ("Compute in float64 (tensor.double() / dtype='float64'), or subtract a constant such as "
               "the mean of y_true from both y_true and y_pred first; R2, MAE, MSE and RMSE are unchanged.")
        return detail, fix


def _seg_aggregations(case):
    from .segmentation import NATIVE_AGGREGATION

    return {b: case.settings.value(b, "aggregation") or NATIVE_AGGREGATION.get(b, "dataset")
            for b in case.backends}


class SegAggregation(Detector):
    key = "seg_aggregation"
    title = "Per-image vs whole-dataset averaging"
    reference = "Metrics Reloaded (Maier-Hein et al., Nature Methods 2024)"

    def relevant(self, case, metric):
        return case.task == "segmentation" and len(set(_seg_aggregations(case).values())) > 1

    def options(self, case, metric):
        return {"aggregation": case.settings.common.get("aggregation", "per_image")}

    def explain(self, case, metric, backends):
        from .segmentation import DEFAULT_TEXT

        parts = []
        for b, agg in _seg_aggregations(case).items():
            if case.settings.value(b, "aggregation"):
                parts.append(f"{b}: aggregation={agg!r} (your setting)")
            else:
                parts.append(f"{b}: {DEFAULT_TEXT.get(b, agg)}")
        detail = ("The libraries combine images differently: " + "; ".join(parts) + ". A per-image "
                  "average gives every image the same weight (small structures count as much as large "
                  "ones); pooling the dataset weights images by their pixel counts.")
        fix = ("Choose one on purpose and report it: per-image (the usual choice in medical "
               "imaging) or dataset-level (common for semantic segmentation benchmarks). In "
               "torchmetrics set aggregation_level=; sklearn, Keras and evaluate pool unless you "
               "score each image yourself.")
        return detail, fix


class MonaiIgnoreEmpty(Detector):
    affects = frozenset({"monai"})
    key = "monai_ignore_empty"
    title = "MONAI ignores classes whose target is empty"
    requires = "monai"
    opts = {"monai_count_empty_target": True}

    def _cells(self, case):
        axes = tuple(range(1, case.y_true.ndim))
        start = 0 if case.settings.value("monai", "include_background", True) else 1
        return sum(int((~(case.y_true == c).any(axis=axes) & (case.y_pred == c).any(axis=axes)).sum())
                   for c in range(start, case.num_classes))

    def relevant(self, case, metric):
        return case.task == "segmentation" and self._cells(case) > 0

    def explain(self, case, metric, backends):
        n = self._cells(case)
        detail = (f"In {n} (image, class) pair(s) the class is predicted although it is absent from "
                  "the target. With ignore_empty=True (the default) MONAI leaves those out, so the "
                  "false positives cost nothing and the score looks better; the other libraries "
                  f"count them as {metric} = 0.")
        fix = ("Use ignore_empty=False to count them, but note it then scores classes absent from both "
               "target and prediction as 1.0. To match the other libraries, use reduction='none' and "
               "average only the (image, class) pairs where the class occurs.")
        return detail, fix


class SegBackground(Detector):
    key = "seg_background"
    title = "Background class counted differently"

    def _per_backend(self, case):
        return {b: case.settings.value(b, "include_background", True) for b in case.backends}

    def relevant(self, case, metric):
        return case.task == "segmentation" and len(set(self._per_backend(case).values())) > 1

    def options(self, case, metric):
        return {"include_background": case.settings.common.get("include_background", True)}

    def explain(self, case, metric, backends):
        per = "; ".join(f"{b}: {v}" for b, v in self._per_backend(case).items())
        detail = (f"Some libraries include the background class (0) in the average and others don't "
                  f"(include_background: {per}). Background is usually large and easy, so including "
                  "it raises the score.")
        fix = "Use the same include_background everywhere, and say in your results which you used."
        return detail, fix


class ZeroDivisionMismatch(Detector):
    key = "zero_division"
    title = "Different zero_division"

    def _per_backend(self, case):
        return {b: case.settings.value(b, "zero_division", 0) for b in case.backends}

    def relevant(self, case, metric):
        return metric in ("precision", "recall", "f1") and len(set(self._per_backend(case).values())) > 1

    def options(self, case, metric):
        return {"zero_division": case.settings.common.get("zero_division", 0)}

    def explain(self, case, metric, backends):
        per = "; ".join(f"{b}: {v}" for b, v in self._per_backend(case).items())
        detail = (f"When a class has no predicted samples (precision) or no true samples (recall), "
                  f"{metric} is 0/0, and each library fills it with its zero_division value ({per}).")
        fix = ("Use the same zero_division everywhere. torcheval and Keras have no option and always "
               "use 0.")
        return detail, fix


class TopKTies(Detector):
    key = "top_k_ties"
    title = "Tied scores at the top-k cut-off"

    def _k(self, case):
        return case.settings.common.get("top_k") or max(case.settings.values("top_k"))

    def _tied_rows(self, case):
        k = self._k(case)
        s = -np.sort(-case.y_pred, axis=1)  # descending
        return s[:, k - 1] == s[:, k] if k < case.num_classes else np.zeros(len(s), bool)

    def relevant(self, case, metric):
        return (metric == "accuracy" and case.task == "multiclass" and case.y_pred.ndim == 2
                and bool(case.settings.values("top_k")) and bool(self._tied_rows(case).any()))

    def transform(self, y_true, y_pred, case):
        # Break ties deterministically (lower class index first), so every library ranks the same way.
        values = np.unique(y_pred)
        gap = np.diff(values).min() if len(values) > 1 else 1.0
        eps = min(1e-6, gap / (case.num_classes + 1))
        return y_true, y_pred - eps * np.arange(case.num_classes)

    def explain(self, case, metric, backends):
        k = self._k(case)
        n = int(self._tied_rows(case).sum())
        others = [b for b in backends if b != "torchmetrics"]
        detail = (f"{n} sample(s) have tied scores at the top-{k} cut-off. torchmetrics keeps exactly k "
                  "classes using torch.topk, which doesn't specify which tied class wins, and the choice "
                  "differs between platforms (we see different results on Linux and on Windows/macOS). "
                  f"{' and '.join(others).capitalize() if others else 'Other libraries'} count the sample "
                  "as correct if the true class is among the tied scores.")
        fix = ("Top-k accuracy is ambiguous for tied scores: break ties before computing (for example "
               "add tiny noise or use higher-precision scores) so every library, on every platform, "
               "ranks the same way.")
        return detail, fix


class SklearnMultiClass(Detector):
    key = "sklearn_multi_class"
    title = "sklearn multiclass AUROC needs multi_class"
    requires = "sklearn"
    opts = {"multi_class": "ovr"}

    def relevant(self, case, metric):
        # When averaging differs too, the Averaging detector already sets multi_class.
        return (case.task == "multiclass" and metric == "auroc"
                and not Averaging().relevant(case, metric))

    def explain(self, case, metric, backends):
        detail = ("sklearn's roc_auc_score raises on multiclass data unless you choose "
                  "multi_class='ovr' (one-vs-rest, what torchmetrics, torcheval and Keras do) or 'ovo'.")
        fix = "Pass multi_class='ovr' to roc_auc_score." + (" With two score columns (a binary model with a softmax head), give sklearn the "
                    "positive-class column instead: roc_auc_score(y, scores[:, 1])." if case.num_classes == 2 else "")
        return detail, fix


class Averaging(Detector):
    key = "average"
    title = "Different averaging"
    reference = "Lightning-AI/torchmetrics#746, meta-pytorch/torcheval#191"

    def _effective(self, case):
        return {b: case.settings.value(b, "average") for b in case.backends}

    def relevant(self, case, metric):
        if case.task not in ("multiclass", "multilabel"):
            return False
        if metric in NO_AVERAGE_METRICS or metric in PROBABILITY_METRICS:
            return False
        if case.task == "multilabel" and metric == "accuracy":
            return False  # subset vs per-label accuracy has its own detector
        values = set(self._effective(case).values())
        return len(values) > 1 or values == {None}

    def options(self, case, metric):
        common = case.settings.common.get("average")
        if common is not None:
            target = common
        else:  # every library supports micro accuracy, and macro for the rest
            target = "micro" if metric == "accuracy" and case.task == "multiclass" else "macro"
        return {"average": target, "multi_class": "ovr"}

    def explain(self, case, metric, backends):
        lines = []
        table = DEFAULT_AVERAGE_MULTILABEL if case.task == "multilabel" else DEFAULT_AVERAGE
        for b, v in self._effective(case).items():
            if v is not None:
                lines.append(f"{b}: average={v!r} (your setting)")
            elif metric in table.get(b, {}):
                lines.append(f"{b}: {table[b][metric]}")
        what = "per-label" if case.task == "multilabel" else "per-class"
        detail = f"The libraries average {what} scores differently: " + "; ".join(lines) + "."
        fix = 'Pass the same averaging explicitly to every library, e.g. average="macro" (or "micro").'
        if metric == "accuracy":
            fix += " Macro accuracy in sklearn is balanced_accuracy_score."
        if "keras" in backends and metric in ("precision", "recall") and case.task == "multiclass":
            fix += " In Keras use top_k=1 so the predicted class is the argmax."
        if "keras" in backends and case.task == "multilabel" and metric in RANKING_METRICS:
            fix += " In Keras use AUC(multi_label=True, num_labels=...) for the macro average."
        if metric == "auroc":
            fix += ' sklearn also needs multi_class="ovr".' + (" With two score columns (a binary model with a softmax head), give sklearn the "
                    "positive-class column instead: roc_auc_score(y, scores[:, 1])." if case.num_classes == 2 else "")
        return detail, fix


def _label_sets(case: Case) -> list[np.ndarray]:
    """The predicted labels under each library's convention (>= or > the threshold)."""
    p = case.y_pred
    if case.pred_kind == "labels":
        return [p]
    if case.task == "multiclass":
        return [p.argmax(axis=1)]
    probs = p if case.pred_kind == "probs" else _sigmoid(p)
    t = _threshold(case)
    return [(probs >= t).astype(np.int64), (probs > t).astype(np.int64)]


class ProbabilityLogits(Detector):
    key = "probability_logits"
    title = "Logits where probabilities are expected"

    def relevant(self, case, metric):
        return case.task == "binary" and case.pred_kind == "logits" and metric in PROBABILITY_METRICS

    def transform(self, y_true, y_pred, case):
        return y_true, _sigmoid(y_pred)

    def explain(self, case, metric, backends):
        if metric == "ece":
            detail = ("The scores are logits (values outside [0, 1]), but ECE compares confidences with "
                      "accuracy. torchmetrics applies sigmoid first; uncertainty-calibration uses the raw values "
                      "as confidences, which can give an ECE above 1.")
            return detail, "Apply sigmoid yourself before computing ECE: torch.sigmoid(logits)."
        detail = (f"The scores are logits (values outside [0, 1]), but {metric} is defined on probabilities. "
                  "sklearn raises")
        detail += (", and Keras BinaryCrossentropy clips them to [1e-7, 1 - 1e-7] unless from_logits=True."
                   if "keras" in backends else ".")
        fix = ("Apply sigmoid first (torch.sigmoid(logits)), or use "
               "keras.metrics.BinaryCrossentropy(from_logits=True).")
        return detail, fix


_KERAS_EPS = 1e-7
# Keras clips in float32, where 1 - 1e-7 rounds to 0.99999988.
_KERAS_LO, _KERAS_HI = float(np.float32(_KERAS_EPS)), float(np.float32(1 - _KERAS_EPS))


class LogLossClipping(Detector):
    key = "log_loss_clipping"
    title = "Probabilities of exactly 0 or 1"
    requires = "keras"

    def _probs(self, case):
        p = case.y_pred.astype(np.float64)
        if case.task == "multiclass" and p.ndim == 1:
            p = np.eye(case.num_classes)[case.y_pred]
        return p

    def _n(self, case) -> int:
        p = self._probs(case)
        return int(np.sum((p < _KERAS_EPS) | (p > 1 - _KERAS_EPS)))

    def relevant(self, case, metric):
        return metric == "log_loss" and case.pred_kind != "logits" and self._n(case) > 0

    def transform(self, y_true, y_pred, case):
        p = y_pred.astype(np.float64)
        if case.task == "multiclass" and p.ndim == 1:
            p = np.eye(case.num_classes)[y_pred]
        return y_true, np.clip(p, _KERAS_LO, _KERAS_HI)

    def explain(self, case, metric, backends):
        detail = (f"{self._n(case)} predicted probabilities are 0 or 1 (or within 1e-7 of them), and "
                  "log(0) is infinite, so every library clips: sklearn to about 2.2e-16 (float64 machine "
                  "epsilon), Keras to 1e-7. One confident wrong prediction then costs 36.0 in sklearn "
                  "but 16.1 in Keras, so the averages differ.")
        if case.pred_kind == "labels":
            detail += " Here y_pred are hard labels, which are all 0 or 1."
        fix = ("Log loss is meant for probabilities: pass the model's probabilities, not rounded labels. "
               "If you need the same number everywhere, clip first: np.clip(p, 1e-7, 1 - 1e-7).")
        return detail, fix


def _confidences(case: Case) -> np.ndarray:
    """What ECE bins: the positive-class probability (binary) or the top-class probability."""
    p = case.y_pred.astype(np.float64)
    if case.task == "multiclass":
        p = np.eye(case.num_classes)[case.y_pred] if p.ndim == 1 else p
        return p.max(axis=1)
    return p


def _n_bins(case: Case) -> int:
    return case.settings.common.get("n_bins", 15)


def _float32_edges(n_bins: int) -> np.ndarray:
    """torchmetrics' bin boundaries: torch.linspace(0, 1, n_bins + 1) in float32."""
    return np.linspace(0, 1, n_bins + 1, dtype=np.float32).astype(np.float64)


class EceBinEdges(Detector):
    key = "ece_bin_edges"
    title = "Confidences exactly on a bin edge"

    def _on_edge(self, case):
        conf = _confidences(case)
        edges = _float32_edges(_n_bins(case))[1:-1]
        return np.any(np.abs(conf[:, None] - edges[None, :]) < 1e-7, axis=1)

    def relevant(self, case, metric):
        return (metric == "ece" and case.pred_kind != "logits"
                and {"torchmetrics", "uncertainty_calibration"} <= set(case.backends)
                and bool(self._on_edge(case).any()))

    def transform(self, y_true, y_pred, case):
        # Move each on-edge confidence one float32 step above the edge: every library then puts it in
        # the upper bin, and the value changes by about 6e-8.
        p = y_pred.astype(np.float64)
        if case.task == "multiclass" and p.ndim == 1:
            p = np.eye(case.num_classes)[y_pred]
        edges = _float32_edges(_n_bins(case))[1:-1]
        conf = p if p.ndim == 1 else p.max(axis=1)
        new = conf.copy()
        for e in edges:
            on = np.abs(conf - e) < 1e-7
            new[on] = float(np.nextafter(np.float32(e), np.float32(2)))
        if p.ndim == 1:
            return y_true, new
        p = p.copy()
        p[np.arange(len(p)), p.argmax(axis=1)] = new
        return y_true, p

    def explain(self, case, metric, backends):
        n, bins = int(self._on_edge(case).sum()), _n_bins(case)
        detail = (f"{n} confidence(s) fall exactly on an edge between two of the {bins} bins (e.g. 0.5 or "
                  "0.6). torchmetrics puts such a value in the upper bin (bins [a, b)); uncertainty-calibration "
                  "puts it in the lower one (bins (a, b]), so the bins average different samples. Rounded "
                  "probabilities and small datasets hit edges often.")
        fix = ("ECE depends on the binning: report the library and n_bins, or use more precise probabilities. "
               "A binning-free alternative such as the Brier score avoids the problem.")
        return detail, fix


class EceBins(Detector):
    key = "ece_n_bins"
    title = "Different number of bins"

    def _per_backend(self, case):
        return {b: case.settings.value(b, "n_bins", 15) for b in case.backends}

    def relevant(self, case, metric):
        return metric == "ece" and len(set(self._per_backend(case).values())) > 1

    def options(self, case, metric):
        return {"n_bins": _n_bins(case)}

    def explain(self, case, metric, backends):
        per = "; ".join(f"{b}: {v}" for b, v in self._per_backend(case).items())
        detail = (f"ECE averages |confidence - accuracy| over bins, and the libraries were called with "
                  f"different numbers of bins ({per}). Both default to 15.")
        return detail, "Use the same n_bins everywhere and report it with the ECE."


class MccDegenerate(Detector):
    affects = frozenset({"torchmetrics"})
    key = "mcc_single_class"
    title = "MCC when everything is one class"
    opts = {"mcc_degenerate_zero": True}

    def relevant(self, case, metric):
        if metric != "mcc" or "torchmetrics" not in case.backends:
            return False
        classes = np.unique(case.y_true)
        return len(classes) == 1 and any(set(np.unique(p).tolist()) == {int(classes[0])}
                                         for p in _label_sets(case))

    def explain(self, case, metric, backends):
        c = int(np.unique(case.y_true)[0])
        detail = (f"Every target and every prediction is class {c}, so MCC is 0/0 (undefined). sklearn"
                  + (" and evaluate return" if "evaluate" in backends else " returns")
                  + " 0.0; torchmetrics returns 1.0, a perfect score.")
        fix = ("MCC says nothing when only one class occurs: evaluate on data that contains both "
               "classes, or report the metric as undefined for this split.")
        return detail, fix


class BalancedAccuracyAbsent(Detector):
    affects = frozenset({"torchmetrics"})
    key = "balanced_accuracy_absent"
    title = "Predicted classes that never occur in y_true"
    opts = {"balanced_true_classes_only": True}

    def _extra(self, case) -> list[int]:
        true = set(np.unique(case.y_true).tolist())
        pred = set().union(*(set(np.unique(p).tolist()) for p in _label_sets(case)))
        return sorted(pred - true)

    def relevant(self, case, metric):
        return (metric == "balanced_accuracy" and "torchmetrics" in case.backends
                and bool(self._extra(case)))

    def explain(self, case, metric, backends):
        extra = self._extra(case)
        others = " and ".join(b for b in ("sklearn", "torcheval") if b in backends) or "sklearn"
        detail = (f"Class(es) {extra} are predicted but never occur in y_true. {others} average the recall "
                  "of the classes in y_true only (sklearn warns); torchmetrics' macro accuracy also counts "
                  "each predicted-only class, with recall 0, which lowers the score.")
        fix = ("Balanced accuracy is defined over the true classes. In torchmetrics compute "
               "average='none' and average the classes that occur in y_true.")
        return detail, fix


_EXACT_MATCH_DEFAULT = {"sklearn": True, "evaluate": True, "torcheval": True,
                        "torchmetrics": False, "keras": False}


class MultilabelAccuracyKind(Detector):
    key = "multilabel_accuracy"
    title = "Subset accuracy vs per-label accuracy"

    def _effective(self, case):
        return {b: case.settings.value(b, "exact_match", _EXACT_MATCH_DEFAULT.get(b, True))
                for b in case.backends}

    def relevant(self, case, metric):
        return (case.task == "multilabel" and metric == "accuracy"
                and len(set(self._effective(case).values())) > 1)

    def options(self, case, metric):
        return {"exact_match": case.settings.common.get("exact_match", True)}

    def explain(self, case, metric, backends):
        eff = self._effective(case)
        subset = [b for b, v in eff.items() if v]
        per = [b for b, v in eff.items() if not v]
        detail = ("On multilabel data 'accuracy' means two different things. Subset (exact-match) accuracy "
                  "counts a sample as correct only if every label is right"
                  + (f" ({', '.join(subset)})" if subset else "")
                  + "; per-label accuracy scores every (sample, label) cell separately"
                  + (f" ({', '.join(per)})" if per else "")
                  + f". With {case.num_classes} labels the per-label number is usually much higher.")
        fix = ("Say which one you report. Subset: sklearn accuracy_score, torchmetrics MultilabelExactMatch, "
               "torcheval criteria='exact_match'. Per label: 1 - sklearn hamming_loss, torchmetrics "
               "MultilabelAccuracy, Keras BinaryAccuracy, torcheval criteria='hamming'.")
        return detail, fix


class MultilabelSingleClassLabel(Detector):
    affects = frozenset({"sklearn", "torchmetrics", "keras", "evaluate"})
    key = "multilabel_single_class_label"
    title = "Labels with only one class in y_true"

    def _cols(self, case) -> list[int]:
        s = case.y_true.sum(axis=0)
        return [int(i) for i in np.where((s == 0) | (s == len(case.y_true)))[0]]

    def relevant(self, case, metric):
        cols = self._cols(case) if case.task == "multilabel" else []
        return metric == "auroc" and 0 < len(cols) < case.num_classes - 1

    def transform(self, y_true, y_pred, case):
        keep = [i for i in range(case.num_classes) if i not in self._cols(case)]
        return y_true[:, keep], y_pred[:, keep]

    def options(self, case, metric):
        return {"num_classes": case.num_classes - len(self._cols(case))}

    def explain(self, case, metric, backends):
        cols = self._cols(case)
        detail = (f"Label column(s) {cols} contain only negatives (or only positives) in y_true, so their "
                  "AUROC is undefined. sklearn returns NaN for them, which makes the average NaN; "
                  "torchmetrics" + (" and Keras count" if "keras" in backends else " counts")
                  + " them as 0, which pulls the average down.")
        fix = ("Average only the labels that have both positives and negatives (score the others "
               "separately, or not at all), or evaluate on a split where every label occurs.")
        return detail, fix


class SegIgnoreIndex(Detector):
    key = "seg_ignore_index"
    title = "Ignored pixels handled differently"

    def _per_backend(self, case):
        return {b: case.settings.value(b, "ignore_index") for b in case.backends}

    def relevant(self, case, metric):
        return case.task == "segmentation" and len(set(self._per_backend(case).values())) > 1

    def options(self, case, metric):
        common = case.settings.common.get("ignore_index")
        if common is None:
            common = next(v for v in self._per_backend(case).values() if v is not None)
        return {"ignore_index": common}

    def explain(self, case, metric, backends):
        per = "; ".join(f"{b}: {v if v is not None else 'none'}" for b, v in self._per_backend(case).items())
        detail = ("Some libraries leave out the pixels labelled with the ignore index and others score them "
                  f"as a class, or fail on them (ignore_index: {per}).")
        fix = ("Use the same ignore label everywhere: keras.metrics.MeanIoU(ignore_class=...), evaluate "
               "mean_iou(ignore_index=...), MONAI DiceMetric(ignore_index=...); for sklearn and "
               "torchmetrics, drop or mask those pixels first.")
        return detail, fix


# Order matters: transforms are applied in this order when combined.
DETECTORS: list[Detector] = [
    PositiveLabel(),
    MultilabelSingleClassLabel(),
    RowNormalisation(),
    Softmax(),
    ProbabilityLogits(),
    LogLossClipping(),
    EceBinEdges(),
    EceBins(),
    SigmoidSaturation(),
    KerasLogits(),
    BinaryLogits(),
    ThresholdMismatch(),
    ThresholdTie(),
    KerasF1Threshold(),
    KerasPRSummation(),
    KerasThresholdBins(),
    BinaryAverage(),
    AbsentClasses(),
    SegIgnoreIndex(),
    SegBackground(),
    MonaiIgnoreEmpty(),
    SegAggregation(),
    MapeZeroTarget(),
    MapePercent(),
    R2ConstantTarget(),
    EvaluateR2Rounding(),
    Float32Precision(),
    ZeroDivisionMismatch(),
    TopKTies(),
    MccDegenerate(),
    BalancedAccuracyAbsent(),
    MultilabelAccuracyKind(),
    SklearnMultiClass(),
    Averaging(),
]


def notes_for(case: Case, metric: str) -> list[str]:
    """Observations worth showing even when they don't cause a mismatch."""
    if case.task == "text":
        from .text import notes

        return notes(case, metric)
    if case.task == "ranking":
        from .ranking import notes

        return notes(case, metric)
    notes = []
    if case.task == "segmentation":
        if 255 in case.y_true and not case.settings.values("ignore_index"):
            notes.append("y_true contains label 255, which usually marks pixels to ignore ('void'); "
                         "pass ignore_index=255 if that is what it means here.")
        if "torchmetrics" in case.backends:
            from .segmentation import _torchmetrics, torchmetrics_default_format

            wrong = torchmetrics_default_format(metric, case.y_true, case.y_pred, case.num_classes)
            try:
                right = _torchmetrics(metric, case.y_true, case.y_pred, case.num_classes, {})
            except Exception:
                right = None
            if wrong is not None and right is not None and abs(wrong - right) > 1e-6:
                notes.append(f"torchmetrics expects one-hot masks by default: passing these label maps "
                             f"without input_format='index' silently gives {wrong:.4f} instead of {right:.4f}.")
        return notes
    if case.task == "regression":
        if metric == "r2" and case.n_samples < 2:
            notes.append("R2 needs at least 2 samples.")
        return notes
    if case.task == "multilabel":
        rows = case.y_true.sum(axis=1)
        if np.all(rows == 1):
            notes.append("Every row of y_true has exactly one 1, so it looks one-hot encoded. If each "
                         "sample has exactly one class, pass y_true.argmax(axis=1) to compare multiclass "
                         "metrics instead.")
        empty = [int(i) for i in np.where(case.y_true.sum(axis=0) == 0)[0]]
        if empty:
            notes.append(f"Label column(s) {empty} have no positives in y_true; macro averages depend on "
                         "how each library scores them.")
    if metric in PROBABILITY_METRICS and case.pred_kind == "labels":
        notes.append(f"y_pred are hard labels; {metric} is meant for predicted probabilities.")
    if metric in LABEL_METRICS and case.pred_kind != "labels" and not case.settings.values("top_k"):
        if case.task in ("binary", "multilabel"):
            t = case.settings.value("sklearn", "threshold", 0.5)
            notes.append(f"sklearn has no threshold argument: metric-diff used `y_pred >= {t}`, "
                         "as most users do.")
        else:
            notes.append("sklearn needs labels: metric-diff used the argmax of the scores, as most users do.")
    if case.task == "multiclass":
        missing = sorted(set(range(case.num_classes)) - set(np.unique(case.y_true).tolist()))
        if missing:
            notes.append(f"Class(es) {missing} never appear in y_true; macro averages depend on "
                         "whether a library counts absent classes.")
    if metric in RANKING_METRICS and len(np.unique(case.y_true)) < 2:
        notes.append(f"y_true contains a single class, so {metric} is undefined.")
    return notes
