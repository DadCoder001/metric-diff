"""Adapters that call each metric library the way a user would.

Every backend receives already-prepared numpy arrays:

* ``y_true``: int64 labels
* ``y_pred``: int64 labels (1-D) or float scores (1-D binary, 2-D multiclass)

``opts`` holds settings that metric-diff aligns while looking for a cause.
An empty ``opts`` means "call the library with its own defaults". Known keys:

* ``average``: averaging for multiclass metrics
* ``threshold``: decision threshold for binary label metrics
* ``multi_class``: sklearn multiclass AUROC strategy
* ``exact_thresholds``: Keras AUC uses every distinct score as a threshold (not 200 bins)
* ``pr_summation``: Keras PR-AUC summation method ("majoring" equals average precision)
"""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from typing import Callable

import numpy as np

from .inputs import LABEL_METRICS, NO_AVERAGE_METRICS, PROBABILITY_METRICS

# What each library does when you don't pass `average` (multiclass).
# Used in explanations; tests check it against the installed versions.
DEFAULT_AVERAGE: dict[str, dict[str, str]] = {
    "sklearn": {
        "accuracy": "micro (accuracy_score has no `average`)",
        "precision": "'binary' (raises an error on multiclass data)",
        "recall": "'binary' (raises an error on multiclass data)",
        "f1": "'binary' (raises an error on multiclass data)",
        "auroc": "'macro', but multi_class='raise' (raises an error on multiclass data)",
        "average_precision": "'macro'",
    },
    "torchmetrics": {
        "accuracy": "'macro' (macro accuracy = sklearn balanced_accuracy_score)",
        "precision": "'macro'",
        "recall": "'macro'",
        "f1": "'macro'",
        "auroc": "'macro'",
        "average_precision": "'macro'",
    },
    "torcheval": {
        "accuracy": "'micro'",
        "precision": "'micro'",
        "recall": "'micro'",
        "f1": "'micro'",
        "auroc": "'macro'",
        "average_precision": "'macro'",
    },
    "keras": {
        "accuracy": "micro (CategoricalAccuracy)",
        "precision": "Precision() thresholds every class column at 0.5 like multi-label data, not argmax",
        "recall": "Recall() thresholds every class column at 0.5 like multi-label data, not argmax",
        "f1": "F1Score(average=None) returns one score per class",
        "auroc": "AUC() flattens all classes into one binary problem (micro), using 200 thresholds",
        "average_precision": "AUC(curve='PR') flattens all classes into one binary problem",
    },
    "evaluate": {
        "accuracy": "micro (wraps sklearn accuracy_score)",
        "precision": "'binary' (wraps sklearn; raises an error on multiclass data)",
        "recall": "'binary' (wraps sklearn; raises an error on multiclass data)",
        "f1": "'binary' (wraps sklearn; raises an error on multiclass data)",
        "auroc": "needs evaluate.load('roc_auc', 'multiclass') and multi_class='ovr'",
        "average_precision": "no such metric",
    },
}
DEFAULT_AVERAGE["torchmetrics"]["specificity"] = "'macro'"

# The same for multilabel data (one column per label).
DEFAULT_AVERAGE_MULTILABEL: dict[str, dict[str, str]] = {
    "sklearn": {
        "precision": "'binary' (raises an error on multilabel data)",
        "recall": "'binary' (raises an error on multilabel data)",
        "f1": "'binary' (raises an error on multilabel data)",
        "auroc": "'macro'",
        "average_precision": "'macro'",
    },
    "torchmetrics": {m: "'macro'" for m in ("precision", "recall", "f1", "auroc", "average_precision")},
    "torcheval": {"average_precision": "'macro'"},
    "keras": {
        "precision": "Precision() pools every (sample, label) cell into one count (micro)",
        "recall": "Recall() pools every (sample, label) cell into one count (micro)",
        "f1": "F1Score() returns one score per label (average=None)",
        "auroc": "AUC() flattens all labels into one binary problem (micro); multi_label=True gives macro",
        "average_precision": "AUC(curve='PR') flattens all labels into one binary problem (micro)",
    },
    "evaluate": {
        "precision": "'binary' (wraps sklearn; raises an error on multilabel data)",
        "recall": "'binary' (wraps sklearn; raises an error on multilabel data)",
        "f1": "'binary' (wraps sklearn; raises an error on multilabel data)",
        "auroc": "'macro'",
    },
}

_ALL3 = {"micro", "macro", "weighted"}
# Which `average` values each library accepts for multiclass data (checked by a test).
SUPPORTED_AVERAGES: dict[str, dict[str, set[str]]] = {
    "sklearn": {"accuracy": {"micro", "macro"}, "precision": _ALL3, "recall": _ALL3, "f1": _ALL3,
                "auroc": _ALL3, "average_precision": _ALL3},
    "torchmetrics": {"accuracy": _ALL3, "precision": _ALL3, "recall": _ALL3, "f1": _ALL3,
                     "auroc": {"macro", "weighted"}, "average_precision": {"macro", "weighted"}},
    "torcheval": {"accuracy": {"micro", "macro"}, "precision": _ALL3, "recall": _ALL3, "f1": _ALL3,
                  "auroc": {"macro"}, "average_precision": {"macro"}},
    "keras": {"accuracy": {"micro"}, "precision": {"micro", "macro"}, "recall": {"micro", "macro"},
              "f1": _ALL3, "auroc": {"macro"}, "average_precision": {"macro"}},
    "evaluate": {"accuracy": {"micro"}, "precision": _ALL3, "recall": _ALL3, "f1": _ALL3,
                 "auroc": _ALL3},
}
SUPPORTED_AVERAGES["torchmetrics"]["specificity"] = _ALL3

_ALL4 = _ALL3 | {"samples"}
SUPPORTED_AVERAGES_MULTILABEL: dict[str, dict[str, set[str]]] = {
    "sklearn": {"precision": _ALL4, "recall": _ALL4, "f1": _ALL4, "auroc": _ALL4, "average_precision": _ALL4},
    "torchmetrics": {"precision": _ALL3, "recall": _ALL3, "f1": _ALL3, "auroc": _ALL3,
                     "average_precision": _ALL3},
    "torcheval": {"average_precision": {"macro"}},
    "keras": {"precision": {"micro", "macro"}, "recall": {"micro", "macro"}, "f1": _ALL3,
              "auroc": {"micro", "macro"}, "average_precision": {"micro", "macro"}},
    "evaluate": {"precision": _ALL4, "recall": _ALL4, "f1": _ALL4, "auroc": _ALL4},
}

_TORCH_NAMES = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1Score", "auroc": "AUROC", "mcc": "MatthewsCorrCoef", "cohen_kappa": "CohenKappa",
    "specificity": "Specificity",
}
_TM_FUNCTIONS = {"f1": "f1_score", "mcc": "matthews_corrcoef"}

TASKS = ("classification", "regression", "segmentation")  # "text": opt-in per library

_NAMES = {"mcc": "MCC", "cohen_kappa": "Cohen's kappa", "balanced_accuracy": "balanced accuracy",
          "specificity": "specificity", "brier": "Brier score", "log_loss": "log loss",
          "ece": "calibration error (ECE)"}

# Libraries compared on some metrics only (left out of other reports instead of shown as skipped).
ONLY_METRICS: dict[str, tuple[str, ...]] = {"uncertainty_calibration": ("ece",)}


def task_family(task: str) -> str:
    return "classification" if task in ("binary", "multiclass", "multilabel") else task


def _has_no(lib: str, metric: str) -> str:
    return f"{lib} has no {_NAMES.get(metric, metric)} metric"


class Backend:
    name: str = ""
    module: str = ""
    tasks: tuple = TASKS  # which kinds of metrics this library is compared on by default

    def available(self) -> bool:
        return importlib.util.find_spec(self.module) is not None

    def compute(self, metric: str, task: str, y_true: np.ndarray, y_pred: np.ndarray,
                num_classes: int, opts: dict) -> float:
        raise NotImplementedError

    def stateful(self, metric: str, task: str, num_classes: int, opts: dict):
        """Return an object with ``update(y_true, y_pred)`` and ``compute() -> float``,
        or None if the library has no accumulating metric objects."""
        return None

    def unsupported(self, metric: str, task: str, opts: dict) -> str | None:
        """Why this library can't honour a requested setting (beyond `average`), or None."""
        return None

    def version(self) -> str:
        try:
            from importlib.metadata import version

            return version({"sklearn": "scikit-learn"}.get(self.module, self.module))
        except Exception:  # pragma: no cover
            return "?"


class SklearnBackend(Backend):
    """scikit-learn, the reference implementation.

    sklearn's label metrics need hard labels, so scores are turned into labels the way most
    users do it: ``y_pred >= threshold`` (default 0.5) for binary, ``argmax`` for multiclass.
    """

    name = "sklearn"
    tasks = TASKS + ("ranking",)
    module = "sklearn"

    def compute(self, metric, task, y_true, y_pred, num_classes, opts):
        import sklearn.metrics as skm

        if task == "regression":
            if metric == "rmse":
                return float(np.sqrt(skm.mean_squared_error(y_true, y_pred)))
            fn = {"r2": skm.r2_score, "mae": skm.mean_absolute_error, "mse": skm.mean_squared_error,
                  "mape": skm.mean_absolute_percentage_error}[metric]
            return float(fn(y_true, y_pred))

        avg = opts.get("average")
        if task == "multilabel":
            return _sklearn_multilabel(metric, y_true, y_pred, opts)
        if metric == "ece":
            raise ValueError("sklearn has no ECE")
        if metric in PROBABILITY_METRICS:
            # Binary: sklearn infers the positive label. Multiclass: labels= so a class missing
            # from y_true doesn't raise (what users add after the first error).
            labels = list(range(num_classes)) if task == "multiclass" else None
            if metric == "brier":
                return float(skm.brier_score_loss(y_true, y_pred, labels=labels))
            return float(skm.log_loss(y_true, y_pred, labels=labels))
        if metric == "accuracy" and opts.get("top_k"):
            return float(skm.top_k_accuracy_score(y_true, y_pred, k=opts["top_k"],
                                                  labels=list(range(num_classes))))
        if metric in LABEL_METRICS:
            if y_pred.dtype.kind == "f":
                if y_pred.ndim == 1:
                    y_pred = (y_pred >= opts.get("threshold", 0.5)).astype(np.int64)
                else:
                    y_pred = y_pred.argmax(axis=1)
            zd = opts.get("zero_division", 0)  # sklearn's default "warn" behaves as 0
            zd = np.nan if zd == "nan" else zd
            if metric == "accuracy":
                if avg in (None, "micro"):
                    return float(skm.accuracy_score(y_true, y_pred))
                if avg == "macro":
                    return float(skm.balanced_accuracy_score(y_true, y_pred))
                raise ValueError(f"sklearn has no accuracy with average={avg!r}")
            if metric == "mcc":
                return float(skm.matthews_corrcoef(y_true, y_pred))
            if metric == "cohen_kappa":
                return float(skm.cohen_kappa_score(y_true, y_pred, weights=opts.get("weights")))
            if metric == "balanced_accuracy":
                return float(skm.balanced_accuracy_score(y_true, y_pred))
            if metric == "specificity":  # binary only: the recall of the negative class
                return float(skm.recall_score(y_true, y_pred, pos_label=0, zero_division=zd))
            fn = {"precision": skm.precision_score, "recall": skm.recall_score,
                  "f1": skm.f1_score}[metric]
            kw = {"average": avg} if avg else {}
            if task == "multiclass" and opts.get("explicit_classes"):
                kw["labels"] = list(range(num_classes))  # how sklearn users say "there are C classes"
            return float(fn(y_true, y_pred, zero_division=zd, **kw))

        if metric == "auroc":
            if task == "binary":
                return float(skm.roc_auc_score(y_true, y_pred))
            if num_classes == 2 and opts.get("multi_class", "raise") != "raise":
                # Two score columns (a binary model with a softmax head): sklearn wants the
                # positive-class column. One-vs-rest AUROC is the same for both columns.
                return float(skm.roc_auc_score(y_true, y_pred[:, 1]))
            kw = {"average": avg} if avg else {}
            return float(skm.roc_auc_score(
                y_true, y_pred, multi_class=opts.get("multi_class", "raise"),
                labels=list(range(num_classes)), **kw))

        if metric == "average_precision":
            if task == "binary":
                return float(skm.average_precision_score(y_true, y_pred))
            kw = {"average": avg} if avg else {}
            onehot = np.eye(num_classes, dtype=np.int64)[y_true]
            return float(skm.average_precision_score(onehot, y_pred, **kw))

        raise ValueError(metric)  # pragma: no cover

    def unsupported(self, metric, task, opts):
        if opts.get("top_k") and opts.get("average") not in (None, "micro"):
            return "top_k_accuracy_score has no `average` (micro only)"
        if metric == "specificity" and task != "binary":
            return "sklearn has no specificity for multiclass data (recall_score(pos_label=0) is binary only)"
        if metric == "ece":
            return "sklearn has no ECE (calibration_curve gives the reliability curve, not the error)"
        return None


def _sklearn_multilabel(metric, y_true, y_pred, opts):
    import sklearn.metrics as skm

    avg = opts.get("average")
    kw = {"average": avg} if avg else {}
    if metric in LABEL_METRICS:
        if y_pred.dtype.kind == "f":
            y_pred = (y_pred >= opts.get("threshold", 0.5)).astype(np.int64)
        if metric == "accuracy":
            if opts.get("exact_match", True):
                return float(skm.accuracy_score(y_true, y_pred))  # subset accuracy
            return float(1.0 - skm.hamming_loss(y_true, y_pred))
        fn = {"precision": skm.precision_score, "recall": skm.recall_score, "f1": skm.f1_score}[metric]
        zd = opts.get("zero_division", 0)
        return float(fn(y_true, y_pred, zero_division=np.nan if zd == "nan" else zd, **kw))
    if metric == "auroc":
        return float(skm.roc_auc_score(y_true, y_pred, **kw))
    return float(skm.average_precision_score(y_true, y_pred, **kw))


def _tm_binary_labels(preds, threshold):
    """torchmetrics' own binary formatting: sigmoid if outside [0, 1], then preds > threshold."""
    import torch

    if not preds.is_floating_point():
        return preds.long()
    if not bool(torch.all((preds >= 0) & (preds <= 1))):
        preds = preds.sigmoid()
    return (preds > threshold).long()


def _tensors(y_true, y_pred):
    import torch

    target = torch.as_tensor(y_true, dtype=torch.long)
    if y_pred.dtype.kind == "f":
        preds = torch.as_tensor(y_pred, dtype=torch.float32)
    else:
        preds = torch.as_tensor(y_pred, dtype=torch.long)
    return target, preds


def _float_tensors(y_true, y_pred):
    """Regression inputs in float32, the dtype people train and evaluate in."""
    import torch

    return (torch.as_tensor(y_true, dtype=torch.float32),
            torch.as_tensor(y_pred, dtype=torch.float32))


def _torch_kwargs(metric, task, num_classes, opts, lib="torchmetrics"):
    kw = {}
    if task in ("binary", "multilabel"):
        if metric in LABEL_METRICS and "threshold" in opts:
            kw["threshold"] = opts["threshold"]
    if task == "multilabel":
        kw["num_labels"] = num_classes
        if "average" in opts and not (metric == "accuracy" and opts.get("exact_match")):
            kw["average"] = opts["average"]
    elif task == "multiclass":
        kw["num_classes"] = num_classes
        if "average" in opts and metric not in NO_AVERAGE_METRICS:
            kw["average"] = opts["average"]
        if metric == "accuracy" and opts.get("top_k"):
            kw["top_k" if lib == "torchmetrics" else "k"] = opts["top_k"]
    if metric == "cohen_kappa" and opts.get("weights"):
        kw["weights"] = opts["weights"]
    if lib == "torchmetrics" and metric in ("precision", "recall", "f1") and "zero_division" in opts:
        kw["zero_division"] = opts["zero_division"]
    return kw


def _mcc_degenerate(value, y_true, y_pred):
    """sklearn's MCC when y_true and the predictions are all one class: 0.0."""
    labels = np.unique(np.concatenate([np.ravel(y_true), np.ravel(y_pred)]))
    return 0.0 if len(labels) == 1 else value


def _r2_force_finite(value, y_true, y_pred):
    """What sklearn's force_finite=True does for a constant target: 1.0 if perfect, else 0.0."""
    if value != value or value in (float("inf"), float("-inf")):
        return 1.0 if np.allclose(y_true, y_pred) else 0.0
    return value


def _always_zero_division(lib, metric, opts):
    if metric in ("precision", "recall", "f1") and opts.get("zero_division", 0) != 0:
        return f"{lib} has no zero_division setting (always 0)"
    return None


class _TorchStateful:
    """Wraps a torchmetrics / torcheval metric object."""

    def __init__(self, obj, metric, regression=False, prepare=None):
        self.obj, self.metric, self.regression = obj, metric, regression
        self.prepare = prepare  # optional preds conversion (e.g. scores -> labels)

    def update(self, y_true, y_pred):
        if self.regression:
            target, preds = _float_tensors(y_true, y_pred)
            self.obj.update(preds, target)
            return
        target, preds = _tensors(y_true, y_pred)
        if self.metric not in LABEL_METRICS:
            preds = preds.float()
        if self.prepare is not None:
            preds = self.prepare(preds)
        self.obj.update(preds, target)  # both libraries take (preds/input, target)

    def compute(self) -> float:
        return float(self.obj.compute())


class TorchmetricsBackend(Backend):
    name = "torchmetrics"
    module = "torchmetrics"
    tasks = TASKS + ("text", "ranking")

    def compute(self, metric, task, y_true, y_pred, num_classes, opts):
        if task == "regression":
            import torchmetrics.functional as R

            target, preds = _float_tensors(y_true, y_pred)
            if metric == "rmse":
                return float(R.mean_squared_error(preds, target, squared=False))
            fn = {"r2": R.r2_score, "mae": R.mean_absolute_error, "mse": R.mean_squared_error,
                  "mape": R.mean_absolute_percentage_error}[metric]
            return float(fn(preds, target))

        import torchmetrics.functional.classification as F

        target, preds = _tensors(y_true, y_pred)
        if metric not in LABEL_METRICS:
            preds = preds.float()
        if task == "multilabel" and metric == "accuracy" and opts.get("exact_match"):
            return float(F.multilabel_exact_match(preds, target, num_labels=num_classes,
                                                  threshold=opts.get("threshold", 0.5)))
        if metric == "ece":
            kw = {"n_bins": opts["n_bins"]} if "n_bins" in opts else {}
            if task == "binary":
                return float(F.binary_calibration_error(preds, target, **kw))
            return float(F.multiclass_calibration_error(preds, target, num_classes=num_classes, **kw))
        if metric == "balanced_accuracy":  # what torchmetrics users use: macro accuracy
            if task == "binary":
                preds = _tm_binary_labels(preds, opts.get("threshold", 0.5))
            if opts.get("balanced_true_classes_only"):
                per_class = F.multiclass_accuracy(preds, target, num_classes=num_classes, average="none")
                present = np.unique(y_true)
                return float(per_class[present].mean())
            return float(F.multiclass_accuracy(preds, target, num_classes=num_classes, average="macro"))
        name = _TM_FUNCTIONS.get(metric, metric)
        fn = getattr(F, f"{task}_{name}")
        value = float(fn(preds, target, **_torch_kwargs(metric, task, num_classes, opts)))
        if metric == "mcc" and opts.get("mcc_degenerate_zero"):
            labels = (_tm_binary_labels(preds, opts.get("threshold", 0.5)) if task == "binary"
                      else (preds.argmax(dim=1) if preds.ndim == 2 else preds))
            value = _mcc_degenerate(value, y_true, labels.numpy())
        return value

    def stateful(self, metric, task, num_classes, opts):
        if task == "regression":
            import torchmetrics.regression as R

            if metric == "r2":
                obj = R.R2Score()
            elif metric == "rmse":
                obj = R.MeanSquaredError(squared=False)
            else:
                obj = {"mae": R.MeanAbsoluteError, "mse": R.MeanSquaredError,
                       "mape": R.MeanAbsolutePercentageError}[metric]()
            return _TorchStateful(obj, metric, regression=True)

        import torchmetrics.classification as C

        if metric == "ece":
            kw = {"n_bins": opts["n_bins"]} if "n_bins" in opts else {}
            obj = (C.BinaryCalibrationError(**kw) if task == "binary"
                   else C.MulticlassCalibrationError(num_classes=num_classes, **kw))
            return _TorchStateful(obj, metric)
        if metric in PROBABILITY_METRICS:
            return None
        if metric == "balanced_accuracy":
            thr = opts.get("threshold", 0.5)
            prep = (lambda p: _tm_binary_labels(p, thr)) if task == "binary" else None
            return _TorchStateful(C.MulticlassAccuracy(num_classes=num_classes, average="macro"), metric,
                                  prepare=prep)
        if task == "multilabel" and metric == "accuracy" and opts.get("exact_match"):
            obj = C.MultilabelExactMatch(num_labels=num_classes, threshold=opts.get("threshold", 0.5))
            return _TorchStateful(obj, metric)
        cls_name = _TORCH_NAMES.get(metric, "AveragePrecision")
        cls = getattr(C, f"{task.capitalize()}{cls_name}")
        return _TorchStateful(cls(**_torch_kwargs(metric, task, num_classes, opts)), metric)

    def unsupported(self, metric, task, opts):
        if metric in PROBABILITY_METRICS and metric != "ece":
            return _has_no("torchmetrics", metric)
        if opts.get("zero_division") == "nan":
            return "zero_division must be 0 or 1 in torchmetrics"
        return None


class TorchevalBackend(Backend):
    name = "torcheval"
    module = "torcheval"
    tasks = ("classification", "regression", "ranking")

    def compute(self, metric, task, y_true, y_pred, num_classes, opts):
        import torcheval.metrics.functional as F

        if task == "regression":
            target, preds = _float_tensors(y_true, y_pred)
            fn = {"r2": F.r2_score, "mse": F.mean_squared_error}[metric]
            value = float(fn(preds, target))
            return _r2_force_finite(value, y_true, y_pred) if metric == "r2" and opts.get("r2_force_finite") else value

        target, preds = _tensors(y_true, y_pred)
        if metric not in LABEL_METRICS:
            preds = preds.float()
        if task == "multilabel":
            if metric == "accuracy":
                return float(F.multilabel_accuracy(preds, target, threshold=opts.get("threshold", 0.5),
                                                   criteria=_te_criteria(opts)))
            kw = {"num_labels": num_classes}
            if opts.get("average"):
                kw["average"] = opts["average"]
            return float(F.multilabel_auprc(preds, target, **kw))
        if metric == "balanced_accuracy":  # what torcheval users use: macro accuracy
            if task == "binary" and preds.is_floating_point():
                preds = (preds >= opts.get("threshold", 0.5)).long()  # torcheval's binary threshold
            return float(F.multiclass_accuracy(preds, target, average="macro", num_classes=num_classes))
        name = {"f1": "f1_score", "average_precision": "auprc"}.get(metric, metric)
        fn = getattr(F, f"{task}_{name}")
        return float(fn(preds, target, **_torch_kwargs(metric, task, num_classes, opts, "torcheval")))

    def stateful(self, metric, task, num_classes, opts):
        import torcheval.metrics as M

        if task == "regression":
            obj = {"r2": M.R2Score, "mse": M.MeanSquaredError}[metric]()
            return _TorchStateful(obj, metric, regression=True)
        if task == "multilabel":
            if metric == "accuracy":
                obj = M.MultilabelAccuracy(threshold=opts.get("threshold", 0.5), criteria=_te_criteria(opts))
            else:
                obj = M.MultilabelAUPRC(num_labels=num_classes,
                                        **({"average": opts["average"]} if opts.get("average") else {}))
            return _TorchStateful(obj, metric)
        if metric == "balanced_accuracy":
            thr = opts.get("threshold", 0.5)
            prep = ((lambda p: (p >= thr).long() if p.is_floating_point() else p) if task == "binary" else None)
            return _TorchStateful(M.MulticlassAccuracy(average="macro", num_classes=num_classes), metric,
                                  prepare=prep)

        cls_name = {"average_precision": "AUPRC"}.get(metric, _TORCH_NAMES.get(metric))
        cls = getattr(M, f"{task.capitalize()}{cls_name}")
        return _TorchStateful(cls(**_torch_kwargs(metric, task, num_classes, opts, "torcheval")), metric)

    def unsupported(self, metric, task, opts):
        if task == "regression" and metric not in ("r2", "mse"):
            return f"torcheval has no {metric} metric"
        if metric in ("mcc", "cohen_kappa", "specificity") or metric in PROBABILITY_METRICS:
            return _has_no("torcheval", metric)
        if task == "multilabel" and metric not in ("accuracy", "average_precision"):
            return f"torcheval has no multilabel {metric}"
        return _always_zero_division("torcheval", metric, opts)


def _te_criteria(opts) -> str:
    return "exact_match" if opts.get("exact_match", True) else "hamming"


_MAX_KERAS_THRESHOLDS = 5000
_KERAS_CHUNK = 4096


def _ensure_keras_backend() -> None:
    """Use Keras' torch backend when TensorFlow isn't installed, without overriding a user choice."""
    if "keras" in sys.modules or "KERAS_BACKEND" in os.environ:
        return
    if importlib.util.find_spec("tensorflow") is None and importlib.util.find_spec("torch") is not None:
        os.environ["KERAS_BACKEND"] = "torch"


class _KerasStateful:
    def __init__(self, objs, metric, task, num_classes, opts):
        self.objs, self.metric, self.task = objs, metric, task
        self.num_classes, self.opts = num_classes, opts

    def _arrays(self, y_true, y_pred):
        if self.task == "regression":
            yt, yp = y_true.astype(np.float32), y_pred.astype(np.float32)
            if yt.ndim == 1 and (self.metric == "r2" or self.opts.get("column_vector")):
                yt, yp = yt[:, None], yp[:, None]  # R2Score needs (n, outputs); keep the user's shape
            return yt, yp
        if self.task == "multilabel":
            return y_true.astype(np.float32), y_pred.astype(np.float32)
        if self.task == "binary":
            yt = y_true.astype(np.float32)
            yp = y_pred.astype(np.float32)
            if self.metric in ("f1", "log_loss"):  # F1Score needs (n, 1); crossentropy averages per row
                yt, yp = yt[:, None], yp[:, None]
            return yt, yp
        yt = np.eye(self.num_classes, dtype=np.float32)[y_true]
        yp = (np.eye(self.num_classes, dtype=np.float32)[y_pred] if y_pred.ndim == 1
              else y_pred.astype(np.float32))
        return yt, yp

    def update(self, y_true, y_pred):
        yt, yp = self._arrays(y_true, y_pred)
        for start in range(0, len(yt), _KERAS_CHUNK):  # AUC memory is thresholds x samples
            sl = slice(start, start + _KERAS_CHUNK)
            for o in self.objs:
                o.update_state(yt[sl], yp[sl])

    def compute(self) -> float:
        import keras

        values = [np.asarray(keras.ops.convert_to_numpy(o.result()), dtype=np.float64) for o in self.objs]
        if len(values) > 1:  # per-class objects for macro precision/recall
            return float(np.mean([v.item() for v in values]))
        v = values[0]
        if v.size != 1:
            raise ValueError(f"returned {v.size} values, one per class (average=None by default)")
        value = float(v.item())
        if self.metric == "mape" and self.opts.get("mape_fraction"):
            value /= 100.0
        return value


class KerasBackend(Backend):
    """Keras 3 metrics (any Keras backend; torch is used when TensorFlow isn't installed).

    Keras metric objects are stateful, so ``compute`` is a single ``update_state`` + ``result``.
    Multiclass y_true is one-hot encoded, as Keras expects.
    """

    name = "keras"
    module = "keras"

    def available(self) -> bool:
        if importlib.util.find_spec("keras") is None:
            return False
        return any(importlib.util.find_spec(m) is not None for m in ("torch", "tensorflow", "jax"))

    def compute(self, metric, task, y_true, y_pred, num_classes, opts):
        s = self.stateful(metric, task, num_classes, opts, scores=y_pred)
        s.update(y_true, y_pred)
        return s.compute()

    def stateful(self, metric, task, num_classes, opts, scores=None):
        _ensure_keras_backend()
        import keras

        M = keras.metrics
        avg = opts.get("average")
        thr = opts.get("threshold")

        if task == "regression":
            obj = {"r2": M.R2Score, "mae": M.MeanAbsoluteError, "mse": M.MeanSquaredError,
                   "rmse": M.RootMeanSquaredError, "mape": M.MeanAbsolutePercentageError}[metric]()
            return _KerasStateful([obj], metric, task, num_classes, opts)

        if metric == "log_loss":
            obj = M.BinaryCrossentropy() if task == "binary" else M.CategoricalCrossentropy()
            return _KerasStateful([obj], metric, task, num_classes, opts)
        if metric in ("auroc", "average_precision"):
            kw = {}
            if metric == "average_precision":
                kw["curve"] = "PR"
                if "pr_summation" in opts:
                    kw["summation_method"] = opts["pr_summation"]
            if opts.get("exact_thresholds") and scores is not None:
                t = np.unique(np.asarray(scores, dtype=np.float32))
                if len(t) > _MAX_KERAS_THRESHOLDS:  # keep memory bounded on big data
                    t = np.unique(np.quantile(t, np.linspace(0, 1, _MAX_KERAS_THRESHOLDS)).astype(np.float32))
                t = t[(t > 0) & (t < 1)]
                kw["thresholds"] = t.tolist()
            if task in ("multiclass", "multilabel") and avg is not None:
                if avg == "macro":
                    kw.update(multi_label=True, num_labels=num_classes)
                elif not (task == "multilabel" and avg == "micro"):  # micro = the flattened default
                    raise ValueError(f"Keras AUC has no average={avg!r}")
            objs = [M.AUC(**kw)]
        elif task == "multilabel":
            objs = _keras_multilabel(M, metric, avg, thr, num_classes, opts)
        elif metric == "accuracy":
            if task == "binary":
                objs = [M.BinaryAccuracy(threshold=0.5 if thr is None else thr)]
            elif avg not in (None, "micro"):
                raise ValueError(f"Keras has no accuracy with average={avg!r}")
            elif opts.get("top_k"):
                objs = [M.TopKCategoricalAccuracy(k=opts["top_k"])]
            else:
                objs = [M.CategoricalAccuracy()]
        elif metric in ("precision", "recall"):
            cls = M.Precision if metric == "precision" else M.Recall
            if task == "binary":
                objs = [cls(thresholds=thr)]
            elif avg is None:
                objs = [cls()]
            elif avg == "micro":
                objs = [cls(top_k=1)]
            elif avg == "macro":
                objs = [cls(top_k=1, class_id=k) for k in range(num_classes)]
            else:
                raise ValueError(f"metric-diff does not map Keras {metric} average={avg!r}")
        else:  # f1
            if task == "binary":
                objs = [M.F1Score(threshold=thr)]
            else:
                objs = [M.F1Score(average=avg)]
        return _KerasStateful(objs, metric, task, num_classes, opts)

    def unsupported(self, metric, task, opts):
        if metric in ("mcc", "cohen_kappa", "balanced_accuracy", "specificity", "brier", "ece"):
            return _has_no("Keras", metric)
        if task == "multilabel" and metric == "accuracy" and opts.get("exact_match"):
            return "Keras has no exact-match (subset) accuracy; BinaryAccuracy scores each label"
        return _always_zero_division("keras", metric, opts)


def _keras_multilabel(M, metric, avg, thr, num_labels, opts):
    if metric == "accuracy":
        return [M.BinaryAccuracy(threshold=0.5 if thr is None else thr)]
    if metric in ("precision", "recall"):
        cls = M.Precision if metric == "precision" else M.Recall
        if avg in (None, "micro"):
            return [cls(thresholds=thr)]
        if avg == "macro":
            return [cls(thresholds=thr, class_id=k) for k in range(num_labels)]
        raise ValueError(f"metric-diff does not map Keras {metric} average={avg!r}")
    return [M.F1Score(average=avg, threshold=thr)]


_EVALUATE_NAMES = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1",
                   "auroc": "roc_auc", "r2": "r_squared", "mae": "mae", "mse": "mse", "rmse": "mse",
                   "mape": "mape", "mcc": "matthews_correlation", "brier": "brier_score",
                   "specificity": "recall"}
_EVALUATE_CACHE: dict[tuple, object] = {}


def _load_evaluate(name: str, config: str | None = None):
    """evaluate.load() fetches the metric script from the Hugging Face Hub (cached after the
    first time) and takes ~2 s even when cached, so keep loaded metrics for the process."""
    key = (name, config)
    if key not in _EVALUATE_CACHE:
        import evaluate

        try:
            evaluate.logging.disable_progress_bar()
        except Exception:  # pragma: no cover - older versions
            pass
        try:
            _EVALUATE_CACHE[key] = evaluate.load(name, config) if config else evaluate.load(name)
        except Exception as exc:
            raise RuntimeError(f"could not load evaluate metric {name!r} (it is downloaded from the "
                               f"Hugging Face Hub the first time): {exc}") from None
    return _EVALUATE_CACHE[key]


class _EvaluateStateful:
    """evaluate metrics accumulate with add_batch() and finish with compute()."""

    def __init__(self, backend, metric, task, num_classes, opts):
        self.backend, self.metric, self.task = backend, metric, task
        self.num_classes, self.opts = num_classes, opts
        self.module, self.kwargs, self.key = backend._module(metric, task, opts)

    def update(self, y_true, y_pred):
        refs, preds = self.backend._inputs(self.metric, self.task, y_true, y_pred, self.opts)
        self.module.add_batch(references=refs, **{self.key: preds})

    def compute(self) -> float:
        out = self.module.compute(**self.kwargs)
        return self.backend._value(self.metric, out)


class EvaluateBackend(Backend):
    """Hugging Face `evaluate`. Most of its metrics wrap scikit-learn, with their own input
    handling (float32 / int32 features) and some own implementations (r_squared)."""

    name = "evaluate"
    module = "evaluate"
    tasks = TASKS + ("text",)

    def unsupported(self, metric, task, opts):
        if metric == "average_precision":
            return "evaluate has no average precision metric"
        if metric in ("cohen_kappa", "balanced_accuracy", "log_loss", "ece"):
            return _has_no("evaluate", metric)
        if metric == "brier" and task != "binary":
            return "evaluate's brier_score is binary only"
        if metric == "specificity" and task != "binary":
            return "evaluate has no specificity for multiclass data (recall with pos_label=0 is binary only)"
        if task == "multilabel" and metric == "mcc":
            return "metric-diff does not map evaluate multilabel MCC"
        if task == "multilabel" and metric == "accuracy" and not opts.get("exact_match", True):
            return "evaluate's multilabel accuracy is exact-match (subset) accuracy only"
        if task == "regression" and opts.get("multi_output"):
            return "metric-diff does not map evaluate multi-output regression yet"
        if opts.get("top_k"):
            return "evaluate has no top-k accuracy"
        return _always_zero_division("evaluate", metric, opts)

    def _module(self, metric, task, opts):
        """(loaded metric, compute kwargs, name of the predictions argument)"""
        kwargs = {}
        if task == "multilabel":
            module = _load_evaluate(_EVALUATE_NAMES[metric], "multilabel")
            if opts.get("average") and metric != "accuracy":
                kwargs["average"] = opts["average"]
            return module, kwargs, "prediction_scores" if metric == "auroc" else "predictions"
        if metric == "specificity":
            return _load_evaluate("recall"), {"pos_label": 0}, "predictions"
        if metric == "auroc" and task == "multiclass" and opts.get("num_classes_for_labels") == 2 \
                and opts.get("multi_class", "raise") != "raise":
            return _load_evaluate("roc_auc"), kwargs, "prediction_scores_col1"
        if metric == "auroc":
            module = _load_evaluate("roc_auc", "multiclass" if task == "multiclass" else None)
            if task == "multiclass":
                kwargs["multi_class"] = opts.get("multi_class", "raise")
                if opts.get("average"):
                    kwargs["average"] = opts["average"]
            return module, kwargs, "prediction_scores"
        module = _load_evaluate(_EVALUATE_NAMES[metric])
        if metric == "rmse":
            kwargs["squared"] = False
        if metric in ("precision", "recall", "f1"):
            if opts.get("average"):
                kwargs["average"] = opts["average"]
            if task == "multiclass" and opts.get("explicit_classes"):
                kwargs["labels"] = list(range(opts["num_classes_for_labels"]))
        if metric == "accuracy" and opts.get("average") not in (None, "micro"):
            raise ValueError(f"evaluate accuracy has no average={opts['average']!r}")
        return module, kwargs, "predictions"

    def _inputs(self, metric, task, y_true, y_pred, opts):
        if task == "regression":
            return y_true.tolist(), y_pred.tolist()
        if metric in LABEL_METRICS and y_pred.dtype.kind == "f":
            if y_pred.ndim == 1 or task == "multilabel":
                y_pred = (y_pred >= opts.get("threshold", 0.5)).astype(np.int64)
            else:
                y_pred = y_pred.argmax(axis=1)
        return y_true.tolist(), y_pred.tolist()

    def _value(self, metric, out) -> float:
        if isinstance(out, dict):
            out = next(iter(out.values()))
        return float(out)

    def compute(self, metric, task, y_true, y_pred, num_classes, opts):
        opts = {**opts, "num_classes_for_labels": num_classes}
        module, kwargs, key = self._module(metric, task, opts)
        refs, preds = self._inputs(metric, task, y_true, y_pred, opts)
        if key == "prediction_scores_col1":  # binary roc_auc on the positive-class column
            key, preds = "prediction_scores", [row[1] for row in preds]
        value = self._value(metric, module.compute(references=refs, **{key: preds}, **kwargs))
        if metric == "r2" and opts.get("r2_force_finite"):
            value = _r2_force_finite(value, y_true, y_pred)
        return value

    def stateful(self, metric, task, num_classes, opts):
        return _EvaluateStateful(self, metric, task, num_classes, {**opts, "num_classes_for_labels": num_classes})


class MonaiBackend(Backend):
    """MONAI, the standard library for medical image segmentation (segmentation metrics only)."""

    name = "monai"
    module = "monai"
    tasks = ("segmentation",)

    def unsupported(self, metric, task, opts):
        return "MONAI is compared on segmentation metrics only"


class _TextOnly(Backend):
    tasks = ("text",)

    def unsupported(self, metric, task, opts):
        return f"{self.name} is compared on text-generation metrics only"


class PytrecEvalBackend(Backend):
    """pytrec_eval, the Python binding of trec_eval (ranking metrics only)."""

    name = "pytrec_eval"
    module = "pytrec_eval"
    tasks = ("ranking",)

    def unsupported(self, metric, task, opts):
        return "pytrec_eval is compared on ranking metrics only"

    def version(self) -> str:
        from importlib.metadata import PackageNotFoundError, version

        for dist in ("pytrec_eval-terrier", "pytrec_eval"):
            try:
                return version(dist)
            except PackageNotFoundError:
                continue
        return "?"


class UncertaintyCalibrationBackend(Backend):
    """uncertainty-calibration (Kumar et al., "Verified Uncertainty Calibration", NeurIPS 2019),
    whose get_ece is the Guo et al. (2017) ECE. Compared on ECE only."""

    name = "uncertainty_calibration"
    module = "calibration"
    tasks = ("classification",)

    def available(self) -> bool:
        from importlib.metadata import PackageNotFoundError, version

        try:
            version("uncertainty-calibration")  # "calibration" is a common module name: check the package
        except PackageNotFoundError:
            return False
        return super().available()

    def version(self) -> str:
        from importlib.metadata import version

        return version("uncertainty-calibration")

    def unsupported(self, metric, task, opts):
        if metric != "ece":
            return "uncertainty_calibration is compared on ECE only"
        if task == "multilabel":
            return "uncertainty_calibration has no multilabel ECE"
        return None

    def compute(self, metric, task, y_true, y_pred, num_classes, opts):
        import calibration

        return float(calibration.get_ece(np.asarray(y_pred, dtype=np.float64), np.asarray(y_true, dtype=np.int64),
                                         num_bins=opts.get("n_bins", 15)))


class SacrebleuBackend(_TextOnly):
    """sacrebleu, the reference implementation of BLEU and chrF (text metrics only)."""

    name = "sacrebleu"
    module = "sacrebleu"


class NltkBackend(_TextOnly):
    """nltk's corpus_bleu (text metrics only); text is split on whitespace, as most users do."""

    name = "nltk"
    module = "nltk"


class RougeScoreBackend(_TextOnly):
    """Google's rouge-score, the reference implementation of ROUGE (text metrics only)."""

    name = "rouge_score"
    module = "rouge_score"


ALL_BACKENDS: dict[str, Callable[[], Backend]] = {
    "sklearn": SklearnBackend,
    "torchmetrics": TorchmetricsBackend,
    "torcheval": TorchevalBackend,
    "keras": KerasBackend,
    "evaluate": EvaluateBackend,
    "monai": MonaiBackend,
    "sacrebleu": SacrebleuBackend,
    "nltk": NltkBackend,
    "rouge_score": RougeScoreBackend,
    "pytrec_eval": PytrecEvalBackend,
    "uncertainty_calibration": UncertaintyCalibrationBackend,
}

EXTRA = {"keras": "keras", "evaluate": "evaluate", "monai": "monai", "sacrebleu": "text",
         "nltk": "text", "rouge_score": "text", "pytrec_eval": "ranking",
         "uncertainty_calibration": "calibration"}


def resolve(names: list[str] | None) -> list[Backend]:
    if names is None:
        backends = [cls() for cls in ALL_BACKENDS.values()]
        return [b for b in backends if b.available()]
    out = []
    for n in names:
        if n not in ALL_BACKENDS:
            raise ValueError(f"unknown backend {n!r}; choose from {', '.join(ALL_BACKENDS)}")
        b = ALL_BACKENDS[n]()
        if not b.available():
            extra = EXTRA.get(n, "torch")
            raise ImportError(f"backend {n!r} is not installed (pip install 'metric-diff[{extra}]')")
        out.append(b)
    return out


def _short_error(exc: Exception) -> str:
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return f"{type(exc).__name__}: {msg[:160]}"


def safe_call(fn, *args) -> tuple[float | None, str | None]:
    """Run fn(*args); return (value, None) or (None, short error message)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            value = fn(*args)
        except Exception as exc:  # libraries raise many different types
            return None, _short_error(exc)
    if value != value:  # NaN
        return None, "returned NaN"
    return value, None


def safe_compute(backend: Backend, metric: str, task: str, *rest) -> tuple[float | None, str | None]:
    if task == "segmentation":
        from . import segmentation

        return safe_call(segmentation.compute, backend.name, metric, *rest)
    if task == "text":
        from . import text

        y_true, y_pred, _num_classes, opts = rest
        return safe_call(text.compute, backend.name, metric, y_true, y_pred, opts)
    if task == "ranking":
        from . import ranking

        y_true, y_pred, _num_classes, opts = rest
        return safe_call(ranking.compute, backend.name, metric, y_true, y_pred, opts)
    return safe_call(backend.compute, metric, task, *rest)
