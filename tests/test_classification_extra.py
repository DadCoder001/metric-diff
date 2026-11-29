"""MCC, Cohen's kappa, balanced accuracy, specificity, Brier score, log loss and multilabel data."""

import numpy as np
import pytest

from metric_diff import compare, compare_batched
from metric_diff.inputs import prepare

YB = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
PB = np.array([0.1, 0.8, 0.4, 0.3, 0.9, 0.6, 0.7, 0.55, 0.2, 0.45])  # no score on the threshold
PB_TIE = np.array([0.1, 0.8, 0.4, 0.3, 0.9, 0.6, 0.7, 0.55, 0.2, 0.5])
YM = np.array([0, 1, 2, 2, 1, 0, 2, 1, 0, 2, 2, 1])
LM = np.array([0, 2, 2, 1, 1, 0, 2, 1, 1, 2, 0, 1])
Y_ML = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 1], [1, 1, 1], [0, 0, 0]])
P_ML = np.array([[0.9, 0.2, 0.6], [0.3, 0.7, 0.4], [0.8, 0.4, 0.1], [0.2, 0.1, 0.7],
                 [0.6, 0.55, 0.3], [0.1, 0.8, 0.45], [0.7, 0.6, 0.8], [0.3, 0.2, 0.1]])


def keys(r):
    return [c.key for c in r.causes]


def values(r):
    return {k: round(v.value, 4) for k, v in r.results.items() if v.ok}


# ---------------------------------------------------------------- inputs and settings (sklearn only)

def test_multilabel_inputs_are_recognised():
    case = prepare(Y_ML, P_ML)
    assert case.task == "multilabel" and case.num_classes == 3 and case.pred_kind == "probs"
    assert "multilabel, 3 labels" in case.describe()
    assert prepare(Y_ML, (P_ML > 0.5).astype(int)).pred_kind == "labels"
    assert prepare(Y_ML, np.log(P_ML / (1 - P_ML))).pred_kind == "logits"


@pytest.mark.parametrize("y,p,msg", [
    (Y_ML, P_ML[:, :2], "same shape"),
    (Y_ML * 2, P_ML, "only 0 and 1"),
])
def test_multilabel_input_errors(y, p, msg):
    with pytest.raises(ValueError, match=msg):
        prepare(y, p)


@pytest.mark.parametrize("metric,y,p,kwargs,msg", [
    ("mcc", YM, LM, {"average": "macro"}, "no averaging"),
    ("f1", YM, LM, {"weights": "linear"}, "cohen_kappa only"),
    ("accuracy", YM, LM, {"exact_match": True}, "multilabel accuracy only"),
    ("f1", YM, LM, {"average": "samples"}, "multilabel data only"),
    ("log_loss", YB, PB, {"threshold": 0.3}, "don't apply"),
    ("mcc", Y_ML, P_ML, {}, "not supported for multilabel"),
    ("accuracy", Y_ML, P_ML, {"average": "macro"}, "use exact_match"),
    ("cohen_kappa", YM, LM, {"weights": "cubic"}, "weights must be"),
    ("f1", YB, PB, {"ignore_index": 255}, "segmentation metrics"),
    ("f1", Y_ML, P_ML, {"pos_label": 1}, "multilabel"),
    ("f1", Y_ML, P_ML, {"num_classes": 4}, "3 label columns"),
])
def test_invalid_settings(metric, y, p, kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        compare(metric, y, p, **kwargs)


@pytest.mark.parametrize("alias,name", [("matthews_corrcoef", "mcc"), ("kappa", "cohen_kappa"),
                                        ("balanced_accuracy_score", "balanced_accuracy"),
                                        ("tnr", "specificity"), ("brier_score_loss", "brier"),
                                        ("binary_crossentropy", "log_loss")])
def test_aliases(alias, name):
    y, p = (YB, PB) if name in ("brier", "log_loss") else (YB, (PB >= 0.5).astype(int))
    assert compare(alias, y, p, backends=["sklearn"]).metric == name


def test_sklearn_values():
    r = lambda m, y, p, **k: compare(m, y, p, backends=["sklearn"], **k).results["sklearn"].value  # noqa: E731
    assert r("mcc", YM, LM) == pytest.approx(0.5)
    assert r("cohen_kappa", YM, LM, weights="quadratic") == pytest.approx(0.5227, abs=1e-4)
    assert r("balanced_accuracy", YM, LM) == pytest.approx(0.6722, abs=1e-4)
    assert r("specificity", YB, PB) == pytest.approx(0.8)
    assert r("brier", YB, PB) == pytest.approx(0.1405, abs=1e-4)
    assert r("log_loss", YB, PB) == pytest.approx(0.4399, abs=1e-4)
    assert r("accuracy", Y_ML, P_ML) == pytest.approx(0.625)
    assert r("accuracy", Y_ML, P_ML, exact_match=False) == pytest.approx(0.875)
    assert r("f1", Y_ML, P_ML, average="samples") == pytest.approx(0.75)


def test_multilabel_one_hot_note():
    one_hot = np.eye(3, dtype=int)[YM]
    r = compare("f1", one_hot, np.eye(3)[LM] * 0.8, average="macro", backends=["sklearn"])
    assert any("one-hot" in n for n in r.notes)


# ---------------------------------------------------------------- across libraries

@pytest.fixture
def tm():
    pytest.importorskip("torchmetrics")


@pytest.mark.parametrize("metric", ["mcc", "cohen_kappa", "balanced_accuracy", "specificity"])
def test_label_metrics_agree_without_ties(metric, tm):
    r = compare(metric, YB, PB)
    assert r.agree, str(r)


@pytest.mark.parametrize("metric", ["mcc", "cohen_kappa", "balanced_accuracy", "specificity"])
def test_label_metrics_threshold_tie(metric, tm):
    r = compare(metric, YB, PB_TIE)
    assert r.confirmed and keys(r) == ["threshold_tie"]


@pytest.mark.parametrize("metric,kwargs", [("mcc", {}), ("cohen_kappa", {}), ("cohen_kappa", {"weights": "linear"}),
                                           ("balanced_accuracy", {})])
def test_multiclass_label_metrics_agree(metric, kwargs, tm):
    assert compare(metric, YM, LM, **kwargs).agree


def test_mcc_single_class(tm):
    r = compare("mcc", np.ones(8, int), np.ones(8, int))
    assert values(r)["sklearn"] == 0.0 and values(r)["torchmetrics"] == 1.0
    assert r.confirmed and keys(r) == ["mcc_single_class"]


@pytest.mark.parametrize("y,p,sk,tmv", [
    ([0, 0, 1, 1], [0, 2, 1, 1], 0.75, 0.5),          # class 2 only predicted
    ([1] * 6, [1, 0, 1, 0, 1, 1], 0.6667, 0.3333),    # y_true has one class
])
def test_balanced_accuracy_predicted_only_class(y, p, sk, tmv, tm):
    r = compare("balanced_accuracy", y, p)
    v = values(r)
    assert v["sklearn"] == pytest.approx(sk, abs=1e-4) and v["torchmetrics"] == pytest.approx(tmv, abs=1e-4)
    assert r.confirmed and keys(r) == ["balanced_accuracy_absent"]


def test_specificity_multiclass_only_torchmetrics(tm):
    r = compare("specificity", YM, LM)
    assert r.results["sklearn"].skipped and r.results["torchmetrics"].value == pytest.approx(0.832, abs=1e-4)


def test_brier_labels_1_2_is_the_evaluate_bug():
    pytest.importorskip("evaluate")
    r = compare("brier", YB + 1, PB, backends=["sklearn", "evaluate"])
    assert values(r)["evaluate"] == pytest.approx(0.4805, abs=1e-4)
    assert r.confirmed and keys(r) == ["pos_label"] and "#869" in r.causes[0].reference


@pytest.fixture
def keras_lib():
    pytest.importorskip("keras")
    pytest.importorskip("torch")


def test_log_loss_agrees_on_probabilities(keras_lib):
    assert compare("log_loss", YB, PB, backends=["sklearn", "keras"]).agree
    p = np.random.default_rng(0).dirichlet(np.ones(3), size=12)
    assert compare("log_loss", YM, p, backends=["sklearn", "keras"]).agree


@pytest.mark.parametrize("y,p", [
    (YB, np.where(np.arange(10) == 0, 1.0, PB)),      # one confident wrong prediction
    (YB, (PB >= 0.5).astype(int)),                     # hard labels
    (YM, LM),                                          # multiclass hard labels
])
def test_log_loss_clipping(y, p, keras_lib):
    r = compare("log_loss", y, p, backends=["sklearn", "keras"])
    assert r.status == "mismatch" and r.confirmed and keys(r) == ["log_loss_clipping"]


def test_log_loss_logits(keras_lib):
    r = compare("log_loss", YB, np.log(PB / (1 - PB)), backends=["sklearn", "keras"])
    assert r.confirmed and keys(r) == ["probability_logits"]
    r = compare("log_loss", YM, np.random.default_rng(0).normal(size=(12, 3)) * 3, backends=["sklearn", "keras"])
    assert r.confirmed and keys(r) == ["softmax"]


# ---------------------------------------------------------------- multilabel across libraries

def test_multilabel_accuracy_subset_vs_per_label(tm):
    r = compare("accuracy", Y_ML, P_ML)
    v = values(r)
    assert v["sklearn"] == 0.625 and v["torchmetrics"] == 0.875
    assert r.confirmed and keys(r) == ["multilabel_accuracy"]
    assert compare("accuracy", Y_ML, P_ML, exact_match=True).agree
    assert compare("accuracy", Y_ML, P_ML, exact_match=False).agree


@pytest.mark.parametrize("metric", ["precision", "recall", "f1", "auroc", "average_precision"])
@pytest.mark.parametrize("average", ["macro", "micro"])
def test_multilabel_sklearn_and_torchmetrics_agree(metric, average, tm):
    assert compare(metric, Y_ML, P_ML, average=average, backends=["sklearn", "torchmetrics"]).agree


def test_multilabel_defaults_explained(tm):
    r = compare("f1", Y_ML, P_ML, backends=["sklearn", "torchmetrics"])
    assert r.confirmed and keys(r) == ["average"] and "per-label" in r.causes[0].detail


def test_multilabel_keras_f1_threshold(keras_lib, tm):
    r = compare("f1", Y_ML, P_ML, average="macro", backends=["sklearn", "torchmetrics", "keras"])
    assert values(r)["keras"] == pytest.approx(0.6944, abs=1e-4)
    assert r.confirmed and keys(r) == ["keras_f1_threshold"]


def test_multilabel_keras_auroc_flattens(keras_lib):
    r = compare("auroc", Y_ML, P_ML, backends=["sklearn", "keras"])
    assert r.confirmed and keys(r) == ["average"]


def test_multilabel_logits(tm):
    r = compare("f1", Y_ML, np.log(P_ML / (1 - P_ML)), average="macro", backends=["sklearn", "torchmetrics"])
    assert r.confirmed and keys(r) == ["logits"]


def test_multilabel_auroc_label_without_positives(tm):
    y = np.hstack([Y_ML * np.array([1, 1, 0]), Y_ML[:, :1]])
    p = np.hstack([P_ML, P_ML[:, :1] * 0.9])
    r = compare("auroc", y, p, average="macro", backends=["sklearn", "torchmetrics"])
    assert "NaN" in r.results["sklearn"].error
    assert r.confirmed and keys(r) == ["multilabel_single_class_label"]
    assert any("no positives" in n for n in r.notes)


def test_multilabel_batched(tm):
    batches = [(Y_ML[:4], P_ML[:4]), (Y_ML[4:], P_ML[4:])]
    r = compare_batched("accuracy", batches, exact_match=True, backends=["sklearn", "torchmetrics"])
    assert r.ok and r.stateful["torchmetrics"].value == pytest.approx(0.625)
    r = compare_batched("f1", batches, average="macro", backends=["sklearn", "torchmetrics"])
    assert [f.key for f in r.findings] == ["batch_average"]


def test_new_metrics_batched(tm):
    batches = [(YB[:5], (PB[:5] >= 0.5).astype(int)), (YB[5:], (PB[5:] >= 0.5).astype(int))]
    for metric in ("mcc", "balanced_accuracy", "cohen_kappa", "specificity"):
        r = compare_batched(metric, batches, backends=["sklearn", "torchmetrics"])
        assert "stateful_torchmetrics" not in [f.key for f in r.findings], metric


def test_cli_multilabel_and_new_flags(tmp_path, capsys, tm):
    from metric_diff.cli import main

    (tmp_path / "y.csv").write_text("\n".join(",".join(map(str, r)) for r in Y_ML), encoding="utf-8")
    (tmp_path / "p.csv").write_text("\n".join(",".join(map(str, r)) for r in P_ML), encoding="utf-8")
    code = main(["accuracy", "--true", str(tmp_path / "y.csv"), "--pred", str(tmp_path / "p.csv"),
                 "--backends", "sklearn,torchmetrics"])
    assert code == 1 and "[multilabel_accuracy]" in capsys.readouterr().out
    code = main(["accuracy", "--true", str(tmp_path / "y.csv"), "--pred", str(tmp_path / "p.csv"),
                 "--backends", "sklearn,torchmetrics", "--exact-match", "false"])
    assert code == 0
    (tmp_path / "ym.csv").write_text("\n".join(map(str, YM)), encoding="utf-8")
    (tmp_path / "lm.csv").write_text("\n".join(map(str, LM)), encoding="utf-8")
    assert main(["cohen_kappa", "--true", str(tmp_path / "ym.csv"), "--pred", str(tmp_path / "lm.csv"),
                 "--weights", "quadratic", "--backends", "sklearn,torchmetrics"]) == 0


# ---------------------------------------------------------------- calibration error (ECE)

@pytest.fixture
def ece_libs():
    pytest.importorskip("torchmetrics")
    pytest.importorskip("calibration")


def _ece_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    return y, np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)


def test_ece_libraries_agree(ece_libs):
    y, p = _ece_data()
    r = compare("ece", y, p)
    assert r.agree and values(r) == {"torchmetrics": 0.131, "uncertainty_calibration": 0.131}
    assert compare("ece", y, p, n_bins=10).agree
    yl = np.random.default_rng(1).integers(0, 3, 150)
    probs = np.random.default_rng(2).dirichlet(np.ones(3), 150) * 0.5 + np.eye(3)[yl] * 0.5
    assert compare("ece", yl, probs).agree


@pytest.mark.parametrize("n_bins,tm,uc", [(15, 0.275, 0.195), (4, 0.165, 0.065)])
def test_ece_bin_edges(n_bins, tm, uc, ece_libs):
    p = np.array([0.3, 0.5, 0.6, 0.5, 0.7, 0.4, 0.5, 0.9, 0.2, 0.55])  # 0.6 = 9/15, 0.5 = 2/4
    r = compare("ece", YB, p, n_bins=n_bins)
    assert values(r) == {"torchmetrics": tm, "uncertainty_calibration": uc}
    assert r.confirmed and keys(r) == ["ece_bin_edges"]


def test_ece_per_library_bins_and_logits(ece_libs):
    y, p = _ece_data()
    r = compare("ece", y, p, settings={"torchmetrics": {"n_bins": 10}})
    assert r.confirmed and keys(r) == ["ece_n_bins"]
    logits = np.log(p.clip(1e-3, 1 - 1e-3) / (1 - p.clip(1e-3, 1 - 1e-3)))
    r = compare("ece", y, logits)
    assert values(r)["uncertainty_calibration"] > 1 and r.confirmed and keys(r) == ["probability_logits"]


def test_ece_settings_and_library_selection(ece_libs):
    with pytest.raises(ValueError, match="ece only"):
        compare("f1", YB, PB, n_bins=10)
    with pytest.raises(ValueError, match="positive integer"):
        compare("ece", YB, PB, n_bins=0)
    assert "uncertainty_calibration" not in compare("f1", YB, PB).results  # compared on ECE only
    assert compare("expected_calibration_error", YB, PB).metric == "ece"


def test_ece_batched_and_cli(tmp_path, ece_libs):
    from metric_diff.cli import main

    y, p = _ece_data()
    r = compare_batched("ece", [(y[:100], p[:100]), (y[100:], p[100:])])
    assert r.stateful["torchmetrics"].value == pytest.approx(0.131, abs=1e-4)
    np.savetxt(tmp_path / "y.csv", y, fmt="%d")
    np.savetxt(tmp_path / "p.csv", p)
    assert main(["ece", "--true", str(tmp_path / "y.csv"), "--pred", str(tmp_path / "p.csv"), "--n-bins", "10"]) == 0


def test_batched_reference_skips_libraries_without_the_metric(ece_libs):
    # sklearn has no ECE: the per-batch reference must come from a library that does
    y, p = _ece_data()
    r = compare_batched("ece", [(y[i:i + 32], p[i:i + 32]) for i in range(0, 200, 32)])
    assert r.reference_name != "sklearn" and r.reference.ok and r.batch_mean is not None
