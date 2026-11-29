"""Segmentation with an ignore label (void pixels, e.g. 255)."""

import numpy as np
import pytest

from metric_diff import compare, compare_batched
from metric_diff.inputs import prepare_segmentation


def masks(seed=1, n=3):
    rng = np.random.default_rng(seed)
    yt = rng.integers(0, 3, size=(n, 8, 8))
    yp = yt.copy()
    flip = rng.random(yt.shape) < 0.3
    yp[flip] = rng.integers(0, 3, size=flip.sum())
    yt[rng.random(yt.shape) < 0.2] = 255
    return yt, yp


def test_ignore_label_is_not_a_class():
    yt, yp = masks()
    assert prepare_segmentation(yt, yp, ignore_index=255).num_classes == 3
    with pytest.raises(ValueError, match="every target pixel"):
        prepare_segmentation(np.full((1, 2, 2), 255), np.zeros((1, 2, 2), int), ignore_index=255)


def test_note_when_255_is_not_ignored():
    yt, yp = masks()
    r = compare("iou", yt, yp, backends=["sklearn"])
    assert any("ignore_index=255" in n for n in r.notes)
    assert not any("ignore_index" in n for n in compare("iou", yt, yp, backends=["sklearn"], ignore_index=255).notes)


def test_sklearn_drops_ignored_pixels():
    yt, yp = masks()
    keep = yt != 255
    import sklearn.metrics as skm

    expected = skm.jaccard_score(yt[keep], yp[keep], average="macro")
    r = compare("iou", yt, yp, ignore_index=255, aggregation="dataset", backends=["sklearn"])
    assert r.results["sklearn"].value == pytest.approx(expected)


@pytest.mark.parametrize("metric,aggregation,libs", [
    ("iou", "dataset", ["sklearn", "keras", "evaluate"]),
    ("iou", "per_image", ["sklearn", "torchmetrics", "monai"]),
    ("dice", "per_image", ["sklearn", "torchmetrics", "monai"]),
    ("dice", "dataset", ["sklearn", "torchmetrics"]),
])
def test_libraries_agree_with_ignore_index(metric, aggregation, libs):
    for lib in libs:
        pytest.importorskip({"sklearn": "sklearn"}.get(lib, lib))
    yt, yp = masks()
    r = compare(metric, yt, yp, ignore_index=255, aggregation=aggregation, backends=libs)
    assert r.agree, str(r)


def test_ignore_index_set_for_some_libraries_only():
    pytest.importorskip("torchmetrics")
    pytest.importorskip("monai")
    yt, yp = masks()
    r = compare("dice", yt, yp, aggregation="per_image", backends=["sklearn", "torchmetrics", "monai"],
                settings={"sklearn": {"ignore_index": 255}, "monai": {"ignore_index": 255}})
    assert r.confirmed and [c.key for c in r.causes] == ["seg_ignore_index"]


def test_batched_with_ignore_index():
    pytest.importorskip("torchmetrics")
    yt, yp = masks(seed=3, n=4)
    r = compare_batched("dice", [(yt[:2], yp[:2]), (yt[2:], yp[2:])], ignore_index=255,
                        backends=["sklearn", "torchmetrics"])
    assert not [f for f in r.findings if f.key.startswith("stateful_")]
    assert r.stateful["torchmetrics"].value == pytest.approx(r.dataset.results["torchmetrics"].value)


def test_cli_ignore_index(tmp_path, capsys):
    from metric_diff.cli import main

    yt, yp = masks()
    np.save(tmp_path / "t.npy", yt)
    np.save(tmp_path / "p.npy", yp)
    assert main(["iou", "--true", str(tmp_path / "t.npy"), "--pred", str(tmp_path / "p.npy"),
                 "--ignore-index", "255", "--aggregation", "dataset", "--backends", "sklearn"]) == 0
