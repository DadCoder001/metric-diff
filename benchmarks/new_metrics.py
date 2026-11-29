"""Run the newer metrics on real model predictions, with no new downloads.

* breast_cancer, digits, wine (bundled with scikit-learn): logistic regression on 70%, scored on 30%.
* Multilabel: the digits images with three labels per image derived from the digit
  (even, greater than 4, prime), predicted by one logistic regression per label. The images and
  the model are real; scikit-learn bundles no multilabel dataset, so the labels are derived.
* SST-2: DistilBERT logits cached by benchmarks/hf_data.py (benchmarks/.cache/sst2_logits.npz).
* ADE20K: SegFormer masks cached by benchmarks/hf_data.py (benchmarks/.cache/ade20k_200.npz),
  scored with ignore_index instead of the include_background workaround.

    python benchmarks/new_metrics.py --output benchmarks/RESULTS_NEW.md
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
from sklearn.datasets import load_digits, load_wine  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import real_data  # noqa: E402
from metric_diff import compare, compare_batched  # noqa: E402
from metric_diff.backends import resolve  # noqa: E402

CACHE = Path(__file__).parent / ".cache"
PRIMES = {2, 3, 5, 7}


def multilabel_digits():
    from sklearn.datasets import load_digits as load

    X, digit = load(return_X_y=True)
    Y = np.stack([digit % 2 == 0, digit > 4, np.isin(digit, list(PRIMES))], axis=1).astype(int)
    itr, ite = real_data._split(np.arange(len(X)), digit)[:2]  # the same 70/30 split, stratified by digit
    m = make_pipeline(StandardScaler(), OneVsRestClassifier(LogisticRegression(max_iter=5000))).fit(X[itr], Y[itr])
    return Y[ite], {"labels": m.predict(X[ite]), "probabilities": m.predict_proba(X[ite]),
                    "logits": m.decision_function(X[ite])}


def sst2():
    d = np.load(CACHE / "sst2_logits.npz")
    y, logits = d["y"], d["logits"]
    e = np.exp(logits - logits.max(1, keepdims=True))
    probs = e / e.sum(1, keepdims=True)
    return y, {"probabilities": probs[:, 1], "logit margin": logits[:, 1] - logits[:, 0],
               "2-column probabilities": probs}


def ade20k():
    d = np.load(CACHE / "ade20k_200.npz")
    return d["y"].astype(np.int64), d["p"].astype(np.int64)


def _fmt(r):
    return "skipped" if r.skipped else ("error" if r.error else f"{r.value:.4f}")


def run():
    rows, batched = [], []

    def add(group, metric, kind, y, p, **kw):
        t = time.perf_counter()
        r = compare(metric, y, p, **kw)
        causes = ([c.key for c in r.causes] if r.confirmed
                  else [f"unconfirmed: {c.key}" for c in r.causes] or (["unexplained"] if r.status == "mismatch" else []))
        rows.append({"group": group, "metric": metric, "input": kind,
                     "settings": ", ".join(f"{k}={v!r}" for k, v in kw.items() if k != "backends"),
                     "values": {k: _fmt(v) for k, v in r.results.items()},
                     "result": "agree" if r.status == "agree" else (r.status if r.status == "single" else
                                                                     ", ".join(f"`{c}`" for c in causes)),
                     "notes": r.notes, "seconds": time.perf_counter() - t})
        print(f"  {rows[-1]['seconds']:6.1f}s  {group}  {metric}  {rows[-1]['settings']}  {rows[-1]['result']}",
              file=sys.stderr, flush=True)
        return r

    def add_batched(group, metric, y, p, bs, **kw):
        r = compare_batched(metric, [(y[i:i + bs], p[i:i + bs]) for i in range(0, len(y), bs)], **kw)
        batched.append({"group": group, "metric": metric, "bs": bs, "whole": r.reference.value,
                        "mean": r.batch_mean, "weighted": r.weighted_mean,
                        "left_out": f"{sum(v is None for v in r.per_batch)} of {len(r.per_batch)}",
                        "findings": ", ".join(f"`{f.key}`" for f in r.findings) or "none"})

    # ---- binary: breast_cancer and SST-2
    y, preds = real_data.binary()
    g = f"breast_cancer ({len(y)})"
    for metric in ("mcc", "cohen_kappa", "balanced_accuracy", "specificity"):
        add(g, metric, "probabilities", y, preds["probabilities"])
    for metric in ("brier", "log_loss", "ece"):
        add(g, metric, "probabilities", y, preds["probabilities"])
    add(g, "log_loss", "logits", y, preds["logits"])
    add(g, "ece", "logits", y, preds["logits"])
    add(g, "log_loss", "labels", y, preds["labels"])

    if (CACHE / "sst2_logits.npz").exists():
        y, preds = sst2()
        g = f"SST-2, DistilBERT ({len(y)})"
        for metric in ("mcc", "cohen_kappa", "balanced_accuracy", "specificity"):
            add(g, metric, "probabilities", y, preds["probabilities"])
        for metric in ("brier", "log_loss", "ece"):
            add(g, metric, "probabilities", y, preds["probabilities"])
        add(g, "ece", "probabilities", y, preds["probabilities"], n_bins=10)
        add(g, "log_loss", "logit margin", y, preds["logit margin"])
        add(g, "ece", "logit margin", y, preds["logit margin"])
        add(g, "log_loss", "2-column probabilities", y, preds["2-column probabilities"])
        add(g, "ece", "2-column probabilities", y, preds["2-column probabilities"])
        add_batched(g, "ece", y, preds["probabilities"], 32)
        add_batched(g, "mcc", y, preds["probabilities"], 32)

    # ---- multiclass: digits and wine
    for name, loader in (("digits", load_digits), ("wine", load_wine)):
        y, preds = real_data.multiclass(loader)
        g = f"{name} ({len(y)})"
        for metric in ("mcc", "cohen_kappa", "balanced_accuracy"):
            add(g, metric, "labels", y, preds["labels"])
        add(g, "cohen_kappa", "labels", y, preds["labels"], weights="quadratic")
        add(g, "specificity", "labels", y, preds["labels"], average="macro")
        for metric in ("brier", "log_loss", "ece"):
            add(g, metric, "probabilities", y, preds["probabilities"])
        add(g, "log_loss", "logits", y, preds["logits"])
        add(g, "ece", "logits", y, preds["logits"])

    # ---- multilabel: digits with derived labels
    Y, preds = multilabel_digits()
    g = f"digits multilabel ({len(Y)}, 3 labels)"
    add(g, "accuracy", "probabilities", Y, preds["probabilities"])
    add(g, "accuracy", "probabilities", Y, preds["probabilities"], exact_match=True)
    for metric in ("precision", "recall", "f1", "auroc", "average_precision"):
        add(g, metric, "probabilities", Y, preds["probabilities"])
        add(g, metric, "probabilities", Y, preds["probabilities"], average="macro")
    add(g, "f1", "probabilities", Y, preds["probabilities"], average="micro")
    add(g, "f1", "probabilities", Y, preds["probabilities"], average="samples")
    add(g, "f1", "logits", Y, preds["logits"], average="macro")
    add(g, "auroc", "logits", Y, preds["logits"], average="macro")
    add_batched(g, "f1", Y, preds["probabilities"], 32, average="macro")

    # ---- segmentation: ADE20K with ignore_index
    if (CACHE / "ade20k_200.npz").exists():
        ys, ps = ade20k()
        g = f"ADE20K, SegFormer ({len(ys)} images)"
        void = np.where(ys == 0, 255, ys)  # the unlabelled / unmapped pixels as 'void', as in the benchmark convention
        for metric in ("dice", "iou"):
            add(g, metric, "label maps", void, ps, ignore_index=255, aggregation="dataset")
            add(g, metric, "label maps", void, ps, ignore_index=255, aggregation="per_image")
        add(g, "iou", "label maps", void, ps, ignore_index=255)
        add(g, "iou", "label maps (no ignore_index)", void, ps, aggregation="dataset", backends=["sklearn", "keras", "evaluate"])
    return rows, batched


def _f(v):
    return "-" if v is None else f"{v:.4f}"


def markdown(rows, batched, versions) -> str:
    libs = []
    for r in rows:
        libs += [k for k in r["values"] if k not in libs]
    out = ["# metric-diff: newer metrics on real model predictions", "",
           "MCC, Cohen's kappa, balanced accuracy, specificity, Brier score, log loss, ECE, multilabel metrics and "
           "segmentation `ignore_index`, run on real predictions with no new downloads. Reproduce with "
           "`python benchmarks/new_metrics.py` (SST-2 and ADE20K rows need the cache written by "
           "`benchmarks/hf_data.py`).", "",
           "- breast_cancer, digits, wine: logistic regression on 70% of the data, scored on the other 30%.",
           "- digits multilabel: the digit images with three derived labels (even, greater than 4, prime) and one "
           "logistic regression per label. The images and model are real; the labels are derived from the digit.",
           "- SST-2: `distilbert-base-uncased-finetuned-sst-2-english` on the validation split.",
           "- ADE20K: `segformer-b0-finetuned-ade-512-512`, unmapped pixels as void (255) with `ignore_index=255`.", "",
           "Versions: " + ", ".join(f"{k} {v}" for k, v in versions.items()), "",
           "| Data | Metric | Input | Settings | " + " | ".join(libs) + " | Result |",
           "|---|---|---|---|" + "---|" * len(libs) + "---|"]
    for r in rows:
        out.append(f"| {r['group']} | {r['metric']} | {r['input']} | {r['settings']} | "
                   + " | ".join(r["values"].get(lib, "") for lib in libs) + f" | {r['result']} |")
    out += ["", "Blank: library not compared on this metric. skipped: the library has no such metric or setting.", "",
            "## Per-batch averaging vs the whole set", "",
            "| Data | Metric | Batch size | Whole set | Mean of batches | Batch-size weighted | Batches left out | Findings |",
            "|---|---|---|---|---|---|---|---|"]
    for b in batched:
        out.append(f"| {b['group']} | {b['metric']} | {b['bs']} | {_f(b['whole'])} | {_f(b['mean'])} | "
                   f"{_f(b['weighted'])} | {b['left_out']} | {b['findings']} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output")
    args = ap.parse_args()
    t = time.perf_counter()
    rows, batched = run()
    CACHE.mkdir(exist_ok=True)
    import json

    (CACHE / "new_metrics_rows.json").write_text(json.dumps({"rows": rows, "batched": batched}), encoding="utf-8")
    versions = {b.name: b.version() for b in resolve(None)}
    text = markdown(rows, batched, versions) + f"\n\nTotal run time: {time.perf_counter() - t:.0f}s.\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
