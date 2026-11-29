"""Run the text-generation and ranking metrics on real system outputs.

Text generation
* ROUGE: SummEval (mteb/summeval): summaries written by 16 real summarisation systems for 100
  CNN/DailyMail articles, each with 11 human reference summaries. No model is run.
* BLEU / chrF: Helsinki-NLP/opus-mt-de-en translating the first N sentences of the WMT14
  German-English test set (newstest2014), scored against its English references.

Ranking
* BEIR SciFact (BeIR/scifact, BeIR/scifact-qrels): 300 test queries over 5,183 abstracts, ranked
  by sentence-transformers/all-MiniLM-L6-v2 (cosine similarity) and by BM25 (rank_bm25); the top
  100 candidates of each query are scored against the official relevance judgments.

Needs transformers, sentencepiece and rank_bm25, and the files in the Hugging Face cache
(about 395 MB in all); model outputs are cached in benchmarks/.cache after the first run.

    python benchmarks/text_ranking.py --output benchmarks/RESULTS_TEXT_RANKING.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from metric_diff import compare  # noqa: E402
from metric_diff.backends import resolve  # noqa: E402

CACHE = Path(__file__).parent / ".cache"
MT_MODEL = "Helsinki-NLP/opus-mt-de-en"
IR_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP = 100


def _hub(repo, name, kind="dataset"):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, name, repo_type=kind)


# ------------------------------------------------------------------ text

def summeval():
    import pyarrow.parquet as pq

    t = pq.read_table(_hub("mteb/summeval", "data/test-00000-of-00001-35901af5f6649399.parquet")).to_pylist()
    refs = [r["human_summaries"] for r in t]
    systems = [[r["machine_summaries"][s] for r in t] for s in range(len(t[0]["machine_summaries"]))]
    return refs, systems


def wmt14(n):
    out = CACHE / f"wmt14_de_en_opus_{n}.json"
    if out.exists():
        d = json.loads(out.read_text(encoding="utf-8"))
        return d["refs"], d["hyps"]
    import pyarrow.parquet as pq
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    rows = pq.read_table(_hub("wmt/wmt14", "de-en/test-00000-of-00001.parquet")).to_pylist()[:n]
    src = [r["translation"]["de"] for r in rows]
    refs = [r["translation"]["en"] for r in rows]
    tok = MarianTokenizer.from_pretrained(MT_MODEL)
    model = MarianMTModel.from_pretrained(MT_MODEL).eval()
    hyps = []
    with torch.no_grad():
        for i in range(0, n, 16):
            enc = tok(src[i:i + 16], return_tensors="pt", padding=True, truncation=True)
            gen = model.generate(**enc, num_beams=4, max_new_tokens=256)
            hyps += tok.batch_decode(gen, skip_special_tokens=True)
    CACHE.mkdir(exist_ok=True)
    out.write_text(json.dumps({"refs": refs, "hyps": hyps}, ensure_ascii=False), encoding="utf-8")
    return refs, hyps


# ------------------------------------------------------------------ ranking

def scifact():
    import pyarrow.parquet as pq

    corpus = pq.read_table(_hub("BeIR/scifact", "corpus/corpus-00000-of-00001.parquet")).to_pylist()
    queries = {q["_id"]: q["text"] for q in pq.read_table(_hub("BeIR/scifact", "queries/queries-00000-of-00001.parquet")).to_pylist()}
    qrels: dict[str, dict[str, int]] = {}
    for line in Path(_hub("BeIR/scifact-qrels", "test.tsv")).read_text(encoding="utf-8").splitlines()[1:]:
        q, d, s = line.split("\t")
        qrels.setdefault(q, {})[d] = int(s)
    return corpus, {q: queries[q] for q in qrels}, qrels


def _embed(texts, tok, model, bs=64):
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)  # mean pooling, as the model card specifies
            out.append(torch.nn.functional.normalize(e, dim=1).numpy())
    return np.concatenate(out)


def _rows(scores, doc_ids, qids, qrels):
    rel, sc = [], []
    for qi, q in enumerate(qids):
        top = np.argsort(-scores[qi], kind="stable")[:TOP]
        rel.append(np.array([qrels[q].get(doc_ids[j], 0) for j in top]))
        sc.append(scores[qi][top])
    return rel, sc


def scifact_runs():
    out = CACHE / "scifact_runs.npz"
    if out.exists():
        d = np.load(out, allow_pickle=False)
        return {k: (list(d[f"{k}_rel"]), list(d[f"{k}_sc"])) for k in ("minilm", "bm25")}
    from rank_bm25 import BM25Okapi
    from transformers import AutoModel, AutoTokenizer

    corpus, queries, qrels = scifact()
    doc_ids = [c["_id"] for c in corpus]
    docs = [(c["title"] + " " + c["text"]).strip() for c in corpus]
    qids = list(queries)
    tok, model = AutoTokenizer.from_pretrained(IR_MODEL), AutoModel.from_pretrained(IR_MODEL).eval()
    dense = _embed([queries[q] for q in qids], tok, model) @ _embed(docs, tok, model).T
    words = lambda s: re.findall(r"\w+", s.lower())  # noqa: E731
    bm25 = BM25Okapi([words(d) for d in docs])
    sparse = np.stack([bm25.get_scores(words(queries[q])) for q in qids])
    runs = {"minilm": _rows(dense, doc_ids, qids, qrels), "bm25": _rows(sparse, doc_ids, qids, qrels)}
    CACHE.mkdir(exist_ok=True)
    np.savez(out, **{f"{k}_{part}": np.stack(v[i]) for k, v in runs.items() for i, part in ((0, "rel"), (1, "sc"))})
    return runs


# ------------------------------------------------------------------ report

def _fmt(r):
    return "skipped" if r.skipped else ("error" if r.error else f"{r.value:.4f}")


def run(n_sentences):
    rows = []

    def add(group, metric, y, p, **kw):
        t = time.perf_counter()
        r = compare(metric, y, p, **kw)
        causes = ([c.key for c in r.causes] if r.confirmed
                  else [f"unconfirmed: {c.key}" for c in r.causes] or (["unexplained"] if r.status == "mismatch" else []))
        rows.append({"group": group, "metric": metric,
                     "settings": ", ".join(f"{k}={v!r}" for k, v in kw.items()),
                     "values": {k: _fmt(v) for k, v in r.results.items()},
                     "result": "agree" if r.status == "agree" else ", ".join(f"`{c}`" for c in causes) or r.status,
                     "notes": r.notes, "seconds": time.perf_counter() - t})

    t0 = time.perf_counter()
    refs, hyps = wmt14(n_sentences)
    info = {"mt_s": time.perf_counter() - t0}
    g = f"WMT14 de-en, opus-mt ({len(hyps)} sentences)"
    add(g, "bleu", refs, hyps)
    add(g, "bleu", refs, hyps, tokenize="13a")
    add(g, "bleu", refs, hyps, tokenize="13a", smooth=True)
    add(g, "bleu", refs, hyps, tokenize="13a", aggregation="sentence", smooth=True)
    add(g, "chrf", refs, hyps)
    add(g, "chrf", refs, hyps, word_order=2)

    refs, systems = summeval()
    for s in (0, 7, 15):
        g = f"SummEval system {s} (100 articles, 11 refs)"
        for metric in ("rouge1", "rouge2", "rougeL", "rougeLsum"):
            add(g, metric, refs, systems[s])
        add(g, "rouge1", refs, systems[s], use_stemmer=True)
        add(g, "rougeLsum", refs, systems[s], use_stemmer=True)

    t0 = time.perf_counter()
    runs = scifact_runs()
    info["ir_s"] = time.perf_counter() - t0
    for name, (rel, sc) in runs.items():
        g = f"SciFact, {'MiniLM' if name == 'minilm' else 'BM25'} ({len(rel)} queries, top {TOP})"
        add(g, "ndcg", rel, sc, top_k=10)
        add(g, "ndcg", rel, sc)
        add(g, "map", rel, sc)
        add(g, "map", rel, sc, top_k=10)
        add(g, "mrr", rel, sc)
        add(g, "precision_at_k", rel, sc, top_k=10)
        add(g, "recall_at_k", rel, sc, top_k=10)
        add(g, "hit_rate", rel, sc, top_k=10)
        info[f"{name}_ties"] = int(sum(len(s) - len(np.unique(s)) for s in sc))
        info[f"{name}_nonpos"] = int(sum((s <= 0).sum() for s in sc))
        info[f"{name}_empty"] = int(sum(r.sum() == 0 for r in rel))
    return rows, info


def markdown(rows, info, versions) -> str:
    libs = []
    for r in rows:
        libs += [k for k in r["values"] if k not in libs]
    out = ["# metric-diff: text generation and ranking on real system outputs", "",
           "- **Translation:** `Helsinki-NLP/opus-mt-de-en` (beam 4) on the first sentences of WMT14 de-en "
           "(newstest2014), one reference each.",
           "- **Summarisation:** SummEval (`mteb/summeval`): system summaries of 100 CNN/DailyMail articles, "
           "11 human references each. The system summaries are lowercased and tokenized; the references are not.",
           f"- **Retrieval:** BEIR SciFact test queries, top {TOP} candidates by `all-MiniLM-L6-v2` cosine "
           "similarity and by BM25 (`rank_bm25`), scored against the official judgments. "
           f"Tied scores within a query's candidates: MiniLM {info['minilm_ties']}, BM25 {info['bm25_ties']}; "
           f"scores <= 0: MiniLM {info['minilm_nonpos']}, BM25 {info['bm25_nonpos']}; queries with no relevant "
           f"document in the top {TOP}: MiniLM {info['minilm_empty']}, BM25 {info['bm25_empty']}.",
           "- Reproduce: `python benchmarks/text_ranking.py` (needs transformers, sentencepiece, rank_bm25 and "
           "about 395 MB of models and data in the Hugging Face cache).",
           "- Datasets and models are downloaded from the Hugging Face Hub, not redistributed; their own licences "
           "and terms of use apply.", "",
           "Versions: " + ", ".join(f"{k} {v}" for k, v in versions.items()), "",
           "| Data | Metric | Settings | " + " | ".join(libs) + " | Result |",
           "|---|---|---|" + "---|" * len(libs) + "---|"]
    for r in rows:
        out.append(f"| {r['group']} | {r['metric']} | {r['settings']} | "
                   + " | ".join(r["values"].get(lib, "") for lib in libs) + f" | {r['result']} |")
    notes = sorted({n for r in rows for n in r["notes"]})
    if notes:
        out += ["", "Notes metric-diff printed:", ""] + [f"- {n}" for n in notes]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", type=int, default=300)
    ap.add_argument("--output")
    args = ap.parse_args()
    t = time.perf_counter()
    rows, info = run(args.sentences)
    versions = {b.name: b.version() for b in resolve(None) if {"text", "ranking"} & set(b.tasks)}
    import transformers

    versions["transformers"] = transformers.__version__
    text = markdown(rows, info, versions)
    text += (f"\n\nModel inference: translation {info['mt_s']:.0f}s, retrieval {info['ir_s']:.0f}s (cached after the "
             f"first run). Total run time: {time.perf_counter() - t:.0f}s.\n")
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
