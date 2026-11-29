# metric-diff: text generation and ranking on real system outputs

- **Translation:** `Helsinki-NLP/opus-mt-de-en` (beam 4) on the first sentences of WMT14 de-en (newstest2014), one reference each.
- **Summarisation:** SummEval (`mteb/summeval`): system summaries of 100 CNN/DailyMail articles, 11 human references each. The system summaries are lowercased and tokenized; the references are not.
- **Retrieval:** BEIR SciFact test queries, top 100 candidates by `all-MiniLM-L6-v2` cosine similarity and by BM25 (`rank_bm25`), scored against the official judgments. Tied scores within a query's candidates: MiniLM 3, BM25 24; scores <= 0: MiniLM 0, BM25 0; queries with no relevant document in the top 100: MiniLM 22, BM25 35.
- Reproduce: `python benchmarks/text_ranking.py` (needs transformers, sentencepiece, rank_bm25 and about 395 MB of models and data in the Hugging Face cache).
- Datasets and models are downloaded from the Hugging Face Hub, not redistributed; their own licences and terms of use apply.

Versions: sklearn 1.9.1, torchmetrics 1.9.0, torcheval 0.0.7, evaluate 0.4.6, sacrebleu 2.6.0, nltk 3.10.4, rouge_score 0.1.2, pytrec_eval 0.5.11, transformers 5.24.0

| Data | Metric | Settings | torchmetrics | evaluate | sacrebleu | nltk | rouge_score | sklearn | pytrec_eval | torcheval | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WMT14 de-en, opus-mt (300 sentences) | bleu |  | 0.2749 | 0.3165 | 31.6528 | 0.2749 |  |  |  |  | `text_scale`, `bleu_tokenize`, `nltk_short_hypotheses` |
| WMT14 de-en, opus-mt (300 sentences) | bleu | tokenize='13a' | 0.3165 | 0.3165 | 31.6528 | 0.3165 |  |  |  |  | `text_scale`, `nltk_short_hypotheses` |
| WMT14 de-en, opus-mt (300 sentences) | bleu | tokenize='13a', smooth=True | 0.3166 | 0.3167 | 31.6528 | 0.3165 |  |  |  |  | `text_scale`, `bleu_smoothing`, `nltk_short_hypotheses` |
| WMT14 de-en, opus-mt (300 sentences) | bleu | tokenize='13a', aggregation='sentence', smooth=True | 0.2951 | 0.3536 | 31.0634 | 0.3098 |  |  |  |  | `text_scale`, `bleu_smoothing` |
| WMT14 de-en, opus-mt (300 sentences) | chrf |  | 0.5565 | 57.4213 | 57.4213 |  |  |  |  |  | `text_scale`, `chrf_word_order` |
| WMT14 de-en, opus-mt (300 sentences) | chrf | word_order=2 | 0.5565 | 55.6475 | 55.6475 |  |  |  |  |  | `text_scale` |
| SummEval system 0 (100 articles, 11 refs) | rouge1 |  | 0.4599 | 0.4599 |  |  | 0.4599 |  |  |  | agree |
| SummEval system 0 (100 articles, 11 refs) | rouge2 |  | 0.2340 | 0.2340 |  |  | 0.2340 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 0 (100 articles, 11 refs) | rougeL |  | 0.3188 | 0.3186 |  |  | 0.3188 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 0 (100 articles, 11 refs) | rougeLsum |  | 0.4263 | 0.3186 |  |  | 0.3188 |  |  |  | `rougelsum_sentences`, `evaluate_rouge_bootstrap` |
| SummEval system 0 (100 articles, 11 refs) | rouge1 | use_stemmer=True | 0.4712 | 0.4713 |  |  | 0.4712 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 0 (100 articles, 11 refs) | rougeLsum | use_stemmer=True | 0.4349 | 0.3247 |  |  | 0.3248 |  |  |  | `rougelsum_sentences`, `evaluate_rouge_bootstrap` |
| SummEval system 7 (100 articles, 11 refs) | rouge1 |  | 0.5078 | 0.5079 |  |  | 0.5078 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 7 (100 articles, 11 refs) | rouge2 |  | 0.2774 | 0.2775 |  |  | 0.2774 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 7 (100 articles, 11 refs) | rougeL |  | 0.3702 | 0.3705 |  |  | 0.3702 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 7 (100 articles, 11 refs) | rougeLsum |  | 0.4728 | 0.3705 |  |  | 0.3702 |  |  |  | `rougelsum_sentences`, `evaluate_rouge_bootstrap` |
| SummEval system 7 (100 articles, 11 refs) | rouge1 | use_stemmer=True | 0.5208 | 0.5211 |  |  | 0.5208 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 7 (100 articles, 11 refs) | rougeLsum | use_stemmer=True | 0.4833 | 0.3782 |  |  | 0.3779 |  |  |  | `rougelsum_sentences`, `evaluate_rouge_bootstrap` |
| SummEval system 15 (100 articles, 11 refs) | rouge1 |  | 0.4708 | 0.4711 |  |  | 0.4708 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 15 (100 articles, 11 refs) | rouge2 |  | 0.2422 | 0.2424 |  |  | 0.2422 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 15 (100 articles, 11 refs) | rougeL |  | 0.3224 | 0.3224 |  |  | 0.3224 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 15 (100 articles, 11 refs) | rougeLsum |  | 0.4401 | 0.3224 |  |  | 0.3224 |  |  |  | `rougelsum_sentences`, `evaluate_rouge_bootstrap` |
| SummEval system 15 (100 articles, 11 refs) | rouge1 | use_stemmer=True | 0.4828 | 0.4830 |  |  | 0.4828 |  |  |  | `evaluate_rouge_bootstrap` |
| SummEval system 15 (100 articles, 11 refs) | rougeLsum | use_stemmer=True | 0.4493 | 0.3311 |  |  | 0.3311 |  |  |  | `rougelsum_sentences`, `evaluate_rouge_bootstrap` |
| SciFact, MiniLM (300 queries, top 100) | ndcg | top_k=10 | 0.6451 |  |  |  |  | 0.6451 | 0.6451 |  | agree |
| SciFact, MiniLM (300 queries, top 100) | ndcg |  | 0.6770 |  |  |  |  | 0.6770 | 0.6770 |  | agree |
| SciFact, MiniLM (300 queries, top 100) | map |  | 0.6032 |  |  |  |  | 0.6032 | 0.6032 |  | agree |
| SciFact, MiniLM (300 queries, top 100) | map | top_k=10 | 0.5986 |  |  |  |  | skipped | 0.5959 |  | `map_cutoff` |
| SciFact, MiniLM (300 queries, top 100) | mrr |  | 0.6110 |  |  |  |  |  | 0.6110 |  | agree |
| SciFact, MiniLM (300 queries, top 100) | precision_at_k | top_k=10 | 0.0883 |  |  |  |  |  | 0.0883 | 0.0883 | agree |
| SciFact, MiniLM (300 queries, top 100) | recall_at_k | top_k=10 | 0.7833 |  |  |  |  |  | 0.7833 |  | agree |
| SciFact, MiniLM (300 queries, top 100) | hit_rate | top_k=10 | 0.7933 |  |  |  |  |  | 0.7933 |  | agree |
| SciFact, BM25 (300 queries, top 100) | ndcg | top_k=10 | 0.6544 |  |  |  |  | 0.6544 | 0.6544 |  | agree |
| SciFact, BM25 (300 queries, top 100) | ndcg |  | 0.6790 |  |  |  |  | 0.6790 | 0.6790 |  | agree |
| SciFact, BM25 (300 queries, top 100) | map |  | 0.6155 |  |  |  |  | 0.6155 | 0.6155 |  | agree |
| SciFact, BM25 (300 queries, top 100) | map | top_k=10 | 0.6170 |  |  |  |  | skipped | 0.6091 |  | `map_cutoff` |
| SciFact, BM25 (300 queries, top 100) | mrr |  | 0.6233 |  |  |  |  |  | 0.6233 |  | agree |
| SciFact, BM25 (300 queries, top 100) | precision_at_k | top_k=10 | 0.0850 |  |  |  |  |  | 0.0850 | 0.0850 | agree |
| SciFact, BM25 (300 queries, top 100) | recall_at_k | top_k=10 | 0.7803 |  |  |  |  |  | 0.7803 |  | agree |
| SciFact, BM25 (300 queries, top 100) | hit_rate | top_k=10 | 0.7967 |  |  |  |  |  | 0.7967 |  | agree |

Notes metric-diff printed:

- nltk has no tokenizer argument: metric-diff splits on whitespace (text.split()), as most users do.
- sklearn: skipped, sklearn's average_precision_score has no cut-off k

Model inference: translation 0s, retrieval 0s (cached after the first run). Total run time: 290s.
