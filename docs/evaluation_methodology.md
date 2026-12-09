# Evaluation methodology

## Benchmark dataset

`evaluation_dataset.json` defines a small synthetic four-page field guide and ten questions: eight answerable questions with known source pages and two questions whose answers are intentionally absent. This keeps evaluation repeatable and avoids including private user documents in the repository.

## Run retrieval-only evaluation

From the project root:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rag
```

The evaluator loads the configured local embedding model, chunks the sample pages using the same tokenizer and overlap settings as ingestion, creates a temporary Chroma collection, and retrieves the configured top-k chunks for each question. The temporary vector collection is removed when the process exits. A JSON report is written to `docs/evaluation_results/latest.json`.

If the model is already cached and you need to run without Hugging Face network access, set offline mode in PowerShell before running the command:

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m scripts.evaluate_rag
```

Retrieval relevance is measured as expected-source recall@k: the share of answerable questions for which at least one expected source page appears in the top-k results. The two unanswerable questions are excluded from this recall calculation because there is no relevant source page to retrieve.

## Run answer, citation, and abstention checks

Configure `GEMINI_API_KEY` in the project `.env` and run:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rag --with-llm
```

This sends the ten benchmark questions through the real RAG service and Gemini. It adds:

- **Reference keyword coverage:** proportion of expected answer terms found verbatim in the generated response.
- **Citation precision:** proportion of returned filename/page citations that match an expected source.
- **Expected citation recall:** proportion of expected source pages returned for answerable cases.
- **Abstention accuracy:** proportion of all cases where the abstained flag matches the expected answerability label.

The command skips LLM metrics and records the reason if Gemini is not configured. Retrieval metrics are still generated. A skipped check is not a successful answer-quality evaluation.

## Limitations

This is a small, synthetic smoke benchmark, not a statistically representative evaluation. The expected-source labels are hand-authored, and one page per question makes citation matching relatively easy. Keyword coverage is only a rough proxy for support: a correct paraphrase may miss the expected phrase, while an unsupported response may contain it. Citation precision checks the cited page, not whether each sentence is logically entailed by that page. Abstention behavior depends on model output and can vary by model version or prompt. For stronger evaluation, add documents from the target domain, multiple reviewers, adversarial or ambiguous cases, retrieval ranking metrics (MRR/nDCG), and a carefully validated entailment or human-judgment protocol.
