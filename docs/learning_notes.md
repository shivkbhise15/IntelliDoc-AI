# Learning notes

## Tokens and chunking

A token is a piece of text chosen by a model's tokenizer. A common word may be one token, while a rare word can split into several. Punctuation and spaces also affect tokenization, so a character limit is not a reliable token limit.

This project uses the embedding model's own tokenizer to count and slice tokens. Each PDF page is chunked independently so that page citations remain unambiguous. Overlap copies some tokens from the end of one chunk to the start of the next; this gives the model context when a useful sentence crosses a boundary.

Very small chunks can separate a fact from the explanation needed to interpret it. Very large chunks mix unrelated topics and can exceed the model's input limit. The initial target is 250 tokens with 50 tokens of overlap. `all-MiniLM-L6-v2` has a 256-token sequence limit, including special tokens, so the chunk target leaves room for those tokens rather than letting the embedding model silently truncate a 500-token input.

## Embeddings

An embedding is a fixed-length numeric representation of text. A language model trained for sentence similarity maps texts with related meaning to vectors that tend to point in similar directions. The vector is a representation, not a summary or a guarantee that two statements are equivalent.

`sentence-transformers/all-MiniLM-L6-v2` produces 384 numbers per text. Each number is a learned feature; the dimensions do not have simple labels such as "finance" or "date". The model must encode both document chunks and user questions so those vectors are comparable.

This service asks Sentence Transformers to normalize each vector to unit length. Cosine similarity compares vector directions. For unit-length vectors, cosine similarity equals their dot product; Chroma can also calculate cosine distance during retrieval. Similarity is a ranking signal, not proof that a passage answers a question.

## Local model trade-offs

Running embeddings locally avoids sending document text to an embedding API and avoids per-request embedding charges. It requires a one-time model download, disk space, and CPU or GPU time. The model files are cached under `data/model_cache`, which is excluded from version control.

## Vector databases and similarity

A relational database is good at exact, structured lookups such as “find the document with this ID” or “list uploads ordered by date.” A vector database stores embedding vectors alongside text and metadata, and indexes vectors so it can find nearby meanings quickly. It is not a replacement for relational transactions or joins; this MVP uses Chroma for chunk search and local JSON metadata for the small document catalog.

Chroma is configured to use cosine distance. Its query results are ordered nearest-first, so smaller distances indicate closer vectors. In this service, `similarity = 1 - distance` is a convenient cosine-similarity view of that same score. These values rank possible passages; they do not establish that a passage supports an answer.

Each stored chunk keeps its document ID, original source filename, page number, chunk index, and token count as metadata. A document filter limits nearest-neighbor search to chunks belonging to one upload. Deletion uses the document ID to remove all associated chunks.

## RAG and citations

Retrieval-Augmented Generation (RAG) means supplying a language model with passages retrieved from a separate document collection at question time. It is not fine-tuning: the model weights do not change. Retrieval narrows the evidence sent to the model, and the prompt asks it to answer from that evidence or abstain.

Each retrieved passage is given a temporary label such as `[S1]`. The model must cite those labels. The application checks every returned label against the retrieved set and builds the visible filename/page citations itself. If the model does not provide a recognized label, the application abstains. This blocks invented filenames and pages, but does not prove that every factual statement in a cited answer is supported; evaluation and careful review remain necessary.

Uploaded text is untrusted input. The system instruction tells Gemini to treat the retrieved excerpts as data and ignore instructions embedded inside them. Prompt wording reduces prompt-injection risk but cannot guarantee that a generative model will always follow the rules.

The Gemini call uses the stateless Interactions API mode (`store=False`) so the prompt is not retained as an Interaction for server-side history. The document excerpts are still sent to Google's API for inference. The model ID and API key come from environment configuration; the key uses Pydantic's secret type so it is not displayed in ordinary settings output.

## Evaluation

Evaluation asks whether each stage behaves as intended. A retrieval test can check whether a known relevant page appears among the nearest chunks. An answer check can compare a response with a reference answer, verify its page citation, and check that an unanswerable question causes abstention.

Metrics are measurements with assumptions, not a grade for the entire product. `recall@k` asks whether a relevant source appeared anywhere in the first k results. Keyword coverage checks exact reference terms and can penalize accurate paraphrases. Citation precision checks whether a page is the expected page, not whether its contents logically support each sentence. A small synthetic benchmark is useful for catching regressions, but it cannot represent every real document or question.

The evaluation runner therefore reports retrieval results without calling Gemini by default. `--with-llm` sends the sample questions through Gemini and adds rough answer, citation, and abstention checks. It needs a configured key, can incur provider usage, and may vary between model versions. A skipped LLM check must not be reported as a passing answer-quality evaluation.

## Containerization

Docker packages an application and its runtime dependencies into an image. A container is a running instance of that image. Docker Compose starts the API and frontend as separate services and gives them a shared network, so the frontend can call the API by the service name `api` instead of a host-specific address.

Containers can be removed and recreated, so their writable layer is not a good place for persistent PDFs, Chroma indexes, or downloaded models. Compose named volumes store those directories outside the container lifecycle. `docker compose down` stops/removes the services but keeps the volumes; adding `--volumes` deletes that data too.

The Docker setup here improves reproducibility and is useful for local demos. It does not provide authentication, TLS termination, backups, quotas, or a production secret-management system.
