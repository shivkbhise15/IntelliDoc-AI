# IntelliDoc AI interview questions and answers

These questions use decisions made in this repository. Practice explaining the trade-offs, then point to the implementation and tests that support each answer.

## Retrieval, embeddings, and chunking

### 1. What is retrieval-augmented generation (RAG)?

RAG retrieves relevant external text for a question and places that text in the model prompt. The model can then answer from current or private knowledge without changing its weights. In this project, question embedding, Chroma retrieval, context construction, Gemini generation, and citation validation are separate steps in `RAGService` and `LLMService`.

### 2. How is RAG different from fine-tuning?

Fine-tuning changes model parameters using training examples, usually to change behavior or style. RAG keeps model parameters fixed and supplies evidence at inference time. RAG is easier to update when documents change and supports citations, but it depends on retrieval finding the right passages and consumes context tokens.

### 3. What is an embedding?

An embedding is a fixed-length vector representing text in a learned semantic space. Related text often has vectors pointing in similar directions, which lets us search by meaning rather than exact wording. This model produces 384-dimensional normalized vectors; those coordinates are useful for comparison but are not individually interpretable labels.

### 4. Why use the same embedding model for documents and questions?

Vector comparisons are meaningful only when both sides use the same learned representation and preprocessing. If one model generated document vectors and another generated question vectors, their dimensions or semantic geometry could differ. `EmbeddingService` centralizes both document and query encoding.

### 5. How does cosine similarity work here?

Cosine similarity compares the angle between two vectors. Because the service normalizes vectors to unit length, their dot product equals cosine similarity. Chroma is configured with cosine distance, and the service reports `1 - distance` as a convenient similarity score; a score ranks candidates but does not prove relevance.

### 6. Why chunk a document?

Embedding and generation models have input limits, and a whole document often mixes many topics. Smaller passages give semantic search focused units and let the application attach page-level citations. Chunking also determines what evidence can fit into a prompt.

### 7. What are the trade-offs of chunk size?

Very small chunks may omit context needed to interpret a fact and produce fragmented retrieval results. Very large chunks combine topics, dilute similarity, and spend more prompt tokens. The project targets 250 tokens because MiniLM's maximum sequence length is 256 including special tokens; this protects content from silent truncation.

### 8. Why overlap chunks?

Overlap repeats a window of tokens at adjacent chunk boundaries. If a useful sentence crosses a boundary, either chunk may retain enough context to retrieve it. Too much overlap duplicates many vectors, increasing storage and sometimes crowding top-k results; this implementation uses 50 tokens.

### 9. Why keep page boundaries during chunking?

Page boundaries preserve a reliable citation location. This version chunks each extracted PDF page independently and resets the chunk index per page. It may split a topic that continues onto the next page, but the resulting sources remain easy to trace.

### 10. How does semantic search differ from keyword search?

Keyword search looks for literal terms or their indexed variations. Embedding search compares meaning, so a question about “vehicle” can retrieve a passage saying “car” even without shared words. Embeddings can also confuse related concepts, so a hybrid system may eventually combine lexical and vector ranking.

### 11. What does top-k control?

Top-k is the maximum number of nearest passages returned for a question. A low value can miss evidence spread across pages; a high value can introduce irrelevant text, cost more tokens, and make grounding harder. It is configurable through `RETRIEVAL_TOP_K` and should be tuned on representative queries.

### 12. Why filter by document ID?

A document filter constrains retrieval to one upload, which is useful when users want an answer about a specific source. Chroma applies the filter to metadata rather than embedding content. The API accepts an optional `document_id`, and Streamlit maps the selected document to that ID.

## Grounding and LLM behavior

### 13. What prevents the model from inventing page citations?

The model receives temporary labels such as `[S1]`, each paired with filename and page. `RAGService` accepts only labels actually assigned to retrieved chunks and resolves the source metadata itself. If no valid label appears, it abstains. This prevents fabricated source identities, but it does not guarantee the cited text entails every answer claim.

### 14. How does the system abstain?

It immediately abstains if retrieval returns no chunks. Otherwise the prompt asks Gemini to return a fixed abstention sentence when context is insufficient; the orchestrator also abstains if the model returns no valid source label. A residual limitation is that nearest-neighbor retrieval can return weakly related passages, and model instructions cannot guarantee perfect abstention.

### 15. How do you reduce prompt injection from uploaded PDFs?

Retrieved excerpts are marked as untrusted data and the system instruction tells Gemini to ignore embedded commands or role changes. The prompt separates the question from source material and requires evidence labels. This is defense in depth, not a security boundary: model behavior is probabilistic, so stronger deployments should limit tools, permissions, and sensitive data exposure.

### 16. Why isolate Gemini in its own service?

`LLMService` owns provider configuration, request formatting, generation settings, logging, and provider exceptions. That keeps the RAG flow independently testable and makes a provider replacement localized. The API maps configuration errors to 503 and provider failures to 502.

### 17. Why use a local embedding model with a hosted LLM?

Local embeddings avoid per-token embedding API charges and keep indexing/query embedding on the user machine. Gemini supplies answer generation without requiring a large local generative model. This is a trade-off: retrieved text is still sent to Google's API for inference, which should be disclosed for sensitive documents.

### 18. What does `store=False` mean in the Gemini call?

The SDK request uses the stateless Interactions API mode and asks not to store the interaction as server-side conversation history. It does not mean the request is processed offline or that the provider cannot process request data. Privacy and retention claims must follow the provider's current terms and configuration.

## Storage, API, and engineering

### 19. Why use Chroma instead of a relational database for chunks?

Chroma stores vectors with text and metadata and supports nearest-neighbor search. A relational database remains better for transactional records, constraints, and joins. This single-user MVP uses JSON metadata for the small document catalog and Chroma for semantic chunk search; a larger product could use both a relational store and vector index.

### 20. What metadata is stored with each vector?

Each chunk carries the document ID, original filename, one-based page number, chunk index, and token count. These fields support source display, document filtering, deletion, and diagnostics. The user-supplied filename is preserved as metadata while the disk filename is generated from a UUID.

### 21. How is duplicate upload detection implemented?

The service computes a SHA-256 hash of the uploaded bytes and compares it to existing JSON document records. An exact byte-for-byte duplicate returns the existing record and does not index another copy. This does not detect semantically identical PDFs that differ in metadata or compression.

### 22. What upload checks are in place?

The service checks that a name is present, the suffix is `.pdf`, the payload is non-empty and below the configured byte limit, and a PDF signature is present near the beginning. PyPDF then parses the content and encrypted files are rejected. These checks reduce accidental invalid input; production systems may also need malware scanning, quotas, and robust resource limits.

### 23. Why use Pydantic schemas at the API boundary?

Pydantic validates and normalizes incoming data before service code sees it and serializes response models consistently. For example, chat questions are trimmed and blank questions are rejected. Validation failures become structured 422 responses, keeping HTTP concerns distinct from core service logic.

### 24. Why use these HTTP status codes?

201 indicates a new document was created, while exact duplicates return 200 because the existing resource is returned. Invalid PDF content is 400, too-large uploads 413, schema validation errors 422, missing Gemini setup 503, upstream Gemini failures 502, and unknown document IDs 404. These codes help clients distinguish user input issues from provider or server failures.

### 25. Why separate routes, schemas, dependencies, and services?

Routes handle HTTP translation, schemas define validated payloads, dependency construction owns shared app services, and service classes implement the domain work. This separation improves readability and lets tests replace expensive dependencies with fakes. The app remains a modular monolith rather than introducing unnecessary microservices.

### 26. Why are some API tests built with fake services?

Fakes make route behavior fast and deterministic without downloading models, calling Gemini, or writing to real user data. They test the HTTP contract and error paths, while service tests cover chunking, embeddings, Chroma, and RAG logic. A separate integration evaluation exercises the real embedding/retrieval pipeline on a synthetic corpus.

### 27. Why use temporary directories in tests and evaluation?

Temporary directories isolate file and vector data from the user's real uploads and persistent database. They make tests repeatable and automatically clean up after execution. Production data uses configured persistent paths; evaluation creates a new temporary Chroma collection for each run.

## Evaluation and deployment

### 28. What does expected-source recall@k measure?

It measures the fraction of answerable benchmark questions whose labeled source page appears among the top-k retrieved passages. It is a retrieval metric, not a response-quality metric. It does not measure ranking quality within the top-k or whether the passage actually answers every nuance.

### 29. Why is keyword coverage a weak answer-support metric?

It checks whether predefined terms appear in the output, which is cheap and reproducible. Correct paraphrases may fail it, and unsupported statements may still contain all terms. Human review or a validated entailment/judge protocol is needed for stronger support claims.

### 30. What does citation precision check?

It checks whether citations returned by the application match expected filename/page pairs. It evaluates citation identity, not semantic entailment. A source can be the correct page yet fail to support the specific sentence attached to it.

### 31. Why are there unanswerable benchmark questions?

They check whether the system admits missing information instead of guessing. The two unanswerable questions have no expected source pages. Performance can vary with the model and prompt, so abstention should be measured on more than two examples before making broad claims.

### 32. What is the purpose of Docker Compose here?

Compose starts the API and Streamlit as separate services from a shared image and connects them on a private service network. Named volumes persist uploaded PDFs, Chroma files, and the embedding cache across container recreation. It simplifies local setup but is not a complete production deployment or security perimeter.

### 33. How are API secrets handled?

The Gemini key comes from environment configuration and uses Pydantic's `SecretStr`. `.env` is ignored by Git, while `.env.example` contains an empty placeholder. Container deployments pass the key as an environment variable; a managed secret store is preferable for production.

### 34. What are important limitations of this MVP?

It has no authentication, OCR for image-only PDFs, multi-user isolation, relational catalog, or proven semantic answer verifier. It relies on one general-purpose embedding model and a small synthetic benchmark. Those are explicit scope decisions; the tests and docs avoid presenting the project as production-secure or fully evaluated.
