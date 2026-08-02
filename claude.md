# Docmind — Local RAG App

## Priority order (important)
1. Simplicity first. Reuse my existing code wherever it works.
   Don't rebuild or restructure something that isn't broken.
2. Minimum viable first. Get the core app working before adding
   tooling like CI, pre-commit, or a full test suite — those come
   later, as a separate deliberate step, not bundled into the first
   build.
3. When in doubt, ask before adding scope I didn't explicitly
   request.

## What this project is
A fully local, private document Q&A app. Upload PDF/CSV/TXT files,
ask questions, get answers grounded ONLY in the uploaded documents.
Portfolio piece for AI/ML engineering job applications — code quality
and testing rigor matter as much as functionality.

## Stack (do not substitute without asking)
- Python 3.11+, uv for package management
- LangChain: langchain-community, langchain-ollama, langchain-chroma
- Ollama, local only: llama3.1:8b (answers), nomic-embed-text (embeddings)
- Chroma, persistent local vector store
- Streamlit UI

## Hardware constraint
8GB VRAM. Only llama3.1:8b + nomic-embed-text may be resident at
once. Never suggest or pull additional models without asking first.

## Functionality requirements
- Sidebar: upload/list/remove PDF, CSV, TXT (multi-file). Removing a
  file must delete its chunks from Chroma by filename metadata.
- Chat: answers ONLY from uploaded docs. Retrieve top 4 chunks,
  cosine similarity threshold ~0.5 (tunable). Below threshold, reply
  exactly: "Insufficient data in the provided documents." Never fall
  back to general knowledge.
- Every answer shows its source filename(s).
- Temperature 0.
- Chunking: RecursiveCharacterTextSplitter, ~512 tokens, ~60 overlap.
- Ingestion is idempotent — hash file content, no duplicate chunks
  on re-upload.
- Cache the Ollama client and Chroma collection with
  @st.cache_resource.

## Quality bar (non-negotiable)
- Pre-commit hooks: ruff (lint+format), mypy, bandit
- pip-audit for dependency vulnerabilities
- pytest coverage for: chunking, ingestion idempotency, retrieval
  threshold logic, insufficient-data fallback
- GitHub Actions CI running all of the above + pytest on every push

## Workflow rules
- Always use context7 to verify current LangChain/langchain-ollama/
  langchain-chroma APIs before writing code — these packages change
  often, don't guess from training data.
- Work in a feature branch, never commit directly to main.
- Run tests and all quality checks yourself before opening a PR. Fix
  failures yourself, don't hand back failing code.
- After opening a PR, wait for CodeRabbit's review, fix flagged
  issues, push, and repeat until CodeRabbit has no unresolved
  comments.
- Never merge a PR yourself — stop and tell me it's ready for my
  review and manual merge.
- Give me a short status update after each major step (audit done,
  build done, tests passing, PR opened, CodeRabbit round N complete).
  Don't over-explain — I'm learning as I go, keep it brief.
- I'm new to this — if you make a non-obvious design choice, say why
  in one line, not a lecture.

## Known history
I attempted this project once before and it didn't work. My old
attempt is in old-attempt/, including any error logs I left there.
Audit it before building anything new — tell me what's worth keeping,
what needs fixing, and what should be rebuilt, with reasons. Wait for
my approval before touching any code.