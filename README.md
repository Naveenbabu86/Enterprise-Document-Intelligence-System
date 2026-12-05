# Enterprise Document Intelligence System

## Key Features

### Document Chat
- General AI chat and conversational chat with one or more uploaded documents.
- Supports PDF, DOCX, and TXT files, drag-and-drop upload, multiple-file upload, and the predefined server dataset.
- Lets users create and switch between named knowledge bases; the Document Library lists indexed files and supports individual deletion.
- Reopens existing knowledge bases and provides Chat History to continue contextual follow-ups.
- Streams chat replies as they are generated. Citations show source filenames, page numbers, and evidence excerpts; preview a cited page's extracted text with the matching excerpt highlighted when available.
- Supports **New Chat**, no-evidence responses, and user-specific isolation.

### Analysis and Summary
- Generates titles, summaries, keywords, language metadata, and page counts for uploaded documents.
- Handles long documents, custom analysis instructions, saved default instructions, background processing, and automatically saved reports.
- Supports human review, approval, feedback requests, and AI regeneration from review notes.

### Document Comparison
- Compares PDF pages or reviews non-PDF/section-based documents to detect added, removed, modified, and unchanged content.
- Aligns matching pages, identifies differences and similarities, and provides an overall comparison summary.
- Supports custom instructions, saved defaults, human review, feedback-based revision, and automatic report saving.

### My Reports
- Lists, searches, filters, paginates, and opens saved analysis and comparison reports.
- Shows review status, reviewer feedback, source filenames, report details, and revision history.
- Downloads saved analysis and comparison reports as PDF or Word (`.docx`) documents.
- Keeps reports isolated by account and allows saved reports to be opened without another LLM call.

### Authentication
- Provides user registration, login, logout, password validation, show/hide password controls, secure browser sessions, and password hashing.
- Keeps knowledge bases, conversations, and reports isolated for each authenticated user.

## Run EDIS locally on Windows

### 1. Clone the repository

Open **Command Prompt** in the folder where you want to keep the project. You can also copy the HTTPS URL from the green **Code** button on GitHub.

```cmd
git clone https://github.com/sunnysavita10/project-01-Enterprise-document-intelligent-system.git
cd project-01-Enterprise-document-intelligent-system
```

### 2. Install uv and select Python 3.12

If `uv` is missing, install it with WinGet and reopen your terminal. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/#winget)

```cmd
winget install --id=astral-sh.uv -e
```

From the project folder, list the available interpreters, install Python 3.12 if needed, and create the `env` virtual environment. `--seed` installs `pip` into it.

```cmd
uv python list
uv python install 3.12
uv venv env --python 3.12 --seed
```

### 3. Activate the environment and install dependencies

In **Command Prompt**, run:

```cmd
env\Scripts\activate.bat
python -m pip install -r requirements.txt
```

In **PowerShell**, run:

```powershell
.\env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 4. Configure `.env`

In **Command Prompt**, create `.env` if it is missing and open it for editing.

```cmd
if not exist .env copy .env.example .env
notepad .env
```

In **PowerShell**, use:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

With the default setup, enter `OPENAI_API_KEY` for chat, analysis, and comparison, and `HF_TOKEN` for Hugging Face embeddings. Groq or Gemini can also be selected through [Configure the language model](#configure-the-language-model).

### 5. Start the app

Run this command from the project folder with the environment active.

```cmd
python -m uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser. Press **Ctrl+C** in the terminal to stop the server.

### Run the standalone Streamlit downloader

Open a separate terminal in the project root, activate `env` as shown above, and run:

```cmd
python -m streamlit run data_downloading_script/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) to choose publishers and the document count. Downloads are saved in `data_downloading_script/downloads/`. The downloader runs independently of the FastAPI app.

## Run EDIS locally on macOS

If `uv` is missing, install it with Homebrew. Other installation methods are available in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```sh
brew install uv
```

Clone the project, create the Python 3.12 environment, and install dependencies.

```sh
git clone https://github.com/sunnysavita10/project-01-Enterprise-document-intelligent-system.git
cd project-01-Enterprise-document-intelligent-system
uv python list
uv python install 3.12
uv venv env --python 3.12 --seed
source env/bin/activate
python -m pip install -r requirements.txt
```

Create `.env` if it is missing, then open it in TextEdit.

```sh
test -f .env || cp .env.example .env
open -e .env
```

Set `OPENAI_API_KEY` and `HF_TOKEN` for the default setup, or see [Configure the language model](#configure-the-language-model) for Groq and Gemini. Save the file, then start the app from the project root.

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). To run the separate [Streamlit downloader](#run-the-standalone-streamlit-downloader), use the same Streamlit command after activating the macOS environment.

## Planned AWS ETL Pipeline

EventBridge Scheduler triggers recurring runs. For an on-demand run, start the state machine manually with the publishers and document count. The pipeline runs independently of the EDIS app and has no Streamlit dependency.

```mermaid
flowchart TD
    Scheduler["EventBridge Scheduler<br/>Recurring runs"] --> Orchestrator
    Manual["Manual start<br/>Publishers and document count"] --> Orchestrator
    Orchestrator["Step Functions Standard<br/>Retries, execution status, and concurrency"] --> PublisherMap

    subgraph PublisherMap["Map state: one parallel branch per publisher"]
        direction LR
        Extract["Extract Lambda<br/>Discover and download publisher documents"] --> Transform["Transform Lambda<br/>Validate, clean, and structure files"]
        Transform --> Load["Load to S3<br/>Write processed data"]
    end

    PublisherMap --> Data[("S3 data bucket<br/>raw/ and processed/")]
    PublisherMap --> Report[("S3 run report<br/>Summary of each run")]
    PublisherMap --> Logs["CloudWatch<br/>Logs and alarms"]

    classDef control fill:#37307d,stroke:#7469b8,color:#fff
    classDef worker fill:#075348,stroke:#2da28f,color:#fff
    class Scheduler,Manual,Orchestrator control
    class Extract,Transform,Load worker
```

Each publisher branch downloads source files into the `raw/` prefix and writes validated outputs to `processed/`. The diagram shows separate Lambda stages for extraction and transformation. Step Functions tracks execution status, S3 holds the run report, and CloudWatch collects worker logs and supports alarms.

## Implementation Status

### Architecture Layers

| Layer | Status | What EDIS Includes |
| --- | --- | --- |
| UI Layer | ✅ | HTML, CSS, and JavaScript. Login, signup, and workspace UI with a collapsible, draggable-width sidebar. |
| API Layer | ✅ | FastAPI endpoints for upload, chat, analysis, comparison, review, and health checks. |
| AI Layer | ✅ | LangChain and LangGraph workflows. OpenAI is the default provider for chat, analysis, and comparison. Groq and Gemini can be selected through `.env`. |
| Data Layer | ✅ | Chroma vector index, SQLite for accounts, and local JSON storage for chat history and review decisions. |
| Cloud / Deployment Layer | ⏳ | A Dockerfile is available. The container build is unverified, and the AWS ECS Fargate deployment workflow is pending. |
| Monitoring / Tracing Layer | ✅ | `structlog` JSONL logs, request IDs, and LangSmith traces. Infrastructure dashboards and alerts are pending. |
| Evaluation Layer | ✅ | An offline Document Chat benchmark that checks factual accuracy, citations, missing evidence, and routing. |
| Security Layer | ✅ | Login, password hashing, JWT support, session ownership, upload validation, and trace masking. |
| Testing Layer | ✅ | GitHub Actions runs Flake8, pytest, dependency auditing, Bandit, and a Docker build on pushes and pull requests. |

### Feature Status

| Feature | Status | What EDIS Includes |
| --- | --- | --- |
| Validation (Pydantic) | ✅ | API schemas, intent routing, and structured result validation. |
| Guardrails | ✅ | One retry for invalid intent, citation ID validation, and a safe response when no evidence is found. |
| Evaluation | ✅ | Seven benchmark cases for Document Chat. |
| MCP Client / Server | ⏳ | Integration is pending. |
| Human-in-the-Loop (HITL) | ✅ | **Approve** and **Request changes** options for Analysis and Compare, with saved review notes. |
| Memory | ✅ | Separate histories for General Chat and Document Chat. Users can resume after a refresh in the same tab or start a **New Chat**. |
| Caching | ✅ | In-memory caches for Analysis and Compare results and Document Chat retrieval. |
| LLM Gateway | ⏳ | Gateway options are documented below. The app currently calls providers directly. |
| Async | ✅ | Upload, dataset loading, analysis, and comparison use async API routes. Blocking operations run in a thread pool. |

## Agentic RAG Architecture

EDIS routes each message to General Chat or the document workflow. Use **Upload Documents** to select local files or **Load Dataset** to preview files from the server folder. Enter a knowledge base name and choose **Create** to index the selected files in a new knowledge base.

```mermaid
flowchart TD
    Upload["Upload Documents and select files"] --> Create
    Dataset["Load Dataset and review files"] --> Create["Name the knowledge base and choose Create"]
    Create --> Index["Parse, chunk, and embed documents"]
    Index --> Chroma[("Session-scoped Chroma index")]
    Index --> FTS[("Session-scoped SQLite FTS5 index")]

    Ask["User question and conversation history"] --> Route{"Does the question need documents?"}
    Route -->|General chat| General["Generate an LLM reply without retrieval"]
    Route -->|Documents required| Ready{"Is a knowledge base available?"}
    Ready -->|No| Load["Ask the user to upload or load documents"]
    Ready -->|Yes| Rewrite["Rewrite a follow-up using document chat history"]
    Rewrite --> Search["Retrieve semantic and keyword candidates independently"]
    Chroma --> Search
    FTS --> Search
    Search --> Fusion["Fuse ranks and deduplicate by chunk ID"]
    Fusion --> Rerank["Rerank candidates and select context"]
    Rerank --> RetryCheck{"Rewritten query returned zero hits?"}
    RetryCheck -->|Yes| Retry["Search once with the original question"]
    RetryCheck -->|No| Evidence{"Chunks available?"}
    Retry --> Evidence
    Evidence -->|No| NoEvidence["Return a no-evidence reply without citations"]
    Evidence -->|Yes| Generate["Generate an answer and source IDs from excerpts"]
    Generate --> Validate{"Answer present with valid source IDs?"}
    Validate -->|No| NoEvidence
    Validate -->|Yes| Sources["Resolve source IDs to filenames, pages, and excerpts"]
    General --> Save["Return the reply and save conversation history"]
    NoEvidence --> Save
    Sources --> Save
```

- **Routing.** Simple greetings receive a direct model reply. Other requests go through a validated intent router. If the route output is invalid, EDIS retries once and asks the user to rephrase if the retry fails.
- **Follow-up query rewrite.** After “What was LIC's solvency ratio?”, the follow-up “And the previous year?” can become “What was LIC's solvency ratio in the previous financial year?” The graph searches with the rewritten query and gives the answer model the original question, recent document-chat history, and retrieved excerpts. With no document-chat history, the graph searches with the original question.
- **Retrieval and citations.** Chroma retrieves semantic matches while SQLite FTS5 uses BM25 to find keyword matches in the authenticated user's selected knowledge base. Reciprocal Rank Fusion combines both rankings and deduplicates by chunk ID. A cross-encoder scores the combined candidates and selects up to four chunks by default. The backend accepts citations only for source IDs included in the current model context. The UI shows the document, page, and excerpt.

Source files include the [document chat graph](app/ai_module/document_chat_graph.py), [routing and answer validation](app/ai_module/document_chat.py), [hybrid retrieval](app/ai_module/retrieval.py), [BM25 and rank fusion](app/ai_module/lexical_index.py), [reranking](app/ai_module/reranking.py), and [conversation orchestration](app/services/conversations.py).

### Configure hybrid retrieval

| Environment variable | Default | What it controls |
| --- | --- | --- |
| `RETRIEVAL_DENSE_CANDIDATES` | `20` | Chroma candidate limit before filtering |
| `RETRIEVAL_LEXICAL_CANDIDATES` | `20` | BM25 candidate limit |
| `RETRIEVAL_MIN_SIMILARITY` | `0.35` | Minimum cosine similarity for the Chroma branch |
| `RETRIEVAL_CONTEXT_SIZE` | `4` | Default context size. API clients can set `top_k` to request 1–12 chunks |
| `RETRIEVAL_RERANKER` | `local` | Use `local`, `cohere`, or `none` to use the fused ranking directly |
| `RETRIEVAL_RERANKER_MODEL` | Provider default | FastEmbed model ID for local reranking or a Cohere Rerank model ID |
| `RETRIEVAL_RERANKER_MIN_SCORE` | `0.1` | Minimum active reranker score on its 0–1 scale. Tune for the selected model |

The local MiniLM cross-encoder runs on CPU and caches its model under the configured storage root. Its first use can download model weights. If it fails, EDIS logs `reranker_unavailable`, uses the fused ranking, and retries the reranker on a later request. To opt into Cohere, set `RETRIEVAL_RERANKER=cohere` and supply `COHERE_API_KEY`. Cohere receives the query and candidate passages for scoring. [Cohere Rerank API](https://docs.cohere.com/v2/reference/rerank)

## Low-level design

- FastAPI routes validate requests and deliver responses. `PortalService` coordinates Analysis and Compare result caching, model execution, and review creation. [API routes](app/api/routes.py) · [PortalService](app/services/document_workflows.py)
- General and document chat serialize messages within each conversation. Different conversations can run concurrently. Document chat rechecks the knowledge-base manifest before saving a reply. [Conversation service](app/services/conversations.py)
- Index writes coordinate per knowledge base. The manifest publishes a batch after Chroma, SQLite FTS5, and source-file writes succeed. Search checks ownership and limits both branches to the published document set. Existing knowledge bases build the keyword index on first search using saved chunks. The locks are scoped to the running app process. [Index service](app/ai_module/retrieval.py) · [Session storage](app/services/session_storage.py)

## Configure the language model

Run the commands below from the project folder after completing the local setup for [Windows](#run-edis-locally-on-windows) or [macOS](#run-edis-locally-on-macos).

Add the API key for each provider you select. OpenAI is the default for document chat, analysis, and comparison. Set `LLM_PROVIDER` to change the provider for analysis and comparison, or `CHAT_LLM_PROVIDER` to override chat separately. Each model variable is optional and accepts a model ID supported by the selected provider.

| Provider | `LLM_PROVIDER` | Model setting and default | API key |
| --- | --- | --- | --- |
| Groq | `groq` | `GROQ_CHAT_MODEL=qwen/qwen3.8-27b` | `GROQ_API_KEY` |
| OpenAI | `openai` | `OPENAI_CHAT_MODEL=gpt-4.1-mini` | `OPENAI_API_KEY` |
| Google Gemini | `google` | `GOOGLE_CHAT_MODEL=gemini-3.5-flash-lite` | `GOOGLE_API_KEY` |

Set `CHAT_LLM_PROVIDER` to override the provider for chat only. For example, `LLM_PROVIDER=groq` and `CHAT_LLM_PROVIDER=openai` use Groq for analysis and comparison and OpenAI for chat. Leave `CHAT_LLM_PROVIDER` blank in `.env` to have chat inherit `LLM_PROVIDER`.

Embeddings have their own settings. With the default `EMBEDDING_PROVIDER=huggingface`, set `HF_TOKEN` in `.env`.

### Save the selection in `.env`

For example, to use OpenAI for all three workflows, update these lines in `.env` and fill in `OPENAI_API_KEY`.

```dotenv
LLM_PROVIDER=openai
CHAT_LLM_PROVIDER=
OPENAI_CHAT_MODEL=gpt-4.1-mini
```

### Windows Command Prompt

Set the provider and model, then start the app in the same Command Prompt window.

```cmd
set "LLM_PROVIDER=openai"
set "OPENAI_CHAT_MODEL=gpt-4.1-mini"
env\Scripts\python.exe -m uvicorn app.main:app --port 8080
```

For Gemini, use `set "LLM_PROVIDER=google"` and `set "GOOGLE_CHAT_MODEL=gemini-3.5-flash-lite"` before the start command. To switch back to Groq, use `set "LLM_PROVIDER=groq"`. For a chat-only override, use `set "CHAT_LLM_PROVIDER=openai"`.

### Windows PowerShell

```powershell
$env:LLM_PROVIDER = "openai"
$env:OPENAI_CHAT_MODEL = "gpt-4.1-mini"
.\env\Scripts\python.exe -m uvicorn app.main:app --port 8080
```

For Gemini, set `$env:LLM_PROVIDER = "google"` and `$env:GOOGLE_CHAT_MODEL = "gemini-3.5-flash-lite"` before starting the app. To switch back to Groq, set `$env:LLM_PROVIDER = "groq"`. For a chat-only override, set `$env:CHAT_LLM_PROVIDER = "openai"`.

Console settings apply to the current terminal and take precedence over the corresponding values in `.env`. The app can still read API keys from `.env`. If the app is already running, stop it with **Ctrl+C**, make the change, and start it again. Open [the local app](http://localhost:8080) after startup.

## LLM Gateway Options

| Gateway | Description |
| --- | --- |
| [LiteLLM](https://docs.litellm.ai/) | Open-source LLM proxy with a unified API, model routing, fallbacks, budgets, and rate limiting. |
| [Portkey](https://portkey.ai/) | AI gateway with model routing, caching, guardrails, and observability. Now branded as Prisma AIRS AI Gateway. |
| [Kong AI Gateway](https://developer.konghq.com/ai-gateway/) | Enterprise API and AI gateway with authentication, traffic management, and AI-specific policies. |
| [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/) | Managed AI gateway with caching, rate limiting, analytics, retries, and model fallbacks. |
| [Helicone](https://www.helicone.ai/) | AI gateway focused on LLM observability, usage monitoring, and request management. |
| [OpenRouter](https://openrouter.ai/) | Hosted, unified API for accessing models from multiple providers. |
| [Azure API Management AI Gateway](https://learn.microsoft.com/en-us/azure/api-management/genai-gateway-capabilities) | Enterprise AI gateway for model access, security, governance, and traffic management. |
| [Databricks Unity Gateway](https://learn.microsoft.com/en-us/azure/databricks/ai-gateway/) | Centralized AI model access, governance, and usage management within Databricks. |

## Automated tests

The **Python CI** workflow runs on GitHub pushes and pull requests using Python 3.12. Flake8 checks the code, and pytest covers workflows, authentication, ownership, and upload validation. CI also audits runtime dependencies with `pip-audit`, scans Python source with Bandit, and builds the Docker image. The workflow needs no API keys.

CI has a temporary exception for four ChromaDB server advisories (`PYSEC-2026-311`, `PYSEC-2026-3813`, `PYSEC-2026-3814`, and `PYSEC-2026-3815`). EDIS uses Chroma's embedded `PersistentClient` with app-generated embeddings. CI still fails on other findings. The unfiltered local command below shows the full audit report. Remove the exceptions when patched versions are available or before enabling a Chroma server. [ChromaDB issue tracker](https://github.com/chroma-core/chroma/issues/7909)

Install `requirements.txt` to run the app. Install `requirements-dev.txt` from the project root to run the development checks. It includes the runtime dependencies.

```powershell
uv pip install -r requirements-dev.txt
$env:PYTHON_DOTENV_DISABLED = "1"
$env:LANGSMITH_TRACING = "false"
$env:LANGSMITH_TRACING_V2 = "false"
.\env\Scripts\python.exe -m flake8 --select E9,F app data_downloading_script tests
.\env\Scripts\python.exe -m pytest -q tests
.\env\Scripts\python.exe -m pip_audit -r requirements.txt
.\env\Scripts\python.exe -m bandit -r app data_downloading_script -ll
```

## Workload limits and background jobs

| Scope | Default |
| --- | --- |
| Chat, upload, dataset indexing, analysis, and comparison | 30 requests per minute and 100 per UTC day for each account |
| Signup and login | 10 attempts per minute per client IP |
| Analysis input | 15 MiB, 150 PDF pages, and 500,000 extracted characters per file |
| Comparison input | 15 MiB, 100 PDF pages, and 500,000 extracted characters per file |
| Background processing | Two active or waiting jobs per account |
| Document chat retrieval | Up to 20 dense and 20 BM25 candidates, cross-encoder reranking, and four final chunks by default |
| Model options | Temperature `0`, a 30-second timeout, and one SDK retry per model |

Override the defaults using [.env.example](.env.example). The workspace queues dataset knowledge base creation, larger uploads, analyses, comparisons, and revisions. Direct Analysis and Compare API clients can submit `background=true` as a form field. A queued response returns `202 Accepted` with a `job_id` and a `Location` header. Poll `GET /api/jobs/{job_id}` with the same account to read the result and review ID. Job status lives in the serving process for up to 30 minutes after completion. Keep one app worker for this queue. Completed reports and quotas use persistent storage.

Parsed copies live under each session's `parsed/` directory. Deleting a session removes its parsed copies, source uploads, and index.

## Run EDIS in Docker

```sh
docker build -t edis .
docker volume create edis-data
docker run --rm -p 8080:8080 --env-file .env --mount source=edis-data,target=/app/output edis
```

The `edis-data` volume retains the default application storage under `/app/output` across container replacements. Keep any custom storage directory inside that mount to retain its contents.

## Custom instructions

Open **Custom instructions** in Analysis & Summary or Compare to set the language, emphasis, or level of detail for that run. Choose **Save as my default** to prefill that workflow for your account. Clear the field and save it to reset the default. Changing the instructions creates a separate cache entry. Document evidence rules and response validation still apply.

## My Reports

Open **My Reports** in the workspace to find saved summaries and comparisons for your account. Search by either filename, filter by report type, and open a result to see its review status and note. A revision links to its previous version. The app saves reports from successful runs, including cached runs, and opens them without calling the model again. Review-only records from earlier versions retain their decision details.

## Human review

Analysis and Compare results start as pending review. Choose **Approve** to accept a result. For a revision, enter a note and choose **Request changes**. EDIS saves the note and immediately generates a fresh result using the original files. The latest review note takes priority over the original custom instructions. Each revision has its own pending review and links to the previous review.

API clients can retrieve the review using `GET /api/reviews/{review_id}` and the `X-Review-ID` header from the original result. To generate a revision, save a `changes_requested` decision and include `revision_of` with the original files in the next Analysis or Compare request.

## Evaluation

### Document Chat evaluation

Run the offline benchmark from the project root using the chat and embedding providers configured in `.env`.

```powershell
.\env\Scripts\python.exe -m app.ai_module.evals
```

The runner creates a synthetic two-page handbook and a temporary Chroma index. It checks answer facts and citation pages, missing evidence, and whether greetings, follow-ups, and an unrelated weather question bypass retrieval. It uses real model and embedding calls with the configured providers. The run keeps its JSON report local and disables LangSmith tracing. Application logs go to stderr.

Exit code `0` means all cases passed, `1` means at least one case failed, and `2` means the evaluation could not start or finish setup.

The following tables describe the broader evaluation plan for EDIS.

### Metrics by business module

| Business module | Evaluation metrics |
| --- | --- |
| Document Parsing | Text extraction accuracy, table extraction accuracy, page mapping |
| Document Chat (RAG) | Faithfulness, answer correctness, answer relevance |
| Retrieval | Context precision, context recall, Recall@K, MRR |
| General Chat | Intent classification, routing accuracy, response quality |
| Document Analysis | Factual correctness, metadata extraction accuracy, completeness |
| Document Summarization | Faithfulness, coverage, coherence |
| Document Comparison | Change detection accuracy, precision, recall, false positives |
| Source Citations | Citation accuracy, page accuracy, evidence support |
| Security | Prompt injection resistance, sensitive data leakage, unauthorized retrieval |
| Performance | Latency, token consumption, cost per request |

### Tools and responsibilities

| Library / Platform | Responsibility |
| --- | --- |
| `pytest` | Deterministic tests and regression testing |
| `ragas` | RAG-specific evaluation metrics |
| `deepeval` | LLM, RAG, and custom evaluation metrics |
| `langsmith` | Datasets, evaluators, experiments, and dashboards |
| `openevals` | Prebuilt and customizable evaluators |
| `pydantic` | Evaluation input and output schema validation |
| Custom Python | Business-specific evaluation logic |
| LLM-as-a-judge | Semantic correctness and qualitative evaluation |
| `locust` | Load and performance testing |

### Evaluation methods and EDIS examples

| Evaluation method | EDIS example |
| --- | --- |
| Deterministic evaluation | Check whether a citation points to the correct page. |
| Reference-based evaluation | Compare the actual answer with the expected answer. |
| Reference-free evaluation | Check whether the retrieved context supports the answer. |
| LLM-as-a-judge | Assess whether a summary is meaningful and complete. |
| Human evaluation | Have a domain expert verify the answer. |
| Component-level evaluation | Evaluate the retriever or parser in isolation. |
| End-to-end evaluation | Evaluate a complete application workflow. |

## Caching

Analysis and Compare use a per-process `cachetools` cache. Successful results are scoped to the authenticated user and kept for up to one hour, with at most 100 entries shared across both workflows. A hit skips document parsing and model calls. Look for `cache_hit` or `cache_miss` in the application logs and, when enabled, in the LangSmith trace.

Document Chat caches retrieved chunks for up to five minutes, with at most 128 entries per process. A hit reuses the chunks for the same account, knowledge base, search query, embedding profile, document set, and result limit. Index updates and deletions clear the affected knowledge base's entries. A hit saves the embedding and vector search, and the model still generates the reply using the current conversation. Look for `retrieval_cache_hit` and `retrieval_cache_miss` in the logs.

The table outlines the local setup and options for distributed caching and monitoring.

| Phase | Technology |
| --- | --- |
| Local development | `cachetools` |
| Local distributed testing | Redis / Valkey with Docker |
| AWS production | AWS ElastiCache for Valkey |
| Cache monitoring | Prometheus / CloudWatch |
| Cache visualization | Grafana / CloudWatch Dashboard |
| LLM cost and latency monitoring | LangSmith |

### Caching tools by requirement

| Requirement | Recommended tool |
| --- | --- |
| Local in-memory caching | `cachetools` |
| Local persistent caching | `diskcache` |
| Asynchronous caching | `aiocache` |
| FastAPI response caching | `fastapi-cache2` |
| Distributed caching | Redis / Valkey |
| LLM response caching | LangChain Cache |
| Semantic caching | `RedisSemanticCache` / GPTCache |
| AWS production caching | AWS ElastiCache |
| Provider-level prompt caching | OpenAI / Anthropic / Gemini |
| Frontend and static content caching | AWS CloudFront |

## Observability

EDIS currently provides structured JSON logs with request IDs and the `GET /api/health` endpoint. The table below describes the proposed deployment setup.

| Layer | Tools | What they monitor |
| --- | --- | --- |
| **AI / LLM Observability** | LangSmith / Langfuse | prompts, retrieval, tool calls, tokens, model traces, evals |
| **Application / Infrastructure Observability** | OpenTelemetry + Prometheus + Grafana / CloudWatch | CPU, memory, HTTP latency, error rate, service traces, infra health |

### Where traces appear

| Situation | LangSmith | Langfuse Cloud | Langfuse Self-hosted |
| --- | --- | --- | --- |
| Local app traces | LangSmith web UI | Langfuse web UI | Your Langfuse UI |
| ECS traces | LangSmith web UI | Langfuse web UI | Your Langfuse UI |

### Enable LangSmith tracing

1. In LangSmith, create an EDIS agent and an API key in the same workspace. Put the key in your local `.env` as `LANGSMITH_API_KEY`. Set `LANGSMITH_ENDPOINT` if your workspace uses a regional API endpoint.
2. From the project root, get the exact name of the agent's Local tracing environment. Replace `your-agent-id` with the ID from LangSmith.

   ```text
   .\env\Scripts\python.exe -c "from dotenv import load_dotenv; from langsmith import Client; load_dotenv(); agent = Client().agents.retrieve('your-agent-id'); print(next(e.tracer_session_name for e in agent.environments if e.environment == 'LOCAL'))"
   ```

3. Add these values to your local `.env`, using the name printed by the command.

   ```dotenv
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=<your-workspace-api-key>
   LANGSMITH_PROJECT=<local-tracer-session-name>
   ```

4. Restart the app and run a chat or analysis request. Open the EDIS agent and its Local environment in LangSmith. Match the trace's `request_id` with the `X-Request-ID` response header or the JSON logs.

Tracing is opt-in and requires an API key and a tracing project name. Operation and model traces retain timings and selected metadata. The trace client hides inputs and outputs and replaces raw error text with a reference to the application logs.

On ECS, inject `LANGSMITH_API_KEY` from AWS Secrets Manager. Set `LANGSMITH_TRACING=true` and use the Production environment's `tracer_session_name` as `LANGSMITH_PROJECT`. Set the region endpoint if required. [LangSmith compatibility settings](https://docs.langchain.com/langsmith/create-an-agent#configure-integrations-that-require-a-project-name) · [ECS secrets](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/secrets-envvar-secrets-manager.html)
