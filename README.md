# Aegis Meeting Intelligence Platform

Enterprise-grade meeting intelligence with **JWT authentication**, **RBAC authorization**, **validated ingestion**, **hybrid retrieval**, **RAG Q&A**, and an **offline evaluation harness**.

## Architecture

```
Dataset JSON → Ingestion Pipeline → Repository + Chunk Index
                                        ↓
              Auth (JWT/RBAC) → FastAPI → Hybrid Search / RAG / Analytics
                                        ↓
                              Streamlit Dashboard + Eval Reports
```

### Pipelines

| Pipeline | Description |
|----------|-------------|
| **Ingestion** | Discover → validate → enrich → persist audit → chunk → index |
| **Retrieval** | Hybrid sparse TF-IDF (40%) + dense chunk vectors (60%) |
| **RAG** | Retrieve evidence → cite sources → rule-based or LLM answer |
| **Evaluation** | ROUGE-L / topic F1 / Recall@k / MRR vs ground truth |
| **Auth** | JWT login, roles: `admin`, `analyst`, `viewer`, customer scoping |

## Project structure

```
meeting-intelligence/
├── src/
│   ├── auth/           # JWT + RBAC
│   ├── ingestion/      # Validation + chunking pipeline
│   ├── retrieval/      # Hybrid search + RAG
│   ├── evaluation/     # Metrics + runner
│   ├── observability/  # Request IDs + pipeline timers
│   ├── api.py          # Secured REST API
│   └── bootstrap.py    # Service wiring
├── dashboard/app.py    # Streamlit UI with login + eval
├── pipelines/          # CLI entry points
├── eval/queries.yaml   # Labeled retrieval benchmark
└── reports/            # Generated eval reports
```

## Setup

```bash
cd meeting-intelligence
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Dataset path: `../interview-assignment/dataset` (100 meetings).

## Run

### API (terminal 1)

```bash
python main.py
```

- Swagger: http://localhost:8000/docs
- Health: http://localhost:8000/health

### Dashboard (terminal 2)

```bash
streamlit run dashboard/app.py
```

- UI: http://localhost:8501

### Demo credentials

| User | Password | Role | Scope |
|------|----------|------|-------|
| admin | admin123 | admin | all customers |
| analyst | analyst123 | analyst | Nova Retail only |
| viewer | viewer123 | viewer | read-only |

### Authenticated API example

```bash
# Login
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"admin\",\"password\":\"admin123\"}"

# Hybrid search (replace TOKEN)
curl "http://localhost:8000/search?q=SSO%20outage" -H "Authorization: Bearer TOKEN"

# RAG query
curl -X POST http://localhost:8000/rag/query \
  -H "Authorization: Bearer TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"Which customers had SSO outages?\"}"
```

## Pipelines (CLI)

```bash
# Ingestion + reindex
python pipelines/run_ingestion.py

# Full evaluation report
python pipelines/run_evaluation.py
```

## Tests

```bash
set AUTH_DISABLED=true
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

## API endpoints (selected)

| Method | Endpoint | Permission |
|--------|----------|------------|
| POST | `/auth/login` | public |
| GET | `/health` | public |
| POST | `/ingest/run` | ingest:run |
| GET | `/search?q=...` | search:read |
| GET | `/retrieval/debug?q=...` | search:read |
| POST | `/rag/query` | rag:query |
| GET | `/eval/full` | eval:read |
| POST | `/eval/run` | eval:run |

## Optional LLM features

Set `OPENAI_API_KEY` for:
- `POST /meetings/{id}/summarize?use_llm=true`
- `POST /rag/query` with `"use_llm": true`

## Design decisions

- **Monolith with pipeline modules** — clear boundaries without microservice overhead
- **Hybrid retrieval** — keyword precision + semantic chunk recall, offline-friendly
- **RBAC + customer scope** — analyst sees only scoped customer meetings
- **Evaluation harness** — compares sparse vs hybrid retrieval on labeled queries
- **Ingestion audit trail** — every run persisted to `data/audit/last_ingestion.json`

## Demo script (5 min)

1. Login as **admin** in dashboard sidebar
2. **Overview** → 100 meetings, compliance top topic
3. **Search** → "SCIM provisioning" → show sparse + dense scores
4. **RAG Q&A** → "Which customers had SSO outages?" → citations with timestamps
5. **Evaluation** → run harness → hybrid Recall@5 vs sparse
6. Login as **analyst** → scoped to Nova Retail only
7. API `/docs` → live authenticated query
