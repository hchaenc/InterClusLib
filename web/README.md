# interClusLib studio

A web interface for interClusLib: React + Vite in `frontend/` and FastAPI in `backend/`. All computation is done by the library. The backend reads the library's signatures, so the forms follow the library's parameters.

Workflow: **Data** (import, data check, column mapping, preprocessing) → **Cluster** (optionally *suggest k*) → **Compare** → **Export**.

## Run locally

Backend (Python ≥ 3.9):

```bash
cd web/backend
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # installs interClusLib from ../.. in editable mode
.venv/bin/uvicorn app.main:app --port 8000
```

Frontend (Node ≥ 18), in a second terminal:

```bash
cd web/frontend
npm install
npm run dev                                   # http://localhost:5173, /api is proxied to :8000
```

Tests:

```bash
cd web/backend && .venv/bin/python -m pytest
cd web/frontend && npm run typecheck
```

## How it is organized

| Path | Contents |
|---|---|
| `backend/app/meta.py` | Algorithms, distances, normalizers, metrics and figure parameters, read from the library with `inspect.signature` |
| `backend/app/data.py` | Examples, uploads (CSV/Excel), data check, column mapping, preprocessing. Each step makes a new data set, so a run always knows which steps produced its data |
| `backend/app/analysis.py` | Runs, metrics, silhouette values, PCA, comparisons (ARI), k-range jobs in a background thread |
| `backend/app/export.py` | Matplotlib figures (PNG/SVG/PDF) drawn by the library's own classes, label CSVs, pipeline JSON and a Python script that reproduces a run |
| `frontend/src/charts/` | Interactive SVG versions of six library figures (hover, focus on a cluster); the downloaded figure comes from the library |
| `frontend/src/pages/` | The four steps plus the suggest-k page |

## Limits

- Data sets, runs and jobs live in memory. They are lost when the backend restarts, and the backend is single-user.
- Uploads are limited to 50 MB. A k range runs at most 30 fits, and k is limited to n − 1.
- CORS origins are set with `ICL_CORS_ORIGINS` (comma separated; default `http://localhost:5173`).
