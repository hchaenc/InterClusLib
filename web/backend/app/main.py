"""HTTP API. Start it from web/backend with:  .venv/bin/uvicorn app.main:app --reload"""
import json
import os
from typing import Any, Optional

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from . import analysis, data, export
from .meta import meta
from .store import store

app = FastAPI(title="interClusLib web API")

# The Vite dev server runs on another port; in production the frontend is served from the same origin.
origins = os.environ.get('ICL_CORS_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173').split(',')
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=['*'], allow_headers=['*'])


@app.exception_handler(data.UserError)
async def user_error(_: Request, exc: data.UserError):
    return JSONResponse(status_code=422, content={'detail': str(exc)})


@app.exception_handler(data.NotFound)
async def not_found(_: Request, exc: data.NotFound):
    return JSONResponse(status_code=404, content={'detail': str(exc.args[0]) if exc.args else 'not found'})


# ---------------------------------------------------------------- request bodies

class RenameBody(BaseModel):
    columns: dict[str, str]


class PreprocessBody(BaseModel):
    steps: list[dict[str, Any]]


class RunBody(BaseModel):
    dataset_id: str
    algorithm: str
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: Optional[list[str]] = None


class KRangeBody(BaseModel):
    dataset_id: str
    algorithm: str
    params: dict[str, Any] = Field(default_factory=dict)
    k_min: int = 2
    k_max: int = 8
    metrics: Optional[list[str]] = None


# ---------------------------------------------------------------- meta

@app.get('/api/health')
def health():
    return {'status': 'ok'}


@app.get('/api/meta')
def get_meta():
    return meta()


# ---------------------------------------------------------------- data sets

@app.get('/api/examples')
def examples():
    return [{'name': k, 'title': v[0]} for k, v in data.EXAMPLES.items()]


@app.post('/api/datasets/examples/{name}')
def load_example(name: str):
    return data.summary(data.from_example(name))


@app.post('/api/datasets/upload')
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise data.UserError("files over 50 MB are not accepted")
    return data.summary(data.from_upload(file.filename or 'upload.csv', content))


@app.get('/api/datasets/{dataset_id}')
def get_dataset(dataset_id: str):
    return data.summary(data.get_dataset(dataset_id))


@app.get('/api/datasets/{dataset_id}/intervals')
def get_intervals(dataset_id: str):
    return data.intervals_payload(data.get_dataset(dataset_id))


@app.get('/api/datasets/{dataset_id}/check')
def check(dataset_id: str, metric: Optional[str] = None):
    return data.check(data.get_dataset(dataset_id), metric)


@app.post('/api/datasets/{dataset_id}/rename')
def rename(dataset_id: str, body: RenameBody):
    return data.summary(data.rename_columns(data.get_dataset(dataset_id), body.columns))


@app.get('/api/datasets/{dataset_id}/versions')
def dataset_versions(dataset_id: str):
    return data.versions(data.get_dataset(dataset_id))


@app.post('/api/datasets/{dataset_id}/preprocess')
def preprocess(dataset_id: str, body: PreprocessBody):
    return data.summary(data.preprocess(data.get_dataset(dataset_id), body.steps))


# ---------------------------------------------------------------- runs

@app.post('/api/runs')
def create_run(body: RunBody):
    run = analysis.create_run(body.dataset_id, body.algorithm, body.params, body.metrics)
    return analysis.run_payload(run)


@app.get('/api/runs')
def list_runs(dataset_id: Optional[str] = None):
    runs = [r for r in store.runs.values() if dataset_id is None or r.dataset_id == dataset_id]
    return [analysis.run_payload(r, full=False) for r in sorted(runs, key=lambda r: r.created)]


@app.get('/api/runs/{run_id}')
def get_run(run_id: str):
    return analysis.run_payload(analysis.get_run(run_id))


class MetricsBody(BaseModel):
    metrics: list[str]


@app.post('/api/runs/{run_id}/metrics')
def add_metrics(run_id: str, body: MetricsBody):
    return analysis.run_payload(analysis.add_metrics(analysis.get_run(run_id), body.metrics))


@app.delete('/api/runs/{run_id}')
def delete_run(run_id: str):
    analysis.get_run(run_id)
    store.runs.pop(run_id, None)
    return {'deleted': run_id}


@app.get('/api/runs/{run_id}/silhouette')
def run_silhouette(run_id: str):
    return analysis.silhouette(analysis.get_run(run_id))


@app.get('/api/runs/{run_id}/pca')
def run_pca(run_id: str):
    return analysis.pca(analysis.get_run(run_id))


@app.get('/api/compare')
def compare(a: str, b: Optional[str] = None, reference: Optional[str] = None):
    if (b is None) == (reference is None):
        raise data.UserError("give either b (a run id) or reference (a column name)")
    run_b = analysis.get_run(b) if b else None
    return analysis.compare(analysis.get_run(a), run_b, reference)


@app.get('/api/runs/{run_id}/figure/{kind}')
def run_figure(run_id: str, kind: str, format: str = 'png', dpi: int = 150, params: str = '{}'):
    try:
        parsed = json.loads(params)
    except json.JSONDecodeError as exc:
        raise data.UserError(f"params is not valid JSON: {exc}") from exc
    content, media = export.figure(analysis.get_run(run_id), kind, parsed, format, max(50, min(dpi, 600)))
    return Response(content, media_type=media,
                    headers={'Content-Disposition': f'attachment; filename="{run_id}_{kind}.{format}"'})


@app.get('/api/runs/{run_id}/export/code')
def export_code(run_id: str):
    return Response(export.code(analysis.get_run(run_id)), media_type='text/x-python')


@app.get('/api/runs/{run_id}/export/pipeline')
def export_pipeline(run_id: str):
    return Response(export.pipeline_json(analysis.get_run(run_id)), media_type='application/json')


@app.get('/api/runs/{run_id}/export/labels.csv')
def export_labels(run_id: str, with_data: bool = False):
    name = f"{run_id}_{'data' if with_data else 'labels'}.csv"
    return Response(export.labels_csv(analysis.get_run(run_id), with_data), media_type='text/csv',
                    headers={'Content-Disposition': f'attachment; filename="{name}"'})


# ---------------------------------------------------------------- background jobs

@app.post('/api/jobs/k-range')
def k_range(body: KRangeBody):
    job = analysis.start_k_range(body.dataset_id, body.algorithm, body.params, body.k_min, body.k_max, body.metrics)
    return analysis.job_payload(job)


@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    job = store.jobs.get(job_id)
    if job is None:
        raise data.NotFound(f"job {job_id} not found")
    return analysis.job_payload(job)


@app.delete('/api/jobs/{job_id}')
def cancel_job(job_id: str):
    job = store.jobs.get(job_id)
    if job is None:
        raise data.NotFound(f"job {job_id} not found")
    job.cancel.set()
    return analysis.job_payload(job)
