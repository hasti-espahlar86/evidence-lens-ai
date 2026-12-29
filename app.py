"""EvidenceLens web service. Run: uvicorn app:app --host 127.0.0.1 --port 8000"""
from collections import OrderedDict
from pathlib import Path
import json
import os
import secrets
import threading
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from audit import audit
from engine import (EvidenceIndex, MAX_FILES, MAX_FILE_BYTES, MAX_TOTAL_BYTES,
                    MAX_TOTAL_CHARS, parse_document, segment_pages)

ROOT = Path(__file__).resolve().parent
MODE = os.environ.get('EVIDENCELENS_EMBEDDING', 'lsa').lower()
TTL = 3600
MAX_WORKSPACES = 12
index_store = OrderedDict()
lock = threading.RLock()
app = FastAPI(title='EvidenceLens AI', version='1.0.0', docs_url='/api/docs', redoc_url=None)


@app.middleware('http')
async def security_headers(request, call_next):
    length = request.headers.get('content-length')
    if length and length.isdigit() and int(length) > MAX_TOTAL_BYTES + 1024 * 1024:
        from fastapi.responses import JSONResponse
        return JSONResponse({'detail':'Request exceeds upload budget.'}, status_code=413)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Frame-Options'] = 'DENY'
    return response


def demo_chunks():
    result = []
    for doc in json.loads((ROOT / 'demo.json').read_text(encoding='utf-8')):
        result.extend(segment_pages(doc['source'], doc['pages']))
    return result


def _cleanup(now):
    for k in list(index_store):
        if now - index_store[k][0] > TTL:
            index_store.pop(k)


def register(index, sample=False):
    now = time.monotonic()
    key = secrets.token_urlsafe(24)
    with lock:
        _cleanup(now)
        while len(index_store) >= MAX_WORKSPACES:
            index_store.popitem(last=False)
        index_store[key] = (now, index)
    return {'workspace_id':key, 'sample':sample, 'expires_in_seconds':TTL, **index.describe()}


def lookup(key):
    with lock:
        _cleanup(time.monotonic())
        if key not in index_store:
            raise HTTPException(404, 'Workspace expired or missing. Create a new workspace.')
        _, index = index_store.pop(key)
        index_store[key] = (time.monotonic(), index)
        return index


def build(chunks, sample=False):
    if sum(len(c.text) for c in chunks) > MAX_TOTAL_CHARS:
        raise ValueError('Combined extracted text exceeds 250,000 characters.')
    return register(EvidenceIndex(chunks, mode=MODE), sample=sample)


@app.get('/', include_in_schema=False)
def home():
    return FileResponse(ROOT / 'index.html', media_type='text/html')


@app.get('/api/health')
def health():
    return {'status':'ok', 'requested_embedding':MODE, 'storage':'ephemeral in-memory', 'network':'No external calls in default mode.'}


@app.post('/api/demo')
def demo():
    return build(demo_chunks(), sample=True)


@app.post('/api/audit-demo')
def audit_demo():
    chunks=[]
    for doc in json.loads((ROOT / 'audit-demo.json').read_text(encoding='utf-8')):
        chunks.extend(segment_pages(doc['source'],doc['pages']))
    return build(chunks,sample=True)


class AuditRequest(BaseModel):
    workspace_id: str = Field(min_length=10,max_length=80)


@app.post('/api/audit')
def audit_workspace(body: AuditRequest):
    return audit(lookup(body.workspace_id).chunks)


@app.post('/api/workspaces')
async def upload(files: list[UploadFile] = File(...)):
    if not 1 <= len(files) <= MAX_FILES:
        raise HTTPException(400, f'Upload 1–{MAX_FILES} files.')
    chunks, names, size = [], set(), 0
    try:
        for file in files:
            name = (file.filename or 'file').replace('\\', '/').split('/')[-1]
            if name in names:
                raise ValueError('Duplicate document filename; rename and try again.')
            names.add(name)
            blob = await file.read(MAX_FILE_BYTES + 1)
            size += len(blob)
            if size > MAX_TOTAL_BYTES:
                raise ValueError('Total upload exceeds 12 MB.')
            chunks.extend(await run_in_threadpool(parse_document, name, blob))
        return await run_in_threadpool(build, chunks)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        for file in files:
            await file.close()


class Question(BaseModel):
    workspace_id: str = Field(min_length=10, max_length=80)
    question: str = Field(min_length=2, max_length=500)


@app.post('/api/query')
def query(body: Question):
    q = body.question.strip()
    if len(q) < 2:
        raise HTTPException(400, 'Question is empty.')
    return lookup(body.workspace_id).search(q)


@app.delete('/api/workspaces/{workspace_id}')
def delete_workspace(workspace_id: str):
    with lock:
        index_store.pop(workspace_id, None)
    return {'cleared':True}
