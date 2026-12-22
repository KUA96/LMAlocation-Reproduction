"""Resolve each Inspector in an independent frozen import tree."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXTRACTORS = Path(__file__).with_name("inspector_extractors")
SOURCES = {
    "lexical": ("G1", "lexical"),
    "syntactic": ("G1", "syntactic"),
    "semantic": ("G1", "semantic"),
    "pragmatic": ("G2", "pragmatic"),
    "syntax": ("G1", "grammatical"),
    "language_error": ("formal", "language_error"),
}

def source_manifest():
    result = {}
    for category, (version, name) in SOURCES.items():
        path = EXTRACTORS / name
        main = path / f"{name}_evidence.py"
        hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(path.glob("*.py"))}
        result[category] = dict(version=version, entry=str(main.relative_to(ROOT)), files=hashes)
    return result

def collect(job):
    version, name = SOURCES[job['category']]
    path = EXTRACTORS / name
    command = [sys.executable,'-B',str(Path(__file__).with_name('inspector_worker.py')),str(path),str(ROOT),name]
    try:
        p = subprocess.run(command,input=json.dumps(job,ensure_ascii=False),text=True,encoding='utf8',capture_output=True,
                           env={**os.environ,'PYTHONIOENCODING':'utf-8','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'},timeout=130)
        if p.returncode:
            raise RuntimeError(p.stderr[-2500:])
        value = json.loads(p.stdout)
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        value = dict(evidence_status='unavailable', evidence={}, unknown_items=[str(exc)])
    return {'category':job['category'],'inspector_version':version,'supporting_evidence':[],
            'contradicting_evidence':[],'unknown_items':[],'structural_relations':[],
            'source_coordinates':[], **value}
