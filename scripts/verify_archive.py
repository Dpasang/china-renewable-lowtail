"""Verify delivered file hashes and core scientific invariants."""
from pathlib import Path
import csv,hashlib,json,ast
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
for row in csv.DictReader((ROOT/'SHA256_MANIFEST.csv').open(encoding='utf-8')):
    p=ROOT/row['path']
    assert p.is_file(),row['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path']
for p in ROOT.rglob('*.py'):
    if '.git' not in p.parts:ast.parse(p.read_text(encoding='utf-8'))
for p in ['CITATION.cff','.zenodo.json']:json.loads((ROOT/p).read_text(encoding='utf-8'))
from subprocess import run
import sys
run([sys.executable,str(ROOT/'lowtail/check_results.py')],check=True)
print('Archive hashes, Python syntax, citation metadata and low-tail consistency: passed')
