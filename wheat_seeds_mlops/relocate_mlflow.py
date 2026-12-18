"""Repair file-store artifact URI paths after extracting or cloning this project.
Run once before opening the MLflow UI. Changes only local MLflow metadata paths.
"""
from pathlib import Path
import yaml
from schema import ROOT
root=ROOT/'mlruns'
count=0
for path in root.glob('*/meta.yaml'):
    meta=yaml.safe_load(path.read_text())
    meta['artifact_location']=path.parent.resolve().as_uri()
    path.write_text(yaml.safe_dump(meta,sort_keys=False)); count+=1
for path in root.glob('*/*/meta.yaml'):
    meta=yaml.safe_load(path.read_text())
    meta['artifact_uri']=(path.parent/'artifacts').resolve().as_uri()
    path.write_text(yaml.safe_dump(meta,sort_keys=False)); count+=1
print(f'Updated {count} local MLflow metadata files.')
