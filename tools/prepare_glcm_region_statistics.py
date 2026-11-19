"""Package EXISTING masks for MATLAB GLCM measurements; no inference/resampling.

Defaults to the same 98 cases and all saved methods plus the verified mask.
Use --cases 080 --methods reference old_combined envelope_L32_PL10_glcm for a pilot.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.io import savemat
from tools.evaluate_segmentations import load_mask


def prepare(source,output,cases=None,methods=None):
    source=Path(source).resolve();output=Path(output).resolve()
    jobs_path=source/'jobs.json';manifest_path=source/'evaluation_manifest.json'
    jobs=json.loads(jobs_path.read_text())['jobs']
    manifests={c['id']:c for c in json.loads(manifest_path.read_text())['cases']}
    if cases:
        unknown=set(cases)-{j['id'][:3] for j in jobs}
        if unknown:raise ValueError(f'Unknown cases: {unknown}')
        jobs=[j for j in jobs if j['id'][:3] in cases]
    output.mkdir(parents=True,exist_ok=True);(output/'masks').mkdir(exist_ok=True)
    prepared=[]
    for j in jobs:
        for field,hash_field in [('raw','raw_sha256'),('metadata_yml','yaml_sha256'),('clean_image','clean_sha256')]:
            if hashlib.sha256(Path(j[field]).read_bytes()).hexdigest()!=j[hash_field]:
                raise ValueError(f'Changed source: {j[field]}')
        c=manifests[j['id']];specs={'reference':c['reference'],**c['predictions']}
        if methods:
            if set(methods)-specs.keys():raise ValueError('Unknown method')
            specs={n:specs[n] for n in methods}
        masks=[];hashes={}
        for name,spec in specs.items():
            mask=load_mask(spec,source)
            if list(mask.shape)!=j['shape_hw']:raise ValueError('Mask grid differs')
            masks.append(dict(name=name,mask=mask))
            path=Path(spec['path']);path=path if path.is_absolute() else source/path
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        dest=output/'masks'/(j['id']+'.mat')
        savemat(dest,dict(masks=np.asarray(masks,dtype=object)),do_compression=True)
        prepared.append(dict(**j,roi_mat=str(dest),roi_mat_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                             roi_names=list(specs),mask_source_hashes=hashes,
                             env_yaml_sha256=hashlib.sha256(Path(j['env_yaml']).read_bytes()).hexdigest()))
    config=dict(jobs=prepared,source_manifest=str(manifest_path),
                purpose='Describe frozen reference/predicted ROIs, no segmentation or mask scoring',
                weighting='Offset magnitude, not signal amplitude; all directional values preserved')
    (output/'jobs.json').write_text(json.dumps(config,indent=2))
    print(f'Prepared {len(prepared)} cases; {len(prepared[0]["roi_names"])} frozen ROIs each')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'clarius_annotations/calibrated_glcm_evaluation_20261119')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',nargs='+');p.add_argument('--methods',nargs='+')
    a=p.parse_args();prepare(a.source,a.output,a.cases,a.methods)
