"""Same 98 references/MedSAM parents; calibrated GLCM into existing selector.

MATLAB forms/calibrates feature maps and geometry. Python reuses the existing
unsupervised region selector and evaluates projected binary masks. No training.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from scipy.io import loadmat, savemat
from clarius_texture import _cluster_features, _intensity_features
from clarius_auto import automatic_tissue_region
from tools.prepare_clarius_glcm import prepare as prepare_rf
from tools.evaluate_segmentations import evaluate_manifest

BASE=ROOT/'clarius_annotations/verified_evaluation_20261117'
OUT=ROOT/'clarius_annotations/calibrated_glcm_evaluation_20261119'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    references=json.loads((BASE/'reference_manifest.json').read_text())
    prepare_rf(ROOT/'clarius_annotations/manual_segmentation/manifest.json',OUT/'prepared',
               Path(r'C:\Users\abhit\Documents\Hoyt Research\lzop.exe'),[c['id'][:3] for c in references['cases']])
    rf={j['id']:j for j in json.loads((OUT/'prepared/frames.json').read_text())['jobs']}
    env={j['id']:j for j in json.loads((ROOT/'clarius_annotations/matlab_env_gamma08/prepared/frames.json').read_text())['jobs']}
    (OUT/'parents').mkdir(exist_ok=True)
    jobs=[]
    for c in references['cases']:
        for path,key in [('clean_image','clean_sha256'),('reference','reference_sha256')]:
            if digest(c[path])!=c[key]:raise ValueError('Input changed')
        if rf[c['id']]['timestamp_raw']!=env[c['id']]['timestamp_raw']:raise ValueError('RF/ENV timestamps differ')
        with np.load(BASE/'predictions'/(c['id']+'.npz')) as saved:parent=saved['medsam']
        path=OUT/'parents'/(c['id']+'.mat');savemat(path,dict(parent=parent),do_compression=True)
        jobs.append(dict(**rf[c['id']],env_yaml=env[c['id']]['metadata_yml'],clean_image=c['clean_image'],
            parent_mat=str(path),parent_sha256=digest(path),clean_sha256=c['clean_sha256'],reference=c['reference'],
            reference_sha256=c['reference_sha256'],exam=c['exam'],shape_hw=c['shape_hw']))
    (OUT/'jobs.json').write_text(json.dumps(dict(jobs=jobs,reference_provenance=references['reference_provenance']),indent=2))


def select_case(job):
    packet=OUT/'features'/(job['id']+'.mat')
    data=loadmat(packet,simplify_cells=True)
    gray=data['gray_iso'].astype(float);parent=data['parent_iso'].astype(bool)
    configs=np.atleast_1d(data['configs']).tolist()
    if isinstance(configs,dict):configs=[configs]
    projection=data['projection_index'].astype(np.int64);valid=projection>0
    predictions={};details={}
    for cfg in configs:
        maps=cfg['maps'].astype(float);support=np.isfinite(maps).all(-1)&parent
        maps=np.nan_to_num(maps);maps[~support]=0
        names=[str(n).strip() for n in np.atleast_1d(cfg['feature_names'])]
        for combined in (False,True):
            name=str(cfg['name'])+('_combined' if combined else '_glcm')
            features=maps
            weights=None;feature_names=names
            if combined:
                features=np.concatenate((_intensity_features(gray,parent,tuple(np.atleast_1d(cfg['window_pixels']).astype(int))),maps),-1)
                weights=np.array([1/np.sqrt(2),.25]*2+[.35/np.sqrt(8)]*8)
                feature_names=['half_mean','half_std','full_mean','full_std']+names
            try:
                labels=_cluster_features(features,support,3,weights=weights)
                proposal=dict(features=features,labels=labels,feature_names=feature_names,
                              distance_gate_feature_names=names,distance_gate_family='physical_glcm_contrast_entropy')
                selected,audit=automatic_tissue_region(gray,parent,proposal,correlation_quantile=.985)
                selected &= support
                mask=np.zeros(projection.shape,bool)
                mask[valid]=selected.ravel(order='F')[projection[valid]-1]
                # Preserve exact original saved parent containment on PNG grid.
                with np.load(BASE/'predictions'/(job['id']+'.npz')) as saved:mask &= saved['medsam']
                predictions[name]=mask
                details[name]=dict(error=None,automatic=audit,supported_fraction=float(support.mean()),pixels=int(mask.sum()))
            except Exception as error:
                predictions[name]=np.zeros(projection.shape,bool);details[name]=dict(error=repr(error))
    np.savez_compressed(OUT/'predictions'/(job['id']+'.npz'),**predictions)
    (OUT/'details'/(job['id']+'.json')).write_text(json.dumps(dict(id=job['id'],feature_packet_sha256=digest(packet),methods=details),indent=2))
    return job['id'],details


def select():
    jobs=json.loads((OUT/'jobs.json').read_text())['jobs']
    for name in ('predictions','details'):(OUT/name).mkdir(exist_ok=True)
    pending=list(jobs);active=set();completed=0;last_progress=time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        while pending or active:
            for job in pending[:]:
                packet=OUT/'features'/(job['id']+'.mat')
                # Writer saves a few MB in milliseconds. A two-second quiet
                # interval prevents reading a packet still being serialized.
                if packet.exists() and time.time()-packet.stat().st_mtime>2 and len(active)<4:
                    active.add(pool.submit(select_case,job));pending.remove(job)
            if active:
                done,active=wait(active,timeout=1,return_when=FIRST_COMPLETED)
                for future in done:
                    key,details=future.result();completed+=1;last_progress=time.monotonic()
                    print(f'Selected {completed}/{len(jobs)} {key[:3]} errors={[m for m,d in details.items() if d["error"]]}',flush=True)
            else:time.sleep(.5)
            if time.monotonic()-last_progress>1200:raise RuntimeError('No feature progress in 20 minutes; inspect MATLAB extraction')


def score():
    original=json.loads((BASE/'reference_manifest.json').read_text());cases=[]
    for c in original['cases']:
        path=OUT/'predictions'/(c['id']+'.npz')
        with np.load(path) as saved:names=saved.files
        predictions={name:dict(path=str(path),key=name) for name in names}
        old=BASE/'predictions'/(c['id']+'.npz')
        for name,key in [('old_combined','combined_glcm'),('old_glcm','glcm'),('medsam','medsam')]:
            predictions[name]=dict(path=str(old),key=key)
        cases.append(dict(id=c['id'],exam=c['exam'],reference=dict(path=c['reference'],label=255,sha256=c['reference_sha256']),
                          predictions=predictions,evaluation_mask=dict(path=str(old),key='medsam')))
    manifest=dict(cases=cases,reference_provenance=original['reference_provenance'],reference_review_status=original['reference_review_status'])
    path=OUT/'evaluation_manifest.json';path.write_text(json.dumps(manifest,indent=2))
    result=evaluate_manifest(path,OUT/'scores')
    summary={name:dict(**{key:s[key]['mean'] for key in ('ssim','dice','iou')},
        zero_overlap=sum(r['dice']==0 for r in result['rows'] if r['method']==name)) for name,s in result['summary'].items()}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','select','score'])
    args=parser.parse_args();globals()[args.stage]()
