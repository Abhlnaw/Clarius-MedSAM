"""Summarize MATLAB ROI measurements; no image formation or segmentation."""
import argparse
import csv
from collections import defaultdict
import hashlib
import html
import json
import math
from pathlib import Path
import statistics

KEYS=['Domain','Levels','WindowPL','IsoSpacingMm','OffsetStep','Property','Direction','Weighting']


def number(row,name):
    try:return float(row[name])
    except (ValueError,KeyError):return float('nan')


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report(root):
    root=Path(root);config=json.loads((root/'report.json').read_text());jobs=json.loads((root/'jobs.json').read_text())['jobs']
    if config['failures']:raise ValueError('MATLAB reported failures')
    with (root/'measurements.csv').open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    seen=set();groups=defaultdict(list);reference={}
    for r in rows:
        key=(r['Case'],r['Region'],*(r[k] for k in KEYS))
        if key in seen:raise ValueError('Duplicate measurement')
        seen.add(key);groups[(r['Region'],*(r[k] for k in KEYS))].append(r)
        if r['Region']=='reference':reference[(r['Case'],*(r[k] for k in KEYS))]=r
    expected_cases={j['id'] for j in jobs};assert {r['Case'] for r in rows}==expected_cases
    for j in jobs:
        for field,key in [('raw','raw_sha256'),('metadata_yml','yaml_sha256'),('clean_image','clean_sha256'),('roi_mat','roi_mat_sha256')]:
            assert hashlib.sha256(Path(j[field]).read_bytes()).hexdigest()==j[key],j['id']
        if 'env_yaml_sha256' in j:assert hashlib.sha256(Path(j['env_yaml']).read_bytes()).hexdigest()==j['env_yaml_sha256']
        for path,digest in j['mask_source_hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    summary=[];paired=[]
    for key,group in groups.items():
        values=[number(r,'Mean') for r in group];valid=[v for v in values if math.isfinite(v)]
        spread=[number(r,'Std') for r in group if math.isfinite(number(r,'Std'))]
        summary.append(dict(Region=key[0],**dict(zip(KEYS,key[1:])),Cases=len(group),ValidCases=len(valid),
            MeanOfCaseMeans=statistics.mean(valid) if valid else float('nan'),
            BetweenCaseStd=statistics.pstdev(valid) if valid else float('nan'),
            MeanWithinRegionStd=statistics.mean(spread) if spread else float('nan')))
    for r in rows:
        if r['Region']=='reference':continue
        ref=reference.get((r['Case'],*(r[k] for k in KEYS)))
        if ref is None:continue
        paired.append(dict(Case=r['Case'],Region=r['Region'],**{k:r[k] for k in KEYS},
            ReferenceMean=number(ref,'Mean'),RegionMean=number(r,'Mean'),
            MeanDifference=number(r,'Mean')-number(ref,'Mean'),
            StdDifference=number(r,'Std')-number(ref,'Std'),
            NormalizedContrastMeanDifference=number(r,'NormalizedMean')-number(ref,'NormalizedMean'),
            ReferenceStatus=ref['Status'],RegionStatus=r['Status']))
    write_csv(root/'parameter_summary.csv',summary);write_csv(root/'paired_reference_differences.csv',paired)
    text=f'''# GLCM measurements in frozen regions

{len(jobs)} cases; {len(rows)} measurement rows. No new segmentation, training, Dice or SSIM calculation.

Every row records the region, signal domain, levels, pulse-length window, achieved millimeter window, isotropic spacing, offset, property, and weighting. Both endpoints of every GLCM pair must be in the region. Region interiors and vessel exclusions are taken directly from the supplied masks.

## Properties

- Contrast: sum(P * (i-j)^2). Raw units depend on gray levels; NormalizedMean/Std also divide contrast by (levels-1)^2.
- Homogeneity: sum(P / (1+(i-j)^2)).
- Energy: sqrt(sum(P^2)). This is square-root angular second moment.
- Correlation: covariance divided by marginal standard deviations. Constant marginals are undefined (NaN), not silently assigned 1.

These are the existing Python/scikit-image homogeneity and energy definitions. MATLAB graycoprops uses 1+abs(i-j) homogeneity and unsquared-root energy; those differ. Correlation's constant-region NaN policy is explicit.

## Sampling and weights

MATLAB forms the RF envelope, anti-aliases it before downsampling, and resamples in physical millimeters. Signal amplitudes use linear interpolation; masks use nearest-neighbor labels via the calibrated RF/ENV/PNG mapping. Both envelope and log B-mode derive from the same resampled RF envelope. Quantization is image-wide and shared between masks, never fitted separately to each ROI or local window. The full square window is contained in the image; at least 50% of its samples must be valid inside the ROI. Zero envelope samples are excluded under the existing convention.

At spacing 0.13 mm and offset step 1, horizontal/axial distances are 0.13 mm and diagonal distances are approximately 0.184 mm. Isotropic pixels do not make those offset lengths equal.

Four directional measurements are always retained. AllDirections rows additionally report:

- equal: equal direction weights (0.25 each).
- distance: weights proportional to physical offset magnitude (about 0.2071 for each axial/horizontal direction, 0.2929 for each diagonal).
- inverse_distance: weights inversely proportional to distance (the opposite assignment).

The PI's intended offset-weighting rule remains unconfirmed. No signal-amplitude weighting is applied. Distance weighting is a sensitivity comparison, not a correction that makes diagonal and axial texture equivalent.

## Mean and standard deviation

Within a direction, local window measurements have equal weight. Across directions, each direction receives its chosen total weight, split equally over its finite windows. Undefined values are excluded and the weights renormalized.

Mean = sum(w*x)/sum(w). Std = sqrt(sum(w*(x-Mean)^2)/sum(w)): a descriptive population SD, not a standard error or unbiased sample estimate. For aggregate rows, BetweenDirectionStd measures spread between the directional means, and WithinDirectionStdRms measures spread within directions. Their squared values sum to Std squared.

ValidMeasurements, PairSupportedMeasurements, UndefinedMeasurements and Status expose missing/constant/empty-region cases. Overlapping windows are correlated; EffectiveMeasurements is only the weight-based effective count, not an independent sample count.

parameter_summary.csv gives equal-case macro means and between-case SD separately from within-region SD. paired_reference_differences.csv subtracts the same-case reference measurement at the exact same settings. Feature agreement alone does not establish anatomical segmentation accuracy. Partial ROI windows differ in shape/support; small or thin masks may have few valid measurements. Two cycles per pulse and sound speed 1540 m/s remain explicit assumptions.

## Files

- measurements.csv / measurements.mat: all directional and weighted measurements.
- paired_reference_differences.csv: saved-region minus verified-region feature differences.
- parameter_summary.csv: macro summaries at fixed settings.
- report.json: MATLAB processing settings, per-region registration and resampling audits.
- jobs.json: frozen input provenance and hashes.

Source images, raw data and saved masks were hash-checked and unchanged. This report measures the selected cases only; it does not imply a full 98-case sweep unless cases_requested is 98.
'''
    (root/'README.md').write_text(text,encoding='utf-8')
    # A searchable table makes all directional values visible, without choosing
    # an offset weighting as the scientifically preferred convention.
    fields=['Case','Region',*KEYS,'Mean','Std','BetweenDirectionStd','ValidMeasurements','Status']
    header=''.join('<th>'+html.escape(k)+'</th>' for k in fields)
    body=''.join('<tr>'+''.join('<td>'+html.escape(r[k])+'</td>' for k in fields)+'</tr>' for r in rows)
    page=r'''<!doctype html><meta charset="utf-8"><title>GLCM ROI measurements</title><style>body{font:15px Arial;margin:20px}table{border-collapse:collapse}th,td{border:1px solid #ddd;padding:6px}th{position:sticky;top:0;background:#eee}input{padding:8px;width:80%}</style><h1>GLCM measurements in frozen regions</h1><p>Filter rows with words such as: reference Envelope Contrast AllDirections distance. All words must match.</p><p><a href="README.md">Definitions and protocol</a> | <a href="measurements.csv">All measurements</a> | <a href="paired_reference_differences.csv">Differences from reference</a></p><input placeholder="Filter measurements" oninput="filter(this.value)"><table><thead><tr>HEADER</tr></thead><tbody>BODY</tbody></table><script>function filter(value){const words=value.toLowerCase().trim().split(/\s+/);for(const row of document.querySelectorAll('tbody tr')){const t=row.textContent.toLowerCase();row.hidden=!words.every(w=>t.includes(w));}}</script>'''
    (root/'review.html').write_text(page.replace('HEADER',header).replace('BODY',body),encoding='utf-8')
    print(json.dumps(dict(cases=len(jobs),rows=len(rows),paired_rows=len(paired),source_files_unchanged=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);report(p.parse_args().output)
