"""Report same-case calibrated GLCM region-selection changes against references."""
import csv
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'clarius_annotations/calibrated_glcm_evaluation_20261119'


def main():
    result=json.loads((OUT/'scores/metrics.json').read_text())
    manifest=json.loads((OUT/'evaluation_manifest.json').read_text())
    jobs=json.loads((OUT/'jobs.json').read_text())['jobs']
    rows={(r['case'],r['method']):r for r in result['rows']}
    names=list(result['summary'])
    assert len(rows)==len(result['rows'])==98*len(names)
    summary=[]
    for name in names:
        scores=[r for r in result['rows'] if r['method']==name]
        errors=sum(bool(json.loads((OUT/'details'/(c['id']+'.json')).read_text())['methods'].get(name,{}).get('error')) for c in jobs)
        summary.append(dict(method=name,ssim=float(np.mean([r['ssim'] for r in scores])),
            dice=float(np.mean([r['dice'] for r in scores])),iou=float(np.mean([r['iou'] for r in scores])),
            zero_overlap=sum(r['dice']==0 for r in scores),dice_below_half=sum(r['dice']<.5 for r in scores),
            runtime_errors=errors))
    transitions=[]
    for name in names:
        if name.startswith('old_') or name=='medsam':continue
        baselines=['old_combined'] if name.endswith('_combined') else ['old_glcm','old_combined']
        for baseline in baselines:
            a=[rows[(c['id'],name)]['dice'] for c in jobs];b=[rows[(c['id'],baseline)]['dice'] for c in jobs]
            transitions.append(dict(method=name,baseline=baseline,
                old_zero_now_any=sum(y==0 and x>0 for x,y in zip(a,b)),
                old_zero_now_dice_at_least_half=sum(y==0 and x>=.5 for x,y in zip(a,b)),
                new_zero_previously_positive=sum(y>0 and x==0 for x,y in zip(a,b)),
                improved=sum(x>y+1e-8 for x,y in zip(a,b)),worse=sum(x<y-1e-8 for x,y in zip(a,b))))
    for filename,data in [('summary.csv',summary),('failure_transitions.csv',transitions)]:
        with (OUT/filename).open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    # Confirm unchanged native references, image inputs and byte-prepared RF.
    for c in jobs:
        for path,key in [('raw','raw_sha256'),('metadata_yml','yaml_sha256'),('clean_image','clean_sha256'),
                         ('parent_mat','parent_sha256'),('reference','reference_sha256')]:
            assert hashlib.sha256(Path(c[path]).read_bytes()).hexdigest()==c[key],c['id']
    lines=['# Same 98-image calibrated GLCM comparison','',
        'The original 98 verified image/reference pairs and saved full-image MedSAM parents are unchanged. Exclusions 006/045 and the authorized 021 contour closure remain unchanged.',
        'This experiment replaces the texture inputs to the existing unsupervised appearance grouping and region selector. No CNN or supervised classifier is trained. Reference masks are read only for scoring and review.', '',
        '| Method | SSIM | Dice | IoU | Zero overlap / 98 | Dice below 0.5 | Errors |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summary:lines.append(f'| {r["method"]} | {r["ssim"]:.4f} | {r["dice"]:.4f} | {r["iou"]:.4f} | {r["zero_overlap"]} | {r["dice_below_half"]} | {r["runtime_errors"]} |')
    lines+=['','## Changes in failure cases','',
        '| Updated method | Baseline | Old zero now any overlap | Old zero now Dice >= 0.5 | Newly zero | Improved Dice | Worse Dice |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in transitions:lines.append(f'| {r["method"]} | {r["baseline"]} | {r["old_zero_now_any"]} | {r["old_zero_now_dice_at_least_half"]} | {r["new_zero_previously_positive"]} | {r["improved"]} | {r["worse"]} |')
    lines+=['','## Fixed protocol','',
        '- MATLAB forms RF Hilbert envelopes, anti-aliases and resamples at 0.130 mm isotropic spacing, then computes contrast and entropy separately in four directions. No direction averaging.',
        '- Two predeclared settings: 32 levels/10 pulse lengths, and the supplied 64 levels/5 pulse lengths. Envelope and 60 dB RF-derived B-mode are separate inputs. Two cycles per pulse is the supplied assumption.',
        '- Features cover the RF field without reference-mask cropping. Their sampled maps interpolate onto the isotropic grid. Unsupported full-window borders remain unsupported.',
        '- RF/ENV timestamps match for all 98 cases. RF/ENV delays, sample rates, receive-line geometry and the exact full-frame MATLAB export pixel-center transform define the cross-grid mapping. Unsupported geometry fails explicitly.',
        '- Cases 081, 082, 083, 099 and 100 have unequal leading-sample delays. RF depth is shifted -0.1155 mm relative to the first stored ENV sample using the metadata; the other 93 cases have equal delays. Delay interpretation follows the [Clarius raw-data format](https://github.com/clariusdev/research/blob/master/docs/raw-data-format.md). This metadata mapping is not an independently measured registration.',
        '- The original parent is sampled on that physical grid; predictions project to the original 1418 by 853 reference grid using MATLAB-computed nearest-label indices and are intersected with the original saved parent.',
        '- Existing deterministic k-means (maximum 3 groups), candidate scoring, brightness limits and spatial cleanup remain. Combined rows retain the existing four brightness-statistic channels and feature weights; GLCM-only rows use just the two directional GLCM feature types.',
        '- q0.985 is retained as the seed-distance percentile, applied to the new contrast/entropy channels because correlation is no longer a feature. This is an explicit channel adapter; old correlation/GLSZM behavior is unchanged.',
        '- The selector still uses its existing relative 256-square shape-processing grid. Physical calibration applies to GLCM sampling; morphological rules were not re-tuned.', '',
        '## Interpretation','',
        'Zero overlap means no predicted foreground pixel intersects the reference. Any overlap alone does not establish that the correct region was selected; Dice and visual review distinguish marginal overlap from useful segmentation. Dice >= 0.5 is a descriptive cutoff, not a clinical criterion.',
        'This compares the updated workflow as a whole: descriptors, physical windows, directional handling, input domain and the named distance-gate channels differ from the earlier display-pixel implementation. It does not isolate resampling as the cause of a score change.',
        'The configurations were fixed before the full run. Comparing them on this previously inspected dataset is exploratory; no independent generalization claim follows. Repeated captures can share an examination. Full-frame SSIM includes shared background.', '',
        'Representative visual review: case 080 changes from zero overlap to Dice 0.895; case 001 gains liver overlap but still includes substantial tissue below the reference (Dice 0.645); case 029 changes from Dice 0.858 to zero overlap. These examples show why fewer zero-overlap cases is not equivalent to precise liver-only segmentation. See representative_comparison.png.', '',
        'See review.html for all images, scores/per_image.csv for every paired score, and failure_transitions.csv for the counts above. Runtime exceptions remain empty predictions in scoring.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'visual_masks').mkdir(exist_ok=True);ui=[]
    for c,spec in zip(jobs,manifest['cases']):
        assert c['id']==spec['id']
        ref=np.asarray(Image.open(c['reference']))>0
        rgba=np.zeros((*ref.shape,4),np.uint8);rgba[ndi.binary_dilation(ref^ndi.binary_erosion(ref))]=[30,255,80,255]
        file=c['id']+'.reference.png';Image.fromarray(rgba).save(OUT/'visual_masks'/file)
        item=dict(id=c['id'],image=quote(os.path.relpath(c['clean_image'],OUT).replace('\\','/'),safe='/'),
                  reference='visual_masks/'+quote(file),methods={})
        sources={}
        for name,p in spec['predictions'].items():
            if p['path'] not in sources:
                with np.load(p['path']) as saved:sources[p['path']]={key:saved[key] for key in saved.files}
            mask=sources[p['path']][p['key']].astype(bool);assert mask.shape==ref.shape
            rgba=np.zeros((*mask.shape,4),np.uint8);rgba[mask]=[255,140,0,100]
            file=c['id']+'.'+name+'.png';Image.fromarray(rgba).save(OUT/'visual_masks'/file)
            item['methods'][name]=dict(image='visual_masks/'+quote(file),**rows[(c['id'],name)])
        ui.append(item)
    best=max((r for r in summary if r['method'].endswith('_combined') and not r['method'].startswith('old_')),key=lambda r:r['dice'])['method']
    cases=''.join(f'<option value="{i}">{html.escape(c["id"])}</option>' for i,c in enumerate(ui))
    methods=''.join(f'<option value="{name}">{name}</option>' for name in names)
    page='''<!doctype html><meta charset="utf-8"><title>Calibrated GLCM comparison</title><style>body{font:16px Arial;background:#181818;color:#eee;margin:18px}nav{display:flex;gap:8px;flex-wrap:wrap}button,select{font:inherit;padding:7px}#case{max-width:75vw}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.frame{position:relative}.frame img{display:block;width:100%;height:auto}.layer{position:absolute;inset:0}a{color:#8bcfff}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style><h2>Same 98 images: calibrated GLCM</h2><p>Green: verified reference. Orange: selected region. Same saved full-image MedSAM parent. No reference-guided selection.</p><nav><button onclick="step(-1)">Previous</button><select id="case" onchange="show()">CASES</select><button onclick="step(1)">Next</button></nav><div class="grid"><section><p><select id="left" onchange="show()">METHODS</select></p><div class="frame"><img id="leftBase"><img class="layer" id="leftMask"><img class="layer" id="leftReference"></div><p id="leftScore"></p></section><section><p><select id="right" onchange="show()">METHODS</select></p><div class="frame"><img id="rightBase"><img class="layer" id="rightMask"><img class="layer" id="rightReference"></div><p id="rightScore"></p></section></div><p><a href="REPORT.md">Report</a> · <a href="scores/per_image.csv">All scores</a></p><script>const cases=DATA;const choice=document.getElementById('case');document.getElementById('left').value='old_combined';document.getElementById('right').value='BEST';function show(){const c=cases[+choice.value];for(const side of ['left','right']){const m=c.methods[document.getElementById(side).value];document.getElementById(side+'Base').src=c.image;document.getElementById(side+'Mask').src=m.image;document.getElementById(side+'Reference').src=c.reference;document.getElementById(side+'Score').textContent='Dice '+m.dice.toFixed(4)+'  IoU '+m.iou.toFixed(4)+'  SSIM '+m.ssim.toFixed(4);}}function step(n){choice.value=Math.max(0,Math.min(cases.length-1,+choice.value+n));show();}document.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1);});show();</script>'''
    page=page.replace('CASES',cases).replace('METHODS',methods).replace('BEST',best).replace('DATA',json.dumps(ui).replace('</','<\\/'))
    (OUT/'review.html').write_text(page,encoding='utf-8')
    (OUT/'report_summary.json').write_text(json.dumps(dict(summary=summary,transitions=transitions,images=98,inputs_unchanged=True),indent=2))
    print(json.dumps(dict(summary=summary,transitions=transitions),indent=2))


if __name__=='__main__':main()
