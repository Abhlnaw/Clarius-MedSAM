"""Plot saved CSV feature statistics, never image or signal processing."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(root):
    with (root/'measurements.csv').open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    cases={r['Case'] for r in rows}
    if len(cases)!=1:raise ValueError('This pilot plot expects one case; use measurements.csv for multi-case analyses')
    chosen=[r for r in rows if r['Direction']=='AllDirections' and r['Weighting']=='distance'
            and float(r['WindowPL'])==10 and float(r['OffsetStep'])==1 and float(r['IsoSpacingMm'])==.13]
    if not chosen:raise ValueError('Plot needs PL10, step1, 0.13mm, distance-weighted measurements')
    properties=['Contrast','Homogeneity','Energy','Correlation'];domains=['Envelope','Bmode']
    fig,axes=plt.subplots(4,2,figsize=(13,13),layout='constrained')
    for a,prop in enumerate(properties):
        for b,domain in enumerate(domains):
            ax=axes[a,b]
            regions=list(dict.fromkeys(r['Region'] for r in chosen))
            for region in regions:
                data=sorted((r for r in chosen if r['Property']==prop and r['Domain']==domain and r['Region']==region),key=lambda r:float(r['Levels']))
                field='NormalizedMean' if prop=='Contrast' else 'Mean';spread='NormalizedStd' if prop=='Contrast' else 'Std'
                ax.errorbar([float(r['Levels']) for r in data],[float(r[field]) for r in data],
                    yerr=[float(r[spread]) for r in data],marker='o',capsize=3,label=region)
            ax.set_title(f'{domain}: '+('Contrast / (L-1)^2' if prop=='Contrast' else prop))
            ax.set_xlabel('Gray levels');ax.set_ylabel('Mean +/- population SD');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f'Case {next(iter(cases))[:3]}: frozen ROI GLCM statistics\n10 pulse lengths; 0.13 mm isotropic; offset step 1; distance weights\nError bars describe feature spread, not uncertainty of the mean',fontsize=13)
    fig.savefig(root/'parameter_sensitivity.png',dpi=140)
    print(root/'parameter_sensitivity.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);main(p.parse_args().output)
