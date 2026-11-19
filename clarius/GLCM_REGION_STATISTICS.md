# GLCM measurements inside frozen reference and segmentation masks

This stage characterizes regions. It does not generate segmentation masks,
select a tissue group, train a model, or recalculate SSIM/Dice. The same RF
capture is measured inside the verified mask and each chosen existing mask.

MATLAB performs envelope formation, anti-aliasing, isotropic resampling,
physical mask registration, GLCM calculations and statistics. Python packages
unchanged mask arrays and writes tables/reports; it does not form images.

## Properties and definitions

The requested properties are `contrast`, `homogeneity`, `energy`, `correlation`.
For normalized symmetric pair probabilities P(i,j), they are:

| Property | Definition |
| --- | --- |
| Contrast | sum(P(i,j) * (i-j)^2) |
| Homogeneity | sum(P(i,j) / (1+(i-j)^2)) |
| Energy | sqrt(sum(P(i,j)^2)) |
| Correlation | sum(P(i,j)*(i-mean_i)*(j-mean_j)) / (std_i*std_j) |

These homogeneity and energy definitions match `clarius_glcm.py` and
scikit-image. MATLAB `graycoprops` instead uses `1+abs(i-j)` for homogeneity
and reports energy without the square root. Constant-marginal correlation is
undefined here: it is saved as NaN, with a count, rather than replaced by 1.

The physical GLCM's historical default remains contrast/entropy so existing
experiments do not silently change. This measurement suite explicitly requests
the four properties above. No entropy is included in its output.

## Physical sampling and directional weights

Native axial spacing comes from sample rate and assumed sound speed 1540 m/s;
lateral spacing comes from probe pitch and receive-line positions. Anti-alias
before downsampling to the default 0.13 by 0.13 mm grid. Arbitrary shape resizing
is not physical calibration. Curved, steered or nonuniform grids are rejected.
Coarser spacings can be supplied; lateral upsampling is rejected.

Masks map through native ENV geometry and the MATLAB PNG export's pixel-center
mapping, using nearest labels. The acquisition delay difference is recorded.
Isotropic spacing is equal physical sample spacing, not equal acoustic resolution.

Offsets are `[0,s; -s,0; -s,s; -s,-s]`, with configurable integer step s.
At s=1, horizontal/axial distance is 0.13 mm and diagonals are about 0.184 mm.
Four directional values are always kept separately. Three additional summaries
allow explicit inspection of the unconfirmed offset-weighting interpretation:

| Weighting | Direction weights |
| --- | --- |
| equal | 0.25 each |
| distance | proportional to physical offset magnitude; diagonal gets sqrt(2) times axial weight |
| inverse_distance | inverse magnitude; diagonal gets 1/sqrt(2) times axial weight |

There is no envelope-amplitude weighting. Weighting unequal offset lengths does
not make them physically equal or correct anisotropic sample spacing. Confirm
the intended rule with the PI before selecting one as the primary summary.

## Statistics and ROI support

Every pair's two endpoints must lie in the ROI. Image-wide quantization is
shared across masks and windows, using the same whole-image amplitude range.
Envelope and 60 dB B-mode are separate signal domains. Full square windows must
fit inside the image and have at least 50% valid ROI samples. Their centers
must lie in the ROI. ROI boundaries and holes exclude pairs, not replace them
with background zeroes. The existing convention excludes zero envelope amplitude.

Within each direction, finite local window values receive equal weights.
Aggregate rows give each direction its prescribed total weight, split equally
between its finite windows. With these weights:

- Mean = sum(w*x)/sum(w).
- Std = sqrt(sum(w*(x-Mean)^2)/sum(w)), a descriptive population SD.
- BetweenDirectionStd is the weighted SD of the directional means.
- WithinDirectionStdRms summarizes within-direction variability.
- For aggregate rows, Std^2 = BetweenDirectionStd^2 + WithinDirectionStdRms^2.

Undefined values are omitted with weights renormalized. Empty ROI/no supported
pairs/undefined correlation are explicit statuses and counts. Std is not a
standard error; overlapping windows are not independent observations. The
weight-based effective count is not an independent sample count.

Contrast also has normalized mean/SD divided by `(levels-1)^2`. Raw contrast
changes scale with quantization; neither version is fully acquisition invariant.
Macro summaries keep within-region spread separate from between-case spread.
Feature differences from a reference are descriptive, not segmentation accuracy.

## Run

Use the scientific Python environment with NumPy/SciPy/Pillow and MATLAB with
Image Processing and Signal Processing toolboxes. From the repository root:

```powershell
# Package all 98 cases and all 11 frozen prediction methods, plus reference.
python tools/prepare_glcm_region_statistics.py --output .\clarius_annotations\glcm_region_statistics\all98

# MATLAB: default sweep is L=8,16,32,64 and windows=5,10,20 pulse lengths.
matlab -batch "addpath('clarius'); batch_glcm_region_statistics('clarius_annotations/glcm_region_statistics/all98/jobs.json','clarius_annotations/glcm_region_statistics/all98','OffsetSteps',[1 2]);"

python tools/report_glcm_region_statistics.py .\clarius_annotations\glcm_region_statistics\all98
```

This is a substantial CPU-only sweep: every mask gets its own masked pair
calculations. It does not use MedSAM or the GPU. Start with selected cases and
methods when checking definitions:

```powershell
python tools/prepare_glcm_region_statistics.py --output .\clarius_annotations\glcm_region_statistics\pilot --cases 080 --methods reference old_combined envelope_L32_PL10_glcm
matlab -batch "addpath('clarius'); batch_glcm_region_statistics('clarius_annotations/glcm_region_statistics/pilot/jobs.json','clarius_annotations/glcm_region_statistics/pilot','Levels',[8 32 64],'WindowPulseLengths',[5 10 20],'OffsetSteps',[1 2]);"
python tools/report_glcm_region_statistics.py .\clarius_annotations\glcm_region_statistics\pilot
python tools/plot_glcm_region_statistics.py .\clarius_annotations\glcm_region_statistics\pilot
```

Optional MATLAB settings: `IsoSpacingMm` (e.g. `[.13 .26]`), `OffsetSteps`,
`Levels`, `WindowPulseLengths`, and `OverlapFraction` (default 0.8). Pulse length
uses two cycles per pulse and each capture's transmit frequency. Requested and
achieved window sizes are both recorded. Large windows that do not fit fail
explicitly; failed cases remain listed in `report.json` and stop report creation.

Outputs: `measurements.csv/.mat`, `report.json`, `parameter_summary.csv`,
`paired_reference_differences.csv`, and searchable `review.html`.
The optional single-case plot uses PL10, offset step 1, 0.13 mm spacing and
distance weights; it plots mean +/- descriptive SD against quantization levels.

## Tests

```powershell
matlab -batch "addpath('clarius'); test_clarius_glcm_physical; test_glcm_region_statistics;"
```

Checks cover independent symmetric counts, MATLAB cross-checks with explicit
formula conversions, masked pairs, constant and empty regions, weighted mean
and SD, unequal directional support, offset lengths, physical mask mapping,
and preservation of the previous two-feature API. No segmentation is inferred
from feature agreement.
