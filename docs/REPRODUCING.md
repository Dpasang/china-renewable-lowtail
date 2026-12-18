# Reproducing the results

## From the supplied numerical tables

Use Python 3.11 or newer. Install `python -m pip install -r requirements.txt` and run:

```sh
python scripts/verify_archive.py
python lowtail/check_results.py
python make_figure_1.py
python replot_figures_2_to_6.py
python replot_figures_7_S1_S3.py
```

Figure 1 is written at the repository root. Figures 2–6 are written under figures_nature/. Figure 7 and Figures S1–S3 are written under lowtail/. These directories/files are ignored by Git. The plots use the supplied original numerical results; they do not rerun the daily climate conversions. Minor layout differences can arise from fonts and matplotlib versions.

## From the original daily fields

Install requirements-upstream.txt. Original daily input grids are not included. The portable entry points use these environment variables:

| Variable | Meaning | Default |
|---|---|---|
| ISIMIP_ANALYSIS_BASE | input/output analysis layout with china_mask.npz, gwl/, l1_out/cf and l1_out/spei | repository root |
| ISIMIP_CLIMATE_ROOT | original ISIMIP3b daily forcing tree | external/ISIMIP3b_bias-adjusted |
| CMFD_DAILY_ROOT | CMFD daily forcing files | external/CMFD_daily |
| ISIMIP_LOWTAIL_OUT | output/cache directory of lowtail_analysis.py | analysis base/lowtail_revision_20261217 |

Add processing/ to PYTHONPATH for legacy upstream scripts that import sibling modules. File paths in lowtail/input_file_manifest.csv use analysis/, climate/ and cmfd/ prefixes; resolve these to the above input roots. Byte sizes and modification times are the recorded provenance, not content hashes of all large input files.

Low-tail CLI sequence: `python lowtail/lowtail_analysis.py build --y0 YEAR --y1 YEAR` prepares yearly CMFD caches; all years 1961–2014 are required. Then run `python lowtail/lowtail_analysis.py obs` and, for each of the five models, `python lowtail/lowtail_analysis.py model --gcm MODEL`. Place worker CSVs beside summarize.py, or run a copied summarize.py in the worker output folder, and execute it there. A full upstream rerun from external daily fields was not performed when preparing this public release.

The processing/ scripts preserve the scientific calculations used in the source snapshots, with site-specific root paths replaced by environment-variable resolution. Public/original code hashes and the changes are listed in provenance/public_source_transformations.json. Upstream H08 hydropower processing also needs GDAT, RiverATLAS-derived anchors and a suitable administrative polygon layer; see THIRD_PARTY_NOTICES.md. The supplied aggregate diagnostics do not require redistribution of those raw layers.
