# China renewable-resource low-tail analysis

Analysis code and derived numerical data supporting **Warming increases joint wind-solar low-output frequency in China mainly through marginal changes**.

Authors: LiKe Ning and Yong Luo, Department of Earth System Science, Tsinghua University, Beijing 100084, China. Correspondence: ninglike@tsinghua.edu.cn. LiKe Ning ORCID: https://orcid.org/0000-0002-5017-7467 . Funding: Xizang Science and Technology Plan Project (XZ202403ZY0018).

## Reproduce from the supplied results

```sh
python -m pip install -r requirements.txt
python scripts/verify_archive.py
python lowtail/check_results.py
python make_figure_1.py
python replot_figures_2_to_6.py
python replot_figures_7_S1_S3.py
```

The repository supplies the numerical results for all seven main figures, three supplementary figures and sixteen displayed tables, with source data mapping in [DATA_DICTIONARY](docs/DATA_DICTIONARY.md). The plotted indicators are idealised renewable resources rather than measured generation or electricity-shortage probabilities. The original main national mask has 3,841 cells; the additional matched low-tail evaluation uses 3,784 common cells. All eight matched endpoint pairs have a positive joint-event change in each tested threshold/reference setting, with paired median increases of 43.8%–124.5%. These settings share data and are not independent replications.

## Contents and reproducibility

- `data_v3/`: main probability, decomposition, water-definition and hydropower results.
- `lowtail/`: additional historical/future sensitivity results, annual fields, quantiles and consistency checks.
- `source_tables/`: displayed table values in CSV form.
- `processing/`: upstream scientific source snapshots with portable input-root settings.
- Plot scripts at the repository root: deterministic figures from the included numerical tables.
- `provenance/`: original hashes, public-source transformations and recorded provenance.
- `CITATION.cff`, `.zenodo.json`, licenses and file hashes: citation and preservation metadata.

See [REPRODUCING](docs/REPRODUCING.md) for input configuration and the distinction between replots and a full daily-field recomputation. The supplied daily-field processing scripts require external inputs; a new end-to-end upstream run was not performed for this release. Original forcing grids and administrative polygon files with unresolved redistribution terms are excluded. [Third-party source notices](docs/THIRD_PARTY_NOTICES.md) identify access sources, attribution, license scope and unresolved release mapping.

## License and citation

Original code: [MIT](LICENSE). Original derived results and documentation: [CC BY 4.0](DATA_LICENSE.md). Third-party rights are retained. Please cite the authors and the exact version/commit using [CITATION.cff](CITATION.cff). The related manuscript is not asserted to be published. A GitHub release supports versioned access; a preservation DOI remains to be obtained through a trusted repository such as Zenodo, as described in [ARCHIVING](docs/ARCHIVING.md).

Version 1.0.0; underlying analysis snapshot 2026-12-17.
