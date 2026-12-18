# Third-party source data and attribution

| Source | Verified record and terms | Distribution in this repository |
|---|---|---|
| ISIMIP3b bias-adjusted climate inputs | https://data.isimip.org/ ; v1.1 dataset record https://doi.org/10.48364/ISIMIP.842396.1 has CC0 1.0 metadata. Exact local input release mapping remains to be completed; no unverified version is claimed. | Original daily grids excluded; model/scenario/period diagnostics included. |
| CMFD v2.0 | He, J., Yang, K., Li, X., Tang, W., Shao, C., Jiang, Y., & Ding, B. (2024), https://doi.org/10.11888/Atmos.tpdc.302088 . Access and original-data reuse are governed by the provider. | Original 0.1-degree daily grids excluded; national/regional derived statistical results included. No new license on CMFD itself is granted. |
| H08 discharge/runoff | ISIMIP portal; the methods cite Hanasaki et al. (2008). The exact simulation-release DOI is not yet resolved. | Raw simulations excluded; derived hydropower and conditional statistics included. |
| Global Dam Tracker (GDAT v1) | Zhang, A. T., & Gu, V. X. (2023), https://doi.org/10.5281/zenodo.7616852 ; official Zenodo metadata specifies CC BY 4.0. Dataset license is taken from that record, rather than inferred from the associated article. | dams_admin.csv is a selected subset with derived grid indices, imputation flags, province and regional assignments. Credit both the GDAT authors and this analysis. |
| RiverATLAS v1.0 | Linke et al. (2019), https://doi.org/10.1038/s41597-019-0300-6 ; https://www.hydrosheds.org/hydroatlas specifies CC BY 4.0. | Original river geometry and attribute database excluded. Anchored hydropower summary statistics and source code included. |
| Administrative boundary polygons | Source-specific provenance/redistribution terms have not been established for the local china_prov.json and regions_dissolved.geojson. | Polygon files excluded. The preserved aggregate tables and all included replot workflows do not require those polygons. Full upstream province-assignment recomputation requires an independently obtained, compatible boundary layer with appropriate rights. |

Analysis grid masks contain latitude, longitude and cell selections used in this study; they do not purport to be official boundary datasets. Provider licenses continue to govern their source material. This repository grants rights only in the authors' original contributions.

Primary license metadata was checked while preparing the public release. License-source records and original processing hashes are documented in provenance/. No original third-party package is relicensed under the repository's MIT license.
