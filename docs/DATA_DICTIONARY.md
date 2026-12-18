# Data dictionary and figure mapping

CSV files use UTF-8, comma separation and a header row. Blank numerical entries mean missing/not applicable; they are not zeros. Frequencies and conditional probabilities are fractions unless column names specify percent. Relative changes ending in pct are percentages. Positive changes indicate a higher future/recent value; the baseline and endpoint columns identify the comparison.

| Path | Meaning | Article items |
|---|---|---|
| data_v3/diagnostics_v3/regional_probabilities.csv | member/window/region/season local probability and association summaries; gcm, scenario, gwl_level, window_start/end, metric, value, support counts | Figures 2–4, Tables 1–2 |
| data_v3/diagnostics_v3/paired_changes.csv | within-member warming-level contrasts and decompositions | Figure 3; Tables S1–S3 |
| data_v3/summary_5gcm/summary_ratios.csv | moisture-deficit/runoff definition summaries | Figure 5, Table 3 |
| data_v3/hydro_regions/hydro_regions.csv | region/province hydropower indicators, relative to 1961–1990 | Figure 6, Table 4 |
| data_v3/hydro_regions/dams_admin.csv | GDAT-derived selected dams with grid indices, imputation flags and administrative assignments | Figure 6 sample composition |
| data_v3/hydro_bc/pr_change.csv | precipitation change summaries used with potential indices | Figure 6 |
| lowtail/metrics_*.csv, annual_*.csv, quantiles_*.csv | product-specific event frequencies, annual area-mean fields and absolute daily-distribution quantiles | historical/future sensitivity inputs |
| lowtail/future_pairs.csv, future_sensitivity_summary.csv | endpoint paired absolute/relative changes, model-balanced and leave-one-model-out summaries | Figure S1, Table S6 |
| lowtail/additive_decomposition_pairs.csv | exact additive identity and marginal/excess shares per pair | Table S7 |
| lowtail/historical_matched.csv, historical_block_intervals.csv | matched historical change and conditional temporal moving-block sampling ranges | Figure 7, Figure S2, Tables S4/S9 |
| lowtail/conversion_*.csv | historical CMFD conversion sensitivity | Figure S3, Table S8 |
| lowtail/location_scale_*.csv | historical monthly location/scale transformations and diagnostics | Figure S3, Table S11 |
| lowtail/quantile_bias.csv | absolute baseline/recent annual-distribution quantile biases against CMFD | Table S10 |
| source_tables/ | displayed manuscript tables as CSV; rounded presentation values | Tables 1–4 and S1–S12 |
| china_mask.npz and data_v3/geo/china_mask.npz | lat, lon, mask arrays identifying the original national support | Figure 1 and original main diagnostics |
| gwl/gwl_windows.csv | model-scenario warming windows | workflow inputs |

Common source fields: source/gcm is the forcing product or model; historical is a calendar-period experiment; baseline identifies the fixed threshold reference; q is the percentile (5, 10, 20); window is baseline/recent or warming level; CN is national and seasonal ALL uses all months. p_a is photovoltaic low output, p_b wind low output, p_j their same-day intersection, p_h the monthly moisture-deficit state broadcast to days, and p_t the joint renewable event within that state. conditional_rr is computed locally before spatial averaging. marginal_product and excess are the exact additive terms. CF means idealised capacity factor, not observed plant generation.

The original main mask has 3,841 cells. The matched low-tail comparison has 3,784 common valid cells. Six threshold/reference settings share the same eight endpoint pairs from five models; they do not form 48 independent replicates. Temporal block intervals condition on each product and fixed threshold definition, and are not future-projection confidence intervals.
