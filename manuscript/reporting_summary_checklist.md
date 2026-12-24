# Nature Portfolio Reporting Summary — Preparation Checklist

1. **Exact Sample Size (`n`)**: Populated automatically via `\AuditedSampleCount` from `master_aquaculture_flux.csv`, broken down by climate zone and pond category in Extended Data Table 1.
2. **Data Exclusions**: Pre-established criteria (missing coordinates, unresolved flux units lacking time/area dimensions, laboratory mesocosms without sediment contact) logged row-by-row in `data/processed/data_exclusion_log.csv`.
3. **Uncertainty & Statistical Testing**: Report both classical single-observation error propagation upper bound (CV) and seasonally/regionally constrained Monte Carlo (`N = 10,000`) 95% confidence intervals, plus spatial block cross-validation RMSE.
4. **Data & Code Availability**: Deposit cleaned tabular compilations, gridded NetCDFs, `Source_Data.xlsx`, and this complete Python repository to Zenodo prior to formal submission and insert the permanent DOI in `main.tex`.
