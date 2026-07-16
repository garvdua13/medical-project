# Data Quality Report

| Check | Result | Decision |
|:--|:--|:--|
| Raw rows | 14,218 | Source transaction volume |
| Duplicate rows | 26 | Removed from processed data |
| Raw missing values | 5,681 | Missing category/drug fields filled as `Unknown` |
| Clean missing values | 0 | Remaining missing values after cleaning |
| Date range | 2022-01-01 to 2022-12-31 | One-year daily demand series |
| Return rows | 1,676 | Preserved for return/bounce-rate analysis |
| Patient identifiers | Anonymized | `Patient_ID` replaced with `Patient_Key` |

## Analyst Decision

The original notebook depended on a local MySQL database and exposed connection credentials. This project removes that dependency by storing a reproducible CSV and anonymizing patient identifiers in the processed dataset.
