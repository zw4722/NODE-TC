---
name: node-tc
description: Cluster irregular longitudinal measurements with NODE-TC, check subject identifiers, and export one row per original ID with cluster membership weights. 适用于异步随访长表、轨迹分群及原始编号核对。
---

Use NODE-TC 1.1 or later locally. Never upload patient data or expose records, mappings or logs to external services. Only use synthetic data in demonstrations.

For a self-contained demo use [assets/followup.csv](assets/followup.csv) (synthetic, time in days) and [scripts/analyze.py](scripts/analyze.py). Resolve paths from this skill directory. Run the copied script with Python 3.12 in the environment containing NODE-TC 1.1. Do not install or upload anything automatically. In the demo, A and B are unitless, NaN means unmeasured, and the expected count is 18 people. Load IDs with keep_default_na=False so literal IDs such as NA survive.

1. Before writing an analysis script, inspect schema and aggregate counts locally. Confirm ID, time, marker and value columns, time origin, units and missing codes. Keep IDs as text including leading zeros. Check missing keys, duplicate ID/time/marker combinations, finite numeric times and values, and usable observations per ID. Stop for ambiguous units, duplicates or loss of a person. Do not print raw records.
2. Generate a local Python script from scripts/analyze.py. Rename input columns to id, time, variable, value after confirmation. The template fits three groups. Adjust K, minimum sample check and output columns together if requested. Two epochs are for demonstrations only. Confirm settings for a substantive analysis.
3. Run the generated script with a local CSV path and a fresh output folder. Use LongitudinalDataset.from_long and results_frame to restore IDs. Keep id_map.csv private. Never use source IDs as array indices.
4. Reload clusters.csv with string IDs. Verify unique IDs, exactly the original ID set, K finite nonnegative weights summing to one within 1e-5 and zero-based argmax labels. Repeat with shuffled rows and compare by original ID with the same seed. Report counts, maximum error and output paths only. Cluster labels do not rank clinical risk.
