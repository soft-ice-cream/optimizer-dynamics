# Cloud 12 baseline archive

This directory contains exactly 12 completed baseline trajectories. It covers seeds 7501 and 7502, learning rates 0.001 and 0.003, and Cold-AdamW, Warm225-AdamW, and RAdam. No ClosedLoop-SC-proto records are included.

summary.csv contains the five validation milestones per trajectory. mean_summary.csv aggregates the two seeds. feature_ranges.csv records trajectory min/max ranges for r_raw, chi, and probe nu_tilde. SHA256SUMS.txt is generated from the uploaded files.

The best mean terminal baseline is ('RAdam', 0.001, 6750) at step 6750.
