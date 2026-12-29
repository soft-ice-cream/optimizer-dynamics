# Pending Phase 6 checkpoint upload

The public main branch contains the Phase 6 code, 36 fit records, the cleanup manifest, and checkpoint `v3_7501_Cold-AdamW_0.001.pt`. The existing `phase6-stop1-checkpoints` branch contains seven additional checkpoint files used by the cleanup manifest, and their local hashes were verified before deletion.

Fourteen stop2 checkpoint files remain local and are intentionally not deleted because repeated HTTPS pushes of 61.72 MiB Git blobs reached GitHub HTTP 408 / remote confirmation timeouts. They are listed by the local working tree under `phase6/states32/` and should be uploaded with a chunked or separate checkpoint archive before any further deletion.

No blind seeds `7601`–`7608` are included in this pending set.
