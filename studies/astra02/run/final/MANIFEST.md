# Atlas evidence index

Run checks from /home/siddu/astra02 on Atlas. The [main report](../../REPORT.md) links each experiment and its method. The SHA-256 list covers 279,036 files totaling 7,537,892,444 bytes, including traces, receipts, source, inputs, experimental outputs and per-study reports. The index intentionally excludes its own generated records, final main report and status, toolchains, caches and scratch. The original RADs stay on the model volume and are identified by run/audit.json. Do not treat a matching artifact set as independent experimental replication.

Use the following read-only checks from the Atlas project root.

```sh
sha256sum --check run/final/digest.txt
sha256sum --check --quiet run/final/evidence.sha256
PYTHONDONTWRITEBYTECODE=1 python3 run/final/verify.py
```

The separately hashed final report and index are covered by digest.txt. The historical status file records earlier sessions, which are all closed. No GPU reservation is active for this work. Reproduction requires a fresh authorized workspace grant, a new verified Atlas directory and independent scratch space. No data need be written to NAB6.
