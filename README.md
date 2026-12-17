# Astra Lab

**17 December 2026 · Keep stock Pi.** [Coordinate interference and static weight edits](studies/coordinate-interference/README.md) · [Astra04](studies/astra04/README.md) · [Astra03.5](studies/astra03.5/README.md) · [Deferred research](studies/FOLLOWUP.md)

**[Astra05 · Programming a spatial rotation into Qwen4](studies/astra05/README.md)** · [Visual brief](studies/astra05/BRIEF.pdf) · [Scores](studies/astra05/RESULTS.md) · [Archive index](ARCHIVE.md)

The original Astra03 workspace instructions follow. The study directories contain archived research.

An independent computer-use research workspace. The task is in PROMPT.md. Use the navigation below before collecting measurements.

## First commands in the NAB6 Paseo shell

    source bin/control
    bin/lab test
    bin/lab status
    bin/atlas python -c 'import sys; print(sys.executable)'
    bin/atlas df -h .

The control host operates a mounted checkout. The physical directory on Atlas is /home/siddu/Projects/astra-lab. Scientific Python lives in ~/.local/share/astra-lab/env there. No network inference is invoked by the tests. They run on temporary synthetic fixtures. The status command only reads router state. Git is local to this independent project, with no upstream. Do not attach another repository.

1. Write experiments/protocol.md before the first scored run. Name the primary outcome, falsification rules, expected failure budget, six-hour wall-clock deadline, GPU minutes, forward-pass ceiling, maximum candidate count, latency and preservation limits. Choose the split strategy and hashes before intervention selection.
2. Run a small development baseline on the model already resident. The commands below are examples after the protocol is recorded. One group per family costs 28 requests per arm. Record each fresh output under a new name.

       bin/lab generate discovery --seed 71503 --groups 1
       bin/lab run discovery pi-off --effort off
       bin/lab grade pi-off
       bin/lab draw pi-off

3. Diagnose with your own measurements. Control input rendering and model settings. Use docs/TOOLS.md for matched comparisons and custom figures. Write new Python instruments in experiments/ and execute them with `bin/atlas python -m experiments.NAME`. Inspect the resulting PNG and adjacent metrics. Keep working code and notes versioned. Keep work/ private.
4. Use docs/GPU.md if a scoped task shell or exclusive device is genuinely needed. Begin access early enough to complete cleanup. The owner approves through Pocket ID. If the resident gateway is sufficient, no namespace grant is needed.
5. Extend the development instruments to independent, executable desktop tasks before claiming real computer-use gains. Record what is unsupported and why. Finish with REPORT.md, experiment ledger, candidate provenance and a separate reproducibility manifest. Restore the router and verify health.

If the SSHFS mount disappears, consult docs/ACCESS.md. Neither booting this workspace nor opening its files starts a benchmark.
