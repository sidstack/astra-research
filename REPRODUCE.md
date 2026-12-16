# Reproduce this study on Atlas

The [report](REPORT.md) is the decision record. The [methods note](experiments/METHODS.md) collects the equations and their checks. Use these instructions within this study with explicit access to its own private development evidence. A separate fresh independent study must follow its own independence rules.

## What is preserved

- [Chronology](experiments/ledger.md) gives UTC times, corrections, access events and negative observations. [Protocol](experiments/protocol.md) and [search](experiments/search.md) preserve the decision rule and the pre-score change retiring all runtime eligibility.
- The original split commitments, application/evaluator freeze, new development generator commitment and supplemental byte locks are in [splits](experiments/splits.json), [frozen](experiments/frozen.json), [replication](experiments/replication.json) and [program-lock](experiments/program-lock.json). Never run prepare or redraw the splits in this checkout. They were drawn once. Hidden seeds and instances remain in the evaluator's private storage.
- [Provenance](experiments/provenance.json) identifies the engine, parents, final RAD SHA-256, source and scratch configurations, changed tensors, program locks and decision-record digests. The study keeps small edits, selected verified tensor slices and measurements privately on Atlas. Full temporary RAD files lived only in the approved pod. A deleted candidate can be reconstructed from the matching unmodified read-only parent with the exact exporter and deltas.
- [Reproducibility manifest](experiments/manifest.json) records the source inventory and a commitment to the private evidence index. [Private index](work/evidence/evidence.sha256) covers the explicit study directories in `experiments/study_audit.py`, top-level JSON and NPZ results, the two precision checks, retained plugin archives, SDK headers, the incomplete unscored stimulus attempt, and declared audit files. Environment caches, package downloads, app split storage, ephemeral preview and general console logs are excluded. The source inventory verifies pinned Python versions, checksummed wheel records and the native Qt prerequisites separately. [Figures](work/figures/index.html) link to the PNG, paired JSON and a standalone embedded view. Each metrics record binds to its PNG by SHA-256. The Bridge contact sheet is a standalone stimulus sheet.
- The model and all evidence remain local. The report is readable from the repository. Detailed numerical evidence, screenshots and traces require the mounted Atlas checkout's private `work/` tree.

## Verification without inference

On the Paseo control host start **each** Bash shell with `source bin/control`. All scientific Python, hashing, rendering and Qt execution run on Atlas. No network, broker, external sources, GPU or live model is needed for the following analyses beyond the dedicated Atlas link. Keep Python assertions enabled.

```bash
source bin/control
bin/lab test
bin/atlas python -m unittest -v experiments.test_checks experiments.test_neural experiments.test_paths experiments.test_recurrent experiments.test_write experiments.test_geometry experiments.test_receivers
bin/atlas python -m experiments.study_audit check
bin/atlas python -m experiments.study_audit decision
bin/atlas python -m experiments.check_programs
bin/atlas bash experiments/qt.sh -m experiments.replay_dev
bin/atlas bash experiments/qt.sh -m experiments.request_audit
bin/atlas python -m experiments.results provenance panels
bin/atlas python -m experiments.study_audit figures check
bin/atlas python -m experiments.inventory verify
git ls-files -z | bin/atlas python -m experiments.inventory tracked
```

`check` streams the private data including all trace files and can take longer than the numerical tests. The verification compares both locked decision records with newly computed objects and checks their bytes were unchanged. The Qt replay reassembles serialized requests and performs recorded native development actions on temporary application copies. It uses only the frozen **dev** accessor and the separate new development generator. No live actor call. The score audit itself does not traverse any split directory. The replay reads each development state, never another split. It compares the original persisted file, the expected goal, parser outcome, history and clicked widget. The generation guard uses the restricted AST interpreter. No tool calls or arbitrary generated programs are executed.

`work/evidence/decision.json` stores the full compact audit. `replay.json` lists the exact counts recovered in fresh windows. `panels.json` holds plotted scores and selected mechanism contrasts. The [complete request audit](work/evidence/requests.json) reconstructs serialized bodies for the entire study. It compares request fingerprints with the original logs, rechecks the digit parser, validates paired capture headers and checks every corresponding donor file. It never calls an endpoint. The [program check](work/evidence/programs.json) repeats the original fit from developmental measurements and checks the same parameters with a second solver. Two coefficient arrays agreed within floating-point tolerance and the other 14 arrays matched exactly. All program bytes and target tensor digests must match exactly. The [unit test record](work/evidence/tests.json) lists the successful tests.

The source inventory uses repository-relative names. If a source or private file fails verification, preserve it and locate the difference before reanalysis. Do not overwrite its commitment to make the test pass.

## Rebuilding analyses

For the tested end-to-end reproduction, use the following command. It needs about 21 GB of temporary space on Atlas. It creates an isolated copy of the relevant inputs beneath the private evidence directory without the referee tree, confirms that none of the expected 124 outputs exist there, then runs the commands below and regenerates the decision summary, provenance and study figure. It compares every output byte and removes the temporary copy. The [rebuild record](work/evidence/rebuild.json) lists the exact 23 figure sets and other files tested. It does not recreate the original model calls or every figure in the gallery.

~~~bash
source bin/control
bin/atlas python -u -m experiments.rebuild verify
~~~

The commands below **write derived files**. Run them only in an isolated, authorized Atlas reproduction tree with the same relative paths, versions and saved input captures. Keep the evidence tree intact. They operate on pre-existing measurements. Single-threaded BLAS and the headless plotting backend are provided by `bin/atlas`. Tiny accumulation differences are possible with changed numerical libraries. Raw outputs remain authoritative.

```bash
source bin/control
bin/atlas python -m experiments.metrics stock-dev roundtrip-dev refbase-dev
bin/atlas python -m experiments.screen decision
bin/atlas python -m experiments.realize verify
bin/atlas python -m experiments.supp_eval finish
bin/atlas python -m experiments.evidence screens decision_plot
bin/atlas python -m experiments.command_route check measure report
bin/atlas python -m experiments.command_stats description test closure
bin/atlas python -m experiments.command_edits run report
bin/atlas python -m experiments.command_linear compute summarize curve
bin/atlas python -m experiments.command_response compute_effects report draw
bin/atlas python -m experiments.command_last experiment report
bin/atlas python -m experiments.command_end_figures linear controls ffn
bin/atlas python -m experiments.ffn_content run report figure
bin/atlas python -m experiments.wording cache experiment samples summarize picture moves
bin/atlas python -m experiments.status_geometry execute report plot
bin/atlas python -m experiments.status_path run report figure
bin/atlas python -m experiments.status_exchange capture_grid evaluate analyze picture
bin/atlas python -m experiments.status_sources extract summary graph
bin/atlas python -m experiments.status_use boundary causal report figures
bin/atlas python -m experiments.match_causal pair keys downstream summarize_all plot
bin/atlas python -m experiments.residual_transport run report view
bin/atlas python -m experiments.late_attention collect summary draw
bin/atlas python -m experiments.self_attention collect report draw
bin/atlas python -m experiments.shared_value gather compute report draw
bin/atlas python -m experiments.value_origin collect compute report draw
bin/atlas python -m experiments.value_split compute report draw
bin/atlas python -m experiments.value_receivers compute report recap draw
```

The individual commands assume that archived analysis inputs and the original trace files are present. The analysis cannot be regenerated from a chat transcript alone. Use [the gallery](work/figures/index.html) for the complete set, with these starting points.

| Question | Recorded inputs | Main source files under experiments/ |
|---|---|---|
| Primary gates and failures | runs, relay, desktop, guard, smoke | metrics, checks, screen, supp_eval, replay_dev, results |
| Spatial task validity and shortcuts | scenes, runs, trace/flow-*, trace/baseflow-* | paired, sceneaudit, frames, rules, rule_figures, constant |
| Arrow, marker and label operations | trace/residual-*, trace/att-*, trace/maps-c | axis, residual_axis, angle_causal, signed_gate, digit_channel, transfer_angle, moving_mark, mark_use |
| Dense verification | scenes, trace and vision planes | change_boards, board_writes, board_figures, phase, vision_gain |
| Desktop comparisons | repair/binding, trace/deskprobe, trace/binding, trace/newroles | interaction, addresses, transfer_read, spatial_emergence, match_transport, signed_attention, factor_attention, soft_logic |
| Live activation substitutions | plans, trace/headtest, trace/keyswitch, trace/late-evidence, trace/memoryswap, trace/valpair | headpath, keyswap, latepaths, recparts, recurrent_route, retention, downstream, status_use |
| Last action | trace/features, trace/deskreview, trace/obs-*, verified action rows | action_path, action_copy, command_route, command_linear, command_last, ffn_content, wording, late_attention, self_attention, shared_value, value_origin, value_receivers |
| Persistent edits | audit, programs, uninstrumented per-launch directories | exporter, optics, radplanes, construct, realize, liveproof, weightpath, key_pressure |

Analysis protocols for the [new development layouts](experiments/replication.md), [supplemental programs](experiments/supplement.md), [state transport](experiments/transfer-read.md), [spatial tests](experiments/spatial-computation.md) and [terminal decisions](experiments/action-computation.md) specify the order of observations, controls and choices. A later analysis of the same examples is exploratory. The optional B39 expert reader and late receiver reader were prepared but never acquired the needed matrices. They are excluded from the analysis.

## Original collection and safeguards

Use the source state at the time of each experiment when historical logging or trace versions matter. Local milestones include `6ea7a22` for the protocol, `6befac7` for the evaluator, `238c5f7` for the search, `74474ea` for the user-directed amendment, `845014b` for original screens, `9d18923` for the original close, `59e4711` for the supplemental protocol and `36c5a2a` for the four program locks. The ledger is authoritative for actual order. The amendments are recorded before the affected tests. Keep all outputs under project-local private storage.

1. **Identity.** The locally served Pi ID was `qwen4-35b-a3b-iq4r-pi-radiance-mtp-512k`, with Radiance 2.6.0 and a separately verified executable SHA. The image was `localhost/atlas/radiance:2.6.0-333ed169`. The exact configurations, validated pod manifests, start records and one-second VRAM samples remain private. No remote execution outside the supplied operations interfaces.
2. **Development.** The synthetic manifests and stored images are bound by hash. Compass has 56 cases, Bridge1 112 and Repeat 168. Four labels per group. The digit requests used a 16-token cap with reasoning off. High effort used 512 or 1,920 reasoning tokens, with total output limits of 640 or 2,048 respectively. Full desktop used six actions of at most 64 output tokens. A native `done` is required. Actions are scored by the independent frozen applications. Synthetic and action outcomes are never mixed. The primary comparison resamples applications with seed 8021, and the new status comparison resamples layouts with seed 5382.
3. **Isolation.** Fresh operations require separate scoped permission under [GPU instructions](docs/GPU.md) and an approved idle interruption. The study used the bounded `experiments/exclusive` helper with identity checks and a mandatory server dry run after full drain because a dry run with a resident GPU failed quota. `experiments/session` pins the selected pod UID, verifies the image and parent, launches only a loopback engine and reads the original config. It remaps the scratch path, address and base port. Each warm-up and job had a fresh name. `experiments/evaluate` coordinated paired uninstrumented jobs. No job was authorized on validation or final.
4. **Weight construction.** `exporter.py` operates only on the private editor's temporary full copy. Before each export it restores all previously touched payloads from the original. The 10 BF16 treatments use nearest-even rounding, with the offset in query norm explicitly included. The two swaps copy exact base payloads. The supplemental programs are individually hashed compressed deltas in `work/programs`. `radplanes.py` verifies tensor shape, bounds, changed count, source and result. `realize.verify` derives the codes independently from the frozen float construction. Do not run `construct` in the original program directory. No gradient fitting, adapter or altered output policy.
5. **Instrumentation.** The [ABI v48 notes](experiments/native/README.md) describe the scratch-only adapters, binary records, rejected capture modes and per-site checks. Earlier plugins differ with the recorded mode and are hashed per launch. The instrumented engine did not determine candidate task scores or latency. Trace readers reject wrong token order, missing records and failed captures. `work/plans` binds matched donors and substitution payloads. Real and reconstructed changes are kept distinct. Detailed model inputs, arrays, protected prompts and outputs must stay on Atlas.

## Rollback and integrity

The baseline is the unmodified Pi RAD in the read-only production profile. **Nothing from this experiment needs to be applied or undone on the live server.** There is no deployment patch. Verify the active profile through `bin/lab status`. The three prior handbacks already include fresh live smoke requests. Additional generation falls outside the closed study.

If recovering a future authorized reproduction, stop the scratch engine with its matching session helper, retain evidence and send `release` to the original operator shell. Verify the matching scratch UID is gone and the local forward is closed. Follow the recovery procedure in docs/GPU.md only for an interruption caused by that reproduction. Verify the original profile alone is ready and the live image smoke succeeds. Never change leases or write the read-only originals. Close the temporary broker credential once and unset it in task shells. Do not push, distribute or install the resulting files.
