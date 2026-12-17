# Astra05 · Programming a spatial rotation into Qwen4

**Decision on 17 December 2026 — keep the original Pi.** Astra05 programmed four channels in the shared expert at block 23 of Qwen4-35B-A3B to multiply two direction coordinates by a turn sign. The researchers calculated the weights without gradient training. The edit produced the intended local computation and improved the first rotation test. Fresh visual families exposed a loss in consistency. Coding and desktop completion also regressed.

[Visual brief (PDF)](BRIEF.pdf) · [Study report](REPORT.md) · [Numerical supplement](RESULTS.md) · [Direction readout analysis](DIRECTION.md) · [Downloadable visual audit (HTML)](CONSOLIDATED.html)

![Rotation, replication and binding comparisons across seven arms](figures/independent.png)

## Gains and losses

For every image, the model answered two questions, one clockwise and one counterclockwise. A complete pair requires both answers to be correct. Converted Pi runs with the same BF16 changes as the candidate, without activating the edit. This isolates a runtime effect that comparisons with stock Pi can miss.

| Evaluation | Commands | Converted Pi correct | Edited correct | Complete pairs gained | Complete pairs lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| First rotation test | 512 | 240 | 260 | 21 | 8 |
| Fresh rotation families | 384 | 184 | 179 | 1 | 13 |
| New bindings | 384 | 173 | 174 | 14 | 15 |
| Fresh bindings | 256 | 109 | 105 | 3 | 12 |

The first improvement over Converted Pi was **3.91 percentage points** (95% interval 1.37 to 6.25). The prespecified minimum gain was five points over every reference. On fresh rotation families the change was −1.30 points (−3.91 to 1.30). Complete-pair accuracy fell by 6.25 points (−9.90 to −3.12).

Across the four panels, stock Pi and the edit each solved both turns on 183 of 768 images. The edit gained 44 pairs and lost 44. Converted Pi solved 192. These pooled counts are a retrospective diagnostic. The primary test and independent replication retain their separate decisions.

Of 96 preservation checks, the edit passed 63 compared with 67 for Pi. It completed zero of 24 desktop tasks under the original rules, despite saving the correct state on 14. No edited drawing met all four vertex tolerances.

## Three independent image audits

[Qwen4 Pi](audits/qwen4.md) · [Hydrogen](audits/hydrogen.md) · [Astra](audits/astra.md) · [Chart correction](audits/READING-NOTE.md) · [69 original figures](figures/)

The reviewers independently inspected the same gallery. The reviews contain model interpretations, including errors. The consolidated audit reconciles them with measured outcomes. The charts include captions, and the reviews do not constitute additional experimental replications.

Direction information was highly readable for conventional arrows. It weakened on unfamiliar symbols and when the task required selecting a numbered card. A change in preferred answer positions could mimic the total gain on dials, yet it reproduced just 12 of 37 changed choices. No blank-image experiment established whether the effect required visual input. The subsequent query prototype has only offline evidence.

## Verify the published counts

From this directory run the following commands with Python 3 and GNU coreutils. No model or GPU is needed.

```sh
python3 verify.py
sha256sum -c SHA256SUMS
```

[Anonymous outcomes](data/outcomes.csv) contain a correctness flag for each of the seven arms on each turn. A pair is keyed by panel and image number. Turn +1 is clockwise and −1 is counterclockwise. The columns `swirt`, `zero53`, `swicore` and `multiply23` denote Converted Pi, zero adapter, disconnected channels and the active edit. [Transition matrices](data/pairs.json) count zero, one or two correct answers before and after editing. Rows represent the reference and columns the edit. The verifier checks the aggregates. It does not rerun the model or recompute the bootstrap intervals.

This public edition omits checkpoint and adapter binaries, private runtime records, raw traces, unscored material and sealed evaluation data. The PDF describes the original research environment. Its local archive references are historical. Download the HTML for an offline copy with ten embedded figures. The full gallery and source documents use relative links within this directory.
