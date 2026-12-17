# Astra05 image audit · Chart-reading note

The reviewer reports are preserved verbatim. This separate spot check concerns the [primary comparison figure](../figures/initial_comparison.png) in [Qwen4 Pi’s audit](qwen4.md).

The right-hand panel measures the edited model’s difference from each named reference. The point labeled Sham is the difference **Edited minus Sham**. Qwen4 read it as Sham’s own improvement. The plotted point estimates are below the five-point guide, but some uncertainty intervals extend beyond the guide.

The [underlying figure data](../data/initial_comparison.json) record the comparison under `metrics.transfer.contrasts.sham`. The estimate is +4.88 percentage points with interval +2.34 to +7.42. This check concerns the interpretation of the chart only. It does not validate every observation in the three reviews.
