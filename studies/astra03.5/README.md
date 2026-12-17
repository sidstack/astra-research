# Astra03.5 — Does spatial intent survive successive turns?

## Results update · 16–17 December 2026

The Hydrogen run and a separate Pi-supervised repeat are complete. They used different trial inventories. The repeat reported 174 drawing trials, 114 retrieval probes and 90 verification probes. It labeled 82/90 canvases complete, including corrupted and empty cases. In wrong-plan trials the erroneous plan was copied in 3/8 guided and 7/8 visual cases.

A subsequent eight-stroke rocket test reproduced every coordinate across turns with an explicit plan, both with and without updated screenshots. The autonomous continuations diverged on stroke two when only the first stroke was given. Multiple valid rockets are possible in that condition. Fidelity to an unseen plan is a weak measure of drawing quality.

See [Astra04](../astra04/README.md) for the completion screen and [coordinate interference](../coordinate-interference/README.md) for the follow-up. Keep the original proposal below as the record of the starting question.

## Original proposal

In the [rocket diagnostic](../legacy/experiments/rocket/README.md), Pi saw a reference and the dimensions of an existing circle. It returned [four strokes](../legacy/rocket/pi-ref-plan.json). A scripted driver selected the tool and [replayed them](../legacy/rocket/pi-ref-replay.png). The [autonomous attempt](../legacy/rocket/pi-ref-agent.png) ended at a token limit. This comparison alone cannot identify the reason for failure.

Reproduce this baseline, then compare a complete plan, one stroke per turn without screenshots, one stroke per turn with changing screenshots, the same with original plan reinjection, and autonomous tool selection. Script tool selection for the first four. Match cumulative generation allowances and available history. Record truncation separately. Include an irrelevant plan, a repeated unchanged screenshot and a matched history control. Hold the evaluator fixed.

Measure intended geometry, executed geometry, tool use and completion separately. Test unseen objects and layouts. A recovered trajectory after reinjection could reflect copying. Test whether intervening on planning activations rescues later actions compared with matched control interventions. Distinguish missing context, inaccessible context and action selection failures. Accept a negative result. Any later weight edit needs independent coding, reasoning and grounding checks.
