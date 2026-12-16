# Astra03.5 — Does spatial intent survive successive turns?

Proposed before Astra04. No trials have run.

In the [rocket diagnostic](../legacy/experiments/rocket/README.md), Pi saw a reference and the dimensions of an existing circle. It returned [four strokes](../legacy/rocket/pi-ref-plan.json). A scripted driver selected the tool and [replayed them](../legacy/rocket/pi-ref-replay.png). The [autonomous attempt](../legacy/rocket/pi-ref-agent.png) ended at a token limit. This comparison alone cannot identify the reason for failure.

Reproduce this baseline, then compare a complete plan, one stroke per turn without screenshots, one stroke per turn with changing screenshots, the same with original plan reinjection, and autonomous tool selection. Script tool selection for the first four. Match cumulative generation allowances and available history. Record truncation separately. Include an irrelevant plan, a repeated unchanged screenshot and a matched history control. Hold the evaluator fixed.

Measure intended geometry, executed geometry, tool use and completion separately. Test unseen objects and layouts. A recovered trajectory after reinjection could reflect copying. Test whether intervening on planning activations rescues later actions compared with matched control interventions. Distinguish missing context, inaccessible context and action selection failures. Accept a negative result. Any later weight edit needs independent coding, reasoning and grounding checks.
