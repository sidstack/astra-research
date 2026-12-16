# Measurements and visual research

## Scope of the starter instruments

There are seven generated families. Each group contains four related images with the same question and each of four possible labels exactly once. The actor receives only the image, question and response schema. Rendering, labels and scoring are deterministic given the generator, interpreter, fonts and seed. Record the manifest digest and verify that labels and visuals agree by inspecting samples. These tasks are aids to hypothesis formation. They do not constitute a comprehensive evaluation.

| Capability | Instrument | Useful complementary measurements |
|---|---|---|
| Perception | Match a glyph in a set of alternatives | Identification by size, partial occlusion, style and clutter |
| Spatial reasoning | Apply a rotation and select the corresponding symbol | Distances, containment, scale, orientation and physical-coordinate errors |
| Mental simulation | Predict the end of a sequence on a grid | Predict intermediate states and compare with executed actions |
| 3D understanding | Infer cube counts from projected towers | New 3D scenes across views, depth order, coordinate systems, visibility, numeric scene assertions |
| Object permanence | Maintain a disk identity across platform motion and occlusion | Longer temporal gaps, crossing trajectories, distractors and separate turns |
| Visual abstraction | Apply a diagram rule from examples | New rule families and representations |
| Self-verification | Locate a changed row or accept an unchanged board | Detection, reliable abstention, false completion, independent repair and saved-state checks |

Report correct decisions, groups where all four are correct, constant-answer groups, invalid responses, transport failures and median/p95 HTTP elapsed time including failed attempts. For verification report false acceptance and rejection against their own denominators. An invalid unchanged answer counts as failure to accept. One group is the independent comparison unit for these closely related stimuli. For real tasks use application, workflow or scene-template clusters. Record paired gains and losses, uncertainty, repetitions and variability. The four-option controls allow chance performance. Vary wording, answer code and rendering when investigating ambiguous cases.

## Commands

Use `bin/lab run discovery OTHER --effort high` for a separate cost condition. The high setting caps the response at 640 tokens with a reasoning budget of 512. Off uses a 16-token cap. Keep each budget identical within a causal comparison. The resident gateway allows only the ready Pi profile. For the local isolated engine see docs/GPU.md. The evaluator rejects protocol or input mismatches and incomplete runs. A transport failure is recorded and stops collection. Diagnose and repeat the whole matched comparison with fresh names if needed. Repeating a name resumes missing rows, not a new independent observation. Never use the same name for a different artifact or session.

    bin/lab grade RUN
    bin/lab compare BASELINE CANDIDATE
    bin/lab draw BASELINE CANDIDATE

The comparison reports paired changes and a descriptive bootstrap over groups with at least five groups. Report stratified results and broader uncertainty separately. Run control and candidate on the same endpoint for claims about performance. Administrative endpoint or model differences still require human verification. Never use the chart alone for selection.

## Inventing instruments

Use `bin/lab viz FIGURE work/FILE.npz`. Python loads numeric arrays without pickles. The following exact key sets are supported.

- image, attention: uint8 RGB [H,W,3] and up to 16 nonnegative [rows,columns] maps. Preserve letterboxing and the actual vision grid. Provide one aligned set per figure.
- before, after: two aligned 2D arrays for observed layer activity or dequantized weight samples. Shared input scale with a separate difference scale. Never visualize packed bytes as model weights.
- activation, group: [examples,features] and a numerical category per row. Pooled, centered SVD, projected points and explained variance. Fit exploratory views on development only.
- strength, score: measured setting per row and [settings,matched items] outcomes. Keep failure rows. No interpolated scores.

Use bounded slices. Convert raw captures on Atlas near their source. Save provenance, layout transforms, capture point, seed, layer, token role, prompt and image hashes, model revision, quantization and intervention definition with each figure. A specialized instrument can publish any Matplotlib figure:

    from tools.studio import publish
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(measured_x, measured_y, "o")
    publish("instrument-name", fig, {"x": list(measured_x), "y": list(measured_y)})

The directory work/figures holds a PNG for direct agent inspection, numerical JSON with PNG checksum and a self-contained HTML view that reloads every six seconds. Use a fresh name for every frozen comparison. No server runs automatically. Tools do not attach to GPU processes or synthesize missing activations. Obtain real data with verified, isolated instrumentation. A visible association alone cannot establish causality.

## Blind evaluation

Do not designate this generator's additional seeds as independent applications. Use separate unseen applications, websites, workflow families and scene-generation templates for validation and final tests. Freeze and hash manifests before searching. Use a separate evaluator or an owner-controlled holdout for genuine blinding. Keep final labels and prompts outside the editor's workspace, including figures and raw logs until selection. Do not substitute visible development manifests for a hidden test. Deduplicate screenshots and trajectories across splits. If a blind test is unavailable, say so. Do not tune after unsealing. Keep baseline and export round-trip controls distinct, and evaluate each on complete actions and verified outcomes.
