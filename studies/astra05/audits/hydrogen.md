# Astra05 Independent Image Audit (Hydrogen)

Scope: Independent pixel-level inspection of all 69 PNG figures in `figures` in filename order, using only visible figure evidence. Titles/captions are treated as claims and distinguished from plotted evidence.

## Coverage (Incremental)

### 1. [arrival.png](../figures/arrival.png)
- **Title / caption claim:** "When does the change start to look like a number?" — cosine between a recognition readout and the measured change in four digit log masses (all pre-final columns from block 35; individual heads use measured post-gate vectors; `*` bearing column uses actual card assignment while others use number templates from spoke and badge recognition; 32 decisions on 4 discovery layouts per row).
- **Visible evidence:** Heatmap (11 rows × 7 columns).
  - B23 interventions (`Product at 23`, `Native product at 23`, `Wide product at 23`) are positive across every column: Input by bearing* (+0.61 to +0.64), Input by number (+0.67 to +0.72), Head 5 (+0.39 to +0.51), Head 12 (+0.58 to +0.65), All heads (+0.67 to +0.77), Pre-MLP (+0.75 to +0.81), Final state (+0.71 to +0.77).
  - B31 interventions (`Product at 31`, `Head 5 at 31`) and combined B31+B23 (`Add product at 31 to 23`, `Add head 5 at 31 to 23`, `Add wide 31 to wide 23`) are near zero or negative in `Input by number` (-0.13 to +0.03) and `Head 12` (-0.26 to -0.04), while remaining strongly positive in `Input by bearing*` (+0.55 to +0.76), `Head 5` (+0.64 to +0.68), `All heads` (+0.68 to +0.75), `Pre-MLP` (+0.77 to +0.81), and `Final state` (+0.53 to +0.70).
  - Sham rows are non-trivial: `Product 23 sham` has +0.40 (`Input by number`) and +0.48 (`Final state`); `Product 31 sham` has -0.35 (`Head 12`), +0.43 (`Pre-MLP`), +0.52 (`Final state`); `Head 5 at 31 sham` has +0.37 (`All heads`) and +0.40 (`Pre-MLP`).
- **Limitation / possible misreading:** Footnote explicitly warns that readout alignment indicates information, not causal control. The contrast between B31's negative/zero `Head 12` (-0.26 to -0.04) and high `All heads` (+0.68 to +0.75) indicates heads other than Head 12 (such as Head 5) drive the block-35 number alignment for B31 edits. Large sham cosines (up to +0.52) show substantial baseline/non-intervention alignment in these readouts.

### 2. [attention.png](../figures/attention.png)
- **Title / caption claim:** "The two heads use different parts of attention" — signed change in recognition units for Converted Pi on four layouts with numbered arrows (each row uses a different recognition template; symmetric log scales on image maps; regions partition a weighted sum with no deletion or model rerun).
- **Visible evidence:** Two rows (`B31, head 5 · Bearing` top; `B35, head 5 · Printed number` bottom), each with an image-token heatmap (Cue/Cards/IDs), a "By factor" bar+dot chart (Query, Gate, Prefix, Keys, Values for Exchange commands vs Exchange sources), and a "By token region" bar+dot chart (Prefix, Cue, Cards, IDs, Suffix).
  - Top (`B31, head 5 · Bearing`): Heatmap scale ±1.045; Measured +4.707, Replay +4.715. In "By factor", Values dominate (~+3.8 commands, ~+3.3 sources) followed by Keys (~+0.7 commands, ~+1.4 sources); Query/Gate/Prefix are near 0. In "By token region", positive weighted-values gain is distributed across IDs (~+1.8, one layout ~+3.7), Cue (~+1.4), and Suffix (~+1.3), with Cards small (~+0.25).
  - Bottom (`B35, head 5 · Printed number`): Heatmap scale ±0.037 (~28× smaller); Measured +0.073, Replay +0.072 (~65× smaller). In "By factor", Query (~+0.11 commands, ~+0.02 sources) and Keys (~+0.02 commands, ~+0.09 sources) are positive on average, whereas Gate (~-0.02) and Values (~-0.035 commands, ~-0.01 sources) are negative. In "By token region", IDs is positive (~+0.085, dots spanning ~+0.03 to +0.21) while Cards is slightly negative (~-0.015).
- **Limitation / possible misreading:** Both rows are head index 5 in different blocks (B31 vs B35), evaluated on different recognition templates and ~65× different unit scales. In B35 H5, individual layout dots cross zero on Query and Keys, and Values is negative in the factor exchange even while IDs is positive in the weighted-values sum.

### 3. [bearing_search.png](../figures/bearing_search.png)
- **Title / caption claim:** "A direction readout that transfers better to direct questions than to cards" — single terminal state, no test centering, four fixed prototypes per head from 96 unturned arrow and disk prompts.
- **Visible evidence:** Three 5×16 heatmaps (blocks B19, B23, B27, B31, B35 × heads 0–15), gold box on B31 H5.
  - `Card screen / spokes and badges` (out of 128, chance=32, actual model=66): B31 H5=70 (above model), B23 H8=65, B23 H2=63, B31 H15=62, B23 H4=61, B31 H11=61, B27 H5=60; B19 H6=26 (below chance).
  - `Other cards / fans and tapers` (out of 128, chance=32, actual model=64): B31 H11=67, B31 H15=63, B23 H8=62, B23 H0=60, B23 H2=58, B27 H4=58, B31 H5=57, B31 H6=57, B27 H5=57; B23 H5=29, B31 H7=29, B35 H12=28, B19 H3=27 (below chance).
  - `Direct reports / four additional styles` (out of 256, chance=64, actual model=244): B31 H5=254 and B31 H6=254 (both exceed model 244), B31 H3=214, B31 H4=189, B35 H6=184, B35 H12=168; B19 H6=50, B23 H5=54 (below chance).
- **Limitation / possible misreading:** Footnote notes counts are decoded physical bearings, not generated answers. On card tasks, the actual model itself only scores 66/128 (51.6%) and 64/128 (50.0%), so decoded physical bearing accuracy in B31 H5 (70/128, 57/128) and B31 H11 (61/128, 67/128) actually matches or beats the model's generated accuracy; the headline gap reflects poor model/readout performance on turned/assigned card tasks rather than B31 H5 failing relative to model output. "No test centering" also leaves raw class bias unadjusted.

### 4. [calibration.png](../figures/calibration.png)
- **Title / caption claim:** "Additional calibration styles · fitting only".
- **Visible evidence:** Six visual stimulus panels: `Feather` (teal feathered arrow pointing right), `Hollow` (black outlined downward arrow), `Stripe` (circular dial with 16 ticks, center dot, red vertical bar at 9 o'clock), `Hole` (dark circle with white hole at 12 o'clock), `Fan` (magenta fan cue pointing right with 4 numbered cards below: `0`, `3`, `2`, `1`), and `Taper` (teal striped wedge pointing down with 4 numbered cards below: `0`, `1`, `2`, `3`).
- **Limitation / possible misreading:** Purely illustrative stimulus layout ("fitting only"); no accuracy or probe data is plotted, and only `Fan` and `Taper` display the 4-card response panel.

### 5. [causal_routing.png](../figures/causal_routing.png)
- **Title / caption claim:** "A head can look at the right card and push the answer away" — 16 turns, two discovery layouts; patches use known physical direction as a diagnostic.
- **Visible evidence:**
  - Top row (3 card-screen attention overlays for B31 H14): `Read · goal 2 output 2` (image mass 0.53) concentrates dark mass on card `2` (down arrow, goal=output); `Clockwise · goal 3 output 1` (image mass 0.77) puts darkest square on wrong output `1` and lighter mass on goal `3`; `Counterclockwise · goal 1 output 3` (image mass 0.97) puts darkest square on wrong output `3` and lighter mass on goal `1`.
  - Bottom left (`Direction added to final query · reconstructed attention`, "Mass at goal minus opposite card"): Across `31/6`, `31/14`, `31/10`, `31/11`, `35/5`, `35/12`, `Original` is near 0 (+0.01 to +0.05), `Cross-layout direction` is +0.14 to +0.22 (except `35/12` at +0.04), `Reversed` is negative (-0.06 to -0.17 except `35/12` at +0.03), and `Same-layout query` is highest (+0.12 to +0.47).
  - Bottom right (`Live patch after attention`, "Change in target log odds"): `31/6` (+0.14), `31/14` (+0.16), and `35/5` (+0.34) are positive, whereas `31/10 + 11` (-0.43), `All four at 31` (-0.10), `35/5 reverse` (-0.39), and `35/12` (-0.03) are negative.
- **Limitation / possible misreading:** Only 2 layouts and 16 turns, using known physical direction as a diagnostic. The reconstructed attention bar (`31/14` positive +0.22/+0.47) contrasts with the top Clockwise/Counterclockwise overlays where `B31 H14` puts heaviest raw attention on the *wrong* output card, and live patching `All four at 31` is net negative (-0.10) because `31/10 + 11` (-0.43) outweighs `31/6` and `31/14`.

### 6. [choice.png](../figures/choice.png)
- **Title / caption claim:** "A strong readout of the choice can miss a weight intervention" — fixed reference of four arrow layouts, B35 queries evaluated on the same card keys, development only; left shows donor layouts with mistakes, right reference includes the four discovery layouts being measured.
- **Visible evidence:**
  - Left (`When the answer is wrong`, "Chosen minus correct log attention mass"): `Head 12` (teal) is positive across all donor layouts (`Badges 34 errors`: +0.10 to +0.75; `Arrows 38 errors`: +0.33 to +1.10; `Spokes 28 errors`: +0.02 to +0.58). `Head 5` (orange) is mostly negative or near zero (-0.46 to +0.16), exceeding Head 12 in only 1 of 7 Spokes donor layouts.
  - Right (`When edited weights change the decision`, "Cosine with change in four log masses"): For `Product at 23`, `Native 23`, `Wide 23`, `Cascade`, and `Relay`, Head 12 averages ~+0.68 to +0.73 while Head 5 averages ~-0.22 to -0.47 (`Its sham`: H12 ~+0.29, H5 ~-0.07). For `Product at 31` and `Head 5 at 31`, Head 12 drops to ~-0.05 (with individual layout dots reaching ~-0.52 and ~-0.68) while Head 5 is positive (~+0.18, +0.25, wide scatter). `Chrono 23` and `Focus 23` show H12 ~+0.46/+0.50 and H5 near 0/-0.16.
- **Limitation / possible misreading:** Development-only data where the right panel's reference set overlaps the four measured discovery layouts. High per-layout dot spread on B31 edits (spanning negative to positive for both heads) and non-zero `Its sham` (+0.29 on H12) limit precision.

### 7. [composition.png](../figures/composition.png)
- **Title / caption claim:** "Both writes reach the decision. Their gains do not add." — same disconnected parent throughout, development selection, 208 turns across 26 layouts; sum predicts 200 of 208 joint choices, adding second edit fixes three and loses four relative to first.
- **Visible evidence:**
  - Left (`Correct vs opposite log mass`): Scatter of measured change under both edits vs sum of individual changes across `beacon`, `comet`, `pairs`, `tile`, `tilepair`. Points track y=x closely (200/208 match top choice; 8 circled discrepancies), with slight sub-additivity at higher positive sums (e.g., sum ~+3.5 -> measured ~+2.1; sum ~+2.2 -> measured ~+0.9).
  - Right (`Net correct relative to parent` table): `beacon / 48` (+3 Only 23, +2 Only 31, +3 Both); `comet / 32` (+2, 0, +2); `pairs / 48` (+3, +3, 0); `tile / 48` (+3, 0, +4); `tilepair / 32` (-1, 0, 0); `All / 208` (+10 Only 23, +5 Only 31, +9 Both).
- **Limitation / possible misreading:** Evaluated relative to a disconnected parent on development selection rather than the base model. Log-mass shifts appear nearly linear, yet discrete accuracy is non-additive: `All` drops from +10 (`Only 23`) to +9 (`Both`), and `pairs` loses all +3/+3 gains (0 under `Both`) while `tile` rises +3 to +4.

### 8. [conditional_spill.png](../figures/conditional_spill.png)
- **Title / caption claim:** "A conditional write still fires on unrelated inputs" — dot to bar end shows median to 95th percentile, cross marks maximum; guard rows are fitting anchors separate from scored preservation suite.
- **Visible evidence:** Log-x horizontal range plots of "Estimated L2 change after the shared gate" in two panels with different x-axis scales:
  - Left (`Final prefill position`, x from ~10^-3 to ~2×10^1): `Fit turn` (med ~3.0, 95th ~6.4, max ~8.9), `Discovery turn` (~3.3, ~7.1, ~9.7), `New calibration turn` (~1.7, ~8.0, ~15.8); read rows also fire substantially (`Fit read` ~0.58–3.3, `Discovery read` ~0.35–1.8, `New calibration read` ~0.60–4.7); `Guard with image` (~0.006–0.023) and `Guard text only` (~0.0024–0.020) are ~100×–1000× smaller.
  - Right (`Earlier positions`, x from ~2×10^-2 to ~5×10^0): `Fit image` (med ~0.27, 95th ~1.35, max ~4.7), `Fit other text` (~0.028–1.15), `Fit preceding seven` (~0.023–0.58), `Guard image` (~0.38, ~1.6, ~3.0), `Guard other text` (~0.03, ~0.48, ~1.4).
- **Limitation / possible misreading:** Different x-axis limits between left and right panels can visually understate the right panel: at earlier token positions, `Guard image` (med ~0.38, max ~3.0) and `Guard other text` (max ~1.4) match or exceed `Fit image` and `Fit other text`. At final prefill, non-turn `read` prompts still trigger large estimated L2 changes (0.35–4.7).

### 9. [coordinates.png](../figures/coordinates.png)
- **Title / caption claim:** "Four discovery boards · which coordinate does the change follow?" — signed cosine with recognition templates from 12 other layouts; each contrast changes sign with both command and source; blue is positive.
- **Visible evidence:** 15×12 heatmap across 4 contrasts (`Read the arrow`, `Turn without edit`, `Edit effect`, `Sham effect`) × (`Bearing`, `Slot`, `Digit`).
  - `Read the arrow`: Shifts from `23 streams` (+0.42 Bearing, +0.50 Slot, +0.18 Digit) to `31 H5` (+0.19, +0.33, +0.72) and `35 H5`/`35 heads` (+0.07/+0.06 Bearing, +0.93/+0.92 Digit).
  - `Turn without edit`: Peaks in `31 H5` Bearing (+0.55) and `31 output` Bearing (+0.27), with weak Digit (+0.22–+0.24) in `35 H5`/`35 heads` and `+0.08` at `End`.
  - `Edit effect`: Bearing is positive in `23 streams` (+0.56), `31 input` (+0.37), `31 streams` (+0.43), `35 input` (+0.32), `35 streams` (+0.30), but *negative* in `31 H5` (-0.19) and `35 H5` (-0.14); Digit rises in `31 heads`/`output` (+0.29/+0.35) and `35 H5`/`heads`/`output` (+0.44/+0.49/+0.36), finishing at `End` (+0.18 Digit, -0.02 Bearing).
  - `Sham effect`: Mostly near 0 except strong *negative* Slot and Digit in `35 H5` (-0.25, -0.42), `35 heads` (-0.14, -0.21), and `35 output` (-0.17, -0.24).
- **Limitation / possible misreading:** Limited to 4 discovery boards. Under `Edit effect`, `31 H5` Bearing reverses sign (-0.19 vs +0.55 for natural turning), and `Sham effect` at `35 H5` Digit (-0.42) is comparable in magnitude to `Edit effect` (+0.44), indicating strong non-edit background sensitivity in B35.

### 10. [coupling.png](../figures/coupling.png)
- **Title / caption claim:** "Do product components predict the output shift? · 104 selection images".
- **Visible evidence:** Four scatter plots of log-odds change vs disconnected (y) against measured product (x), colored by `Beacon`, `Pairs`, `Grid`, `Comet`, `Tile pair`.
  - `B23 · command-sensitive part`: `r +0.53 / sham r -0.06`; positive trend with wide spread around x=0..0.5 (y from -1.4 to +1.4) and `Pairs` spanning (-0.8, -1.7) to (+1.4, +2.2).
  - `B23 · common preference`: `r +0.15 / sham r -0.13`; diffuse cloud near origin with extreme `Pairs` outlier (-0.95, -3.4) and `Tile pair` outlier (-2.2, +1.6).
  - `B31 · command-sensitive part`: `r +0.78 / sham r +0.03`; strong positive trend driven primarily by `Beacon` (teal, x up to +1.6, y up to +1.6) and `Pairs`, while `Comet` and `Tile pair` cluster tightly around (0, 0).
  - `B31 · common preference`: `r +0.49 / sham r -0.09`; `Beacon` and `Pairs` spread into negative values (to y=-0.75) while `Comet` and `Tile pair` stay near (0, 0).
- **Limitation / possible misreading:** Measured relative to a disconnected parent on 104 selection images. The `r +0.78` at B31 mixes strong family separation (`Beacon` vs `Comet`/`Tile pair` near zero) rather than uniform correlation across all families.

### 11. [decode_and_patch.png](../figures/decode_and_patch.png)
- **Title / caption claim:** "A readable direction can fail to control the answer".
- **Visible evidence:**
  - Panel A (`Read the intended bearing from the last row`): `Name direction · same pixels` peaks at ~1.00 (B31) and stays high (~0.97 B35, ~0.87 B39). `Arrow choices · fit` peaks at ~0.85 (B31) then drops to ~0.65 (B35). `Arrow choices · discovery` dips below 0.25 chance at B27 (~0.22), peaks at ~0.78 (B31), and falls to ~0.47 (B35) and ~0.34 (B39). `Other choices · fit` stays low (~0.21–0.41).
  - Panel B (`Arrow fit across eight post-image rows (%)`): Peak decoding at B31 token positions -3 (`91%`), -6 (`90%`), -1 (`85%`), -7 (`78%`), and B35 pos -6 (`86%`). Positions -8 (`31–38%`), -5 (`35–47%`), and -2 (`18–52%`) remain consistently low.
  - Panel C (`Direct patches · one dot per layout`): `Recognition mean B23` shifts +0.42 Intended / -0.36 Reversed; `Same layout B31` shifts +1.02 / -1.15; `Same layout B35` shifts +0.88 / -0.86; but `Word report B31` averages ~-0.02 Intended / ~-0.06 Reversed with dots straddling zero.
  - Panel D (`Rank-2 weight test on new layouts`, "Correct on 208 selection turns"): `Base` `109`, `Pi` `104`, `Sidecar` `103`, `Zero` `103`, `Turn23` `100`, `Sham` `98`.
- **Limitation / possible misreading:** `Name direction` in A uses `same pixels` (in-sample) and yet `Word report B31` direct patches in C fail completely (~0 mean change). In D, every tested rank-2 edit (`Pi`, `Sidecar`, `Zero`, `Turn23`) scores *lower* than `Base` (109/208).

### 12. [desktop_case_1.png](../figures/desktop_case_1.png)
- **Title / caption claim:** "Episode 6 · Wires · actual pre-action frames and accepted click coordinates".
- **Visible evidence:** Top row (`Pi / complete`) executes 4 steps: `click(205, 271)` on `Elm`, `click(795, 271)` on `Pond`, `click(858, 916)` on `Connect`, then `done` showing "Saved successfully". Bottom row (`Edited / incomplete`) takes 6 steps without a single accepted action (`Invalid syntax` at steps 1, 2, 3, 5; `Invalid spacing` at 4; `Length limit` at 6), leaving the UI unchanged.
- **Limitation / possible misreading:** Single qualitative episode (`Episode 6`); failure is action-format/tokenization breakdown rather than spatial misclick, and cannot establish overall frequency.

### 13. [desktop_case_2.png](../figures/desktop_case_2.png)
- **Title / caption claim:** "Episode 0 · Shelf · actual pre-action frames and accepted click coordinates".
- **Visible evidence:** Top row (`Pi / incomplete`) hits `Length limit` (1) and `Invalid spacing` (2–5) before clicking `Tide` at `click(145, 681)` on step 6, failing to save within 6 steps. Bottom row (`Edited / goal on disk`) hits `Invalid syntax` (1) and `Invalid spacing` (2–3), then clicks `Tide` (`click(143,679)` at 4) and `Save selection` (`click(858, 919)` at 5), resulting in "Saved successfully" on screen at step 6 while emitting `Invalid syntax` instead of `done`.
- **Limitation / possible misreading:** Single episode (`Episode 0`); both `Pi` and `Edited` exhibit frequent syntax/spacing errors, and `Edited` reaches the goal state on disk despite failing to terminate cleanly with `done`.

### 14. [desktop.png](../figures/desktop.png)
- **Title / caption claim:** "Strict desktop completion · numbers show invalid actions, up to six turns per episode" — original episode ID, Shelf on left, Wires on right.
- **Visible evidence:** 7×24 grid (`Base`, `Pi`, `Converted`, `Zero`, `Disconnected`, `Sham`, `Edited` × 12 Shelf + 12 Wires episodes).
  - On `Shelf` (left 12 episodes): 0 episodes reach `Complete` for *any* model; every episode incurs 3–6 invalid actions, leaving `Goal on disk, incomplete` (e.g., `Base` 11/12, `Edited` 11/12) or `Goal absent`.
  - On `Wires` (right 12 episodes): `Converted` and `Zero` are identical in every cell (`4 Complete`, `4 Goal on disk, incomplete`, `4 Goal absent`); `Base` and `Pi` get `2 Complete` each; `Disconnected` gets `2 Complete`; `Sham` gets `0 Complete` (8 `Goal absent`); `Edited` gets `0 Complete` (`8 Goal on disk, incomplete`, `4 Goal absent`).
  - No `Premature done` (orange) occurs in any cell.
- **Limitation / possible misreading:** Capped at 6 turns per episode. `Converted` and `Zero` have identical results across all 24 episodes. `Edited` achieves the goal on disk in 19/24 episodes (matching `Base`'s 20/24 in `Goal on disk`? Wait: `Base` has 2 Complete + 20 Goal on disk = 22/24 reaching goal, vs `Edited` 0 + 19 = 19/24) yet completes 0/24 strictly because invalid actions consume the turn budget before `done`.

### 15. [desktop_states.png](../figures/desktop_states.png)
- **Title / caption claim:** "Why did the desktop tasks fail?" — first action targets a required selection; a correct save on turn six leaves no time for done.
- **Visible evidence:**
  - Left (`Episodes out of 24` heatmap): `Base` (`First action` 6, `Reached` 23, `Shown again` 20, `Complete` 2); `Pi` (10, 16, 16, 2); `Converted` (4, 16, 13, 4); `Zero` (4, 16, 13, 4); `Disconnected` (5, 14, 13, 2); `Sham` (3, 15, 14, 0); `Edited` (4, 14, 9, 0).
  - Right (`Actions with the saved goal visible`): `Base` (27 Invalid, 7 Save again, 2 Done = 36), `Pi` (28, 4, 2 = 34), `Converted` (18, 1, 4 = 23), `Zero` (18, 1, 4 = 23), `Disconnected` (19, 7, 2 = 28), `Sham` (30, 1, 0 = 31), `Edited` (20, 2, 0 = 22).
- **Limitation / possible misreading:** `Base` reaches the goal in 23/24 episodes (higher than every variant: `Pi` 16, `Converted/Zero` 16, `Edited` 14), and `Converted`/`Zero` again match identically across every metric. The dominant failure mode across all rows is `Invalid` actions even after the saved goal is visible (18–30 occurrences).

### 16. [development_comparison.png](../figures/development_comparison.png)
- **Title / caption claim:** "Fourteen weight programs on the same 26 development layouts" — dashed lines mark original Pi (104) and Base (109); bars show paired 95% layout bootstrap intervals; selection used these cases; intervals are descriptive and do not account for choosing the largest estimate.
- **Visible evidence:**
  - Left (`Development selection`, correct turns out of 208): Only `multiply23` (`111`) and `cascade` (`110`) exceed `Base` (`109`); `relay` matches `Base` (`109`); `head5` (`107`), `multiply31` (`106`), `widepair`/`wide23`/`native23` (`105`) exceed `Pi` (`104`); `lens35`/`focus23` (`103`), `chrono23`/`switcher` (`102`), `turn23` (`100`), `signed31` (`98`) fall below `Pi` (`104`), with `lens35` (103 vs Sham 105), `chrono23` (102 vs Sham 104), and `signed31` (98 vs Sham 104) scoring worse than their matched Sham.
  - Middle (`Edit vs matched runtime`): Only `multiply23` (`+16 / -6`, CI ~+1 to +9) has a 95% bootstrap interval strictly above 0; `cascade` (`+16 / -7`), `relay` (`+15 / -7`), `multiply31` (`+6 / -1`), and `head5` (`+5 / -1`) touch or cross 0; 9 others span or sit below 0.
  - Right (`Edit vs matched sham`): Only `cascade` clears 0 slightly; `multiply23` touches 0; `signed31` is negative (~-2.9).
- **Limitation / possible misreading:** In-sample selection on the 26 development layouts without multiple-comparison correction. Furthermore, matched Runtime baselines sit at 101–104 (5–8 points below `Base` 109), so positive "Edit vs matched runtime" deltas mostly reflect recovery relative to degraded runtime baselines rather than clear gains over `Base`.

### 17. [development.png](../figures/development.png)
- **Title / caption claim:** None (no title, caption, or text beyond card digits `0`, `2`, `1`, `3`).
- **Visible evidence:** 3×4 stimulus gallery: top row shows 4 blue block arrows (Right, Down, Left, Up); middle row shows 4 gray disks with center dot and red circle at 3, 6, 9, 12 o'clock; bottom row shows 4 card-screen stimuli pairing a top teal arrow (Right, Down, Left, Up) with four numbered cards in fixed assignment `0`=Left, `2`=Right, `1`=Down, `3`=Up.
- **Limitation / possible misreading:** Stimulus illustration only; lacks labels indicating split, task, or model results.

### 18. [direct_errors.png](../figures/direct_errors.png)
- **Title / caption claim:** "All 12 incorrect direct reports on the four additional styles" — original O and shared-down conversion, 11 images, 10 layouts; same stripe appears with opposite commands; H5 is a fixed B31 head 5 direction readout translated to requested vocabulary; every unturned report was correct.
- **Visible evidence:** 12 error panels (`01`–`12`, Gaps `-0.37` to `-8.33`):
  - On 10 of 12 panels (`01`–`08`, `10`, `12`), `H5` decodes the exact `Goal` direction (`S`, `W`, `left`), while the model issues either the unturned bearing (`01, 02, 04, 06, 07, 08, 10`) or the opposite bearing (`03, 05, 12`).
  - `08 Stripe 03 / CW` and `09 Stripe 03 / CCW` show the same South-bar dial: the model outputs `S` for both turns in both directions, while H5 outputs `W` in all four turns (`08` Goal W, `09` Goal E).
  - `Stripe 05` shows a 3 o'clock bar in `10` (CW) vs a 6 o'clock bar in `11` (CCW).
- **Limitation / possible misreading:** Represents a specific model ("Original O and shared-down conversion") and only the 12 error turns (correct turns and unturned reports are not directly plotted). Notice H5 itself fails on `09 Stripe 03 CCW` and `11 Stripe 05 CCW` (outputting `W` instead of `E`).

### 19. [direct_sites.png](../figures/direct_sites.png)
- **Title / caption claim:** "How long does the correct bearing remain detectable on these errors?" — templates use the three other styles with the same response alphabet; each cell is a passive readout of a different state; right shows half the command difference along target-minus-issued contrast.
- **Visible evidence:**
  - Left (12 error rows × 12 state columns across `Block 31`, `Block 35`, `End Final`): For `01–07` and `10`, `B31 H5` through `B35 H5` consistently decode `Target direction` (teal), and `01, 02, 03, 10` remain teal through `B35 End` before flipping to red (`E`, actual wrong answer) at `Final`. On `04–07`, `B35 H12` flips red (`up`/`E`), yet `B35 Mid`, `B35 End`, and even `Final` still read teal (`Target direction`). On `08–09` (`Stripe 03`), `B31 Input/H5/Mid/End` and `B35 H5/Attn.` read red (`S`) and `Final` reads gray (`N`).
  - Right (`B31 output contributions`): Both `H5` (blue) and `Other 15` (orange) contribute positively (+1.0 to +3.0) along target-minus-issued on 10 of 12 rows (`01–07`, `10–12`), while on `08` H5 is slightly negative (~-0.2) and on `09` H5 is ~+0.5 with `Other 15` near 0.
- **Limitation / possible misreading:** Passive out-of-style template readouts do not test causal control, and on 5 of the 12 actual model errors (`04, 05, 06, 07, 11`), even the `Final` state passive readout decodes `Target direction` rather than the wrong token actually emitted by the model.

### 20. [drawing_other.png](../figures/drawing_other.png)
- **Title / caption claim:** "Ordered drawings · Half turns and reflections · Mean vertex error in a 1000-unit square / segment bearings correct. Dashed lines show the goal."
- **Visible evidence:** 8 rows (`08 180°`–`11 180°`, `12 Mirror`–`15 Mirror`) × 9 columns (`Source`, `Target`, `Base`, `Pi`, `Converted`, `Zero`, `Disconnected`, `Sham`, `Edited`):
  - `Pi` completes all 8 without `Invalid` (`22 / 3 of 3` on `12`, `10 / 3 of 3` on `13`). `Base` gets `Invalid` once (`10 180°`) and matches `Pi` on `13` (`10 / 3 of 3`).
  - `Converted` and `Zero` produce identical vertex errors, segment counts, and `Invalid` stops (`09, 10, 13`) across all 8 rows.
  - `Sham` stops `Invalid` on 7 of 8 rows (only drawing `12 Mirror`, `23 / 3 of 3`).
  - `Edited` stops `Invalid` twice (`09, 15`), improves `11 180°` to `164 / 3 of 3` (best across models), and completes `10 180°` (`325 / 1 of 3`) and `13 Mirror` (`246 / 2 of 3`) where `Converted/Zero/Disconnected/Sham` stopped `Invalid`, but worsens `08 180°` (`413 / 1 of 3` vs `Base` `299 / 2 of 3`, `Converted/Zero` `267 / 3 of 3`) and `14 Mirror` (`434 / 0 of 3` vs `Pi` `390 / 1 of 3`).
- **Limitation / possible misreading:** Small 8-example sample (`08`–`15`). `Converted` and `Zero` are identical on every example, and `Edited` shows mixed gains and regressions relative to `Base` and `Pi`.

### 21. [drawing_quarters.png](../figures/drawing_quarters.png)
- **Title / caption claim:** "Ordered drawings · Quarter turns · Mean vertex error in a 1000-unit square / segment bearings correct. Dashed lines show the goal."
- **Visible evidence:** 8 rows (`00 CW`–`03 CW`, `04 CCW`–`07 CCW`) × 9 columns (`Source`..`Edited`):
  - `Base` hits `Invalid / stop` on 4/8 (`01, 04, 06, 07`); `Pi` on 1/8 (`00`); `Converted` and `Zero` are **pixel- and metric-identical across all 8 rows** (1 `Invalid` on `07`, `69 / 3 of 3` on `04`); `Disconnected` has 2 `Invalid` (`06 length`, `07 stop`); `Sham` is `Invalid / stop` on all 8/8.
  - `Edited` stops `Invalid` once (`01 CW`), completes `07 CCW` (`243 / 3 of 3`) where `Base`, `Converted`, `Zero`, `Disconnected`, `Sham` all stopped `Invalid` and `Pi` got `192 / 0 of 3`, improves `05 CCW` vertex error (`399 / 0 of 3` vs `Base/Pi` 613, `Converted/Zero` 484), and matches `Converted/Zero` on `04 CCW` (`71 / 3 of 3`), while worsening `03 CW` (`393 / 0 of 3` vs `Base` 303).
- **Limitation / possible misreading:** Small 8-case set; `Converted` and `Zero` are identical throughout; even when `Edited` gets `3 of 3` segment bearings (`04`, `07`), vertex error can remain substantial (`243` in a 1000-unit square), and 5 of 8 rows still get `0 of 3` segment bearings.

### 22. [factor_link.png](../figures/factor_link.png)
- **Title / caption claim:** "Variation in the installed B23 operator across visual families" — side means positive dot product with required bearing; each point is a selection decision; sign and source recovered from channel ratio.
- **Visible evidence:**
  - Left (`What the four units encode` heatmap): Accuracy drops steadily across families: `Choice · discovery` (`Sign` 32/32, `Source` 25/32, `Target` 25/32, `Side` 31/32), `Beacon` (42/48, 28/48, 23/48, 40/48), `Pairs` (45/48, 18/48, 16/48, 30/48), `Tile` (35/48, 18/48, 17/48, 26/48), `Comet` (29/32, 8/32, 9/32, 18/32), `Tile pair` (19/32, 5/32, 4/32, 14/32).
  - Right (`Does the write move the decision?`): Scatter of change in target log odds vs disconnected control (y) against measured product projected onto target (x). While several `Gained` triangles lie at x > +1.5, `Gained` points also occur at negative x (down to -1.4), and `Lost` triangles occur at positive x (up to +2.05) as well as negative x; many `Same score` points show large negative y at positive x (e.g., x=+2.55, y=-2.1).
- **Limitation / possible misreading:** On `Comet` (28%) and `Tile pair` (12.5%, below 25% chance), `Target` encoding in the B23 units breaks down despite decent `Sign` accuracy. The right-panel relation between projected product and log-odds shift has substantial scatter and clear positive-x/negative-y and negative-x/positive-y counterexamples.

### 23. [family_examples.png](../figures/family_examples.png)
- **Title / caption claim:** "Clockwise from a downward cue · Pi with the projection sidecar".
- **Visible evidence:** 8 example panels for "Pi with the projection sidecar": correct on `Choice · fit` (3/3), `Tilepair · select` (3/3), `Beacon · select` (`left`/`left`), and `Comet · select` (0/0; comet has teal circle at bottom and orange cone pointing up); incorrect on `Spoke · fit` (Target 2, Output 0), `Badge · fit` (Target 0, Output 3), `Pairs · select` (Target 0, Output 1), and `Tile · select` (Target W, Output S).
- **Limitation / possible misreading:** Single illustrative turn per family for one specific model (`Pi with the projection sidecar`), mixing 4-card selection (`0–3`) and direct compass/direction formats (`Beacon`, `Tile`).

### 24. [family_transfer.png](../figures/family_transfer.png)
- **Title / caption claim:** "Which pictures support a correct turn? · raw correct counts".
- **Visible evidence:** Four 7×4 heatmaps (`Base`, `Pi`, `Converted`, `Zero`, `Disconnected`, `Sham`, `Edited` across 16 families):
  - `Primary` (/128): `Dial` (`Edited` 99 vs `Base/Converted/Zero/Sham` 87, `Pi` 84), `Map` (`Edited` 11 vs `Base` 7, `Pi/Sham` 5 — all far below 32 chance), `Path` (32–33 across all models, at chance), `Pencil` (`Edited` 118, `Pi` 116, `Converted/Zero` 113, `Base` 112, `Sham` 110).
  - `Replication` (/96): `Craft` (`Edited` 81 is lowest vs `Disconnected` 86, `Converted/Zero` 85, `Base/Sham` 84), `Orbit` (`Sham` 58 highest vs `Edited` 55), `Post` (`Base` 31 highest vs `Edited` 25, `Sham` 21), `Walls` (`Base` 22 vs `Edited` 18 lowest, below 24 chance).
  - `New bindings` (/96): `Chain` (`Edited` 39 vs `Base/Sham` 37), `Flag` (`Base` 55 highest vs `Edited` 47 lowest), `Gate` (`Pi` 42 highest vs `Edited` 40, `Base` 37), `Key` (`Pi` 52 highest vs `Edited` 48).
  - `Binding replication` (/64): `Cup` (`Base` 28 vs `Edited/Sham` 26), `House` (`Disconnected/Edited` 32 vs `Base/Pi` 28), `Joint` (`Sham` 25 highest vs `Edited` 20), `Runner` (`Converted/Zero` 32 vs `Edited/Sham` 27, `Base/Pi` 25).
- **Limitation / possible misreading:** `Converted` and `Zero` are numerically identical in all 16 columns. Outside `Dial` and `Pencil`, `Edited` shows no consistent advantage over `Base`, `Pi`, `Converted/Zero`, or `Sham`, ranking lowest on `Craft`, `Walls`, and `Flag`. Several families (`Map`, `Path`, `Post`, `Walls`, `Joint`) sit near or below 25% random chance across every model.

### 25. [forecast.png](../figures/forecast.png)
- **Title / caption claim:** "Does the gain follow the initial direction? · shaded cells fixed before replication".
- **Visible evidence:** Bar charts of correct counts by initial direction (`Right`, `Down`, `Left`, `Up`) comparing `Pi`, `Converted`, `Sham`, `Edited`:
  - `Dial` (/32, initial observation): Shaded `Down` jumps for `Edited` (`25` vs `Pi` 12, `Converted` 13, `Sham` 11); `Right` (`24` vs 25–26), `Left` (`19` vs `Sham` 20), `Up` (`31` all).
  - `Orbit` (/24, independent prediction): Shaded `Down` improves only slightly (`Edited` 10 vs `Converted` 8, `Sham` 7, `Pi` 6), while `Right` (`17` vs `19–22`) and `Up` (`19` vs `22–23`) drop `Edited` below all others (`Left`: 9 vs 4–6).
  - `Pencil` (/32, initial observation): Shaded `Left` improves (`Edited` 23 vs `Pi` 20, `Converted` 17, `Sham` 14); `Down` `31` vs `32`; `Right`/`Up` `32`.
  - `Craft` (/24, independent prediction): Shaded `Left` *drops* for `Edited` (`18`, lowest of all vs `Converted` 23, `Pi` 22, `Sham` 19); `Down` `15` also trails `Sham` `17`; `Right`/`Up` `24`.
- **Limitation / possible misreading:** The pre-registered direction-specific replication fails on both independent-prediction families: `Craft Left` reverses (lowest for `Edited`), and `Orbit Down` moves only +2 over `Converted` while `Edited` loses on `Right` and `Up`.

### 26. [frames.png](../figures/frames.png)
- **Title / caption claim:** "Does the turn follow the recognition axes on this same board?" — development only, 16 arrow layouts and 32 layouts with other symbols, one symbol at a time; pale bar allows arbitrary mixing of two axes per layout; much of the signed signal lies outside this recognition subspace.
- **Visible evidence:** Across `B31 H5`, `B35 H5`, `B35 H12`:
  - `Signed alignment`: Pooled diamonds are positive on `Arrows` (~+0.21, +0.29, +0.36) but collapse near zero on `Other` (~+0.03, +0.08, +0.03) with symmetric spread (-0.45 to +0.65).
  - `Contributions to pooled cosine`: `B31 H5 Arrows` (`0.200`) is almost all `Bearing`; `B35 H5 Arrows` (`0.283`) and `B35 H12 Arrows` (`0.350`) are dominated by `Number`; `Other` totals are `0.029`, `0.079`, `0.030`.
  - `Energy in reference span`: Only `11.0%` (`B31 H5 Arrows`) and `6.0%` (`B31 H5 Other`) lie in the 2-axis span; `B35 H5` captures `35.5%` / `26.5%` and `B35 H12` captures `40.0%` / `23.7%` (positive-rescaled shares are ~2.5%–23.5%).
- **Limitation / possible misreading:** Development only. Even on `Arrows`, 60%–89% of signal energy falls outside the recognition subspace, and on `Other` symbols the pooled signed alignment largely vanishes.

### 27. [frozen_examples.png](../figures/frozen_examples.png)
- **Title / caption claim:** "Original visual tests · first gain and first loss against converted Pi in each panel".
- **Visible evidence:** Six single-item examples comparing `Goal`, `Base`, `Pi`, `Converted`, `Sham`, `Edited`:
  - Gains vs `Converted`: `Compass / simulation` (`Goal 2`: `Edited 2`, all others `3`), `Bridge1 / texture1` (`Goal 2`: `Edited 2`, all others `3`), `Repeat / tracking` (`Goal 1`: `Base/Pi/Edited 1`, `Converted/Sham 2`).
  - Losses vs `Converted`: `Compass / abstraction` (`Goal 3`: `Edited 2`, all others `3`), `Bridge1 / route1` (`Goal 2`: `Pi/Converted/Sham 2`, `Base 3`, `Edited 1`), `Repeat / verification` (`Goal 1`: `Base/Converted/Sham 1`, `Pi 2`, `Edited 0`).
- **Limitation / possible misreading:** Purely illustrative single examples selected as "first gain and first loss against converted Pi" per sub-benchmark; provides no aggregate counts or statistical comparison.

### 28. [headingcheck.png](../figures/headingcheck.png)
- **Title / caption claim:** "Recovering the turn from B31 head 5 · converted Pi" — diagnostic readouts use known direction codes; only quartet mean uses the three other test images in the same layout.
- **Visible evidence:** Bar+diamond+axis plots for `Numbered arrows` (out of 128) and `Four other symbols` (out of 256):
  - `Numbered arrows`: `Actual output` is `74/128` (~58%, `Both signs` ~42%, `Correct axis` ~98%). B31 H5 readouts score higher: `Direct words` `105/128`, `Raw` `113/128`, `Fixed mean` `112/128`, `Other symbols` `102/128`, `Quartet mean` `118/128` (92%, `Both signs` ~84%).
  - `Four other symbols`: `Actual output` is `130/256` (~51%, `Both signs` ~12.5%, `Correct axis` ~99%). Every B31 H5 readout falls *below* actual output (`Direct words` `89/256`, `Raw` `80/256`, `Fixed mean` `92/256`, `Other symbols` `128/256`, `Quartet mean` `110/256`), and `Both signs correct` drops to ~1.5%–22%.
- **Limitation / possible misreading:** Readouts rely on known direction codes (and `Quartet mean` uses the other 3 test images in the layout). B31 H5 turn recovery holds on `Numbered arrows` (80–92%) but fails to transfer to `Four other symbols` (31–50%, with `Both signs correct` far below chance).

### 29. [independent.png](../figures/independent.png)
- **Title / caption claim:** "Quarter-turn accuracy and paired changes" — 95% intervals resample layouts within family; arrows count individual gains and losses; dotted line marks +5 points.
- **Visible evidence:** Four splits (`Primary` 64 layouts, `Replication` 48, `New bindings` 48, `Binding replication` 32):
  - `Primary`: `Edited` `260/512 (50.8%)` exceeds `Base`/`Pi` `238/512 (46.5%)`, `Converted`/`Zero`/`Disconnected` `240/512 (46.9%)`, and `Sham` `235/512 (45.9%)`, with paired CIs strictly positive (`+3.9` to `+4.9` pp).
  - `Replication`: `Edited` `179/384 (46.6%)` is **lowest of all 7 models** (`Base` `50.0%`, `Pi` `48.2%`, `Converted`/`Zero`/`Disconnected` `47.9%`, `Sham` `47.4%`), with negative paired point estimates (`-3.4` pp vs `Base`, CI strictly < 0, `25↑ 38↓`; `-0.8` to `-1.6` pp vs others).
  - `New bindings`: `Edited` `174/384 (45.3%)` trails `Base`/`Pi` (`46.6%`), matches `Converted`/`Zero`/`Disconnected` (`45.1–45.3%`), and leads `Sham` (`43.0%`); all CIs cross 0.
  - `Binding replication`: `Edited` `105/256 (41.0%)` equals `Base` (`41.0%`), leads `Pi` (`38.7%`), and trails `Converted`/`Zero` (`42.6%`), `Disconnected` (`43.0%`), and `Sham` (`42.2%`); all CIs cross 0.
- **Limitation / possible misreading:** `Converted` and `Zero` have identical counts across all four splits. The +3.9–4.9 pp gain in `Primary` reverses in `Replication` (-3.4 pp vs `Base`) and disappears in `New bindings` and `Binding replication`.

### 30. [initial_comparison.png](../figures/initial_comparison.png)
- **Title / caption claim:** "Quarter-turn accuracy and paired changes" — identical caption and layout to [independent.png](../figures/independent.png), showing only the `Primary` and `New bindings` rows.
- **Visible evidence:** Every count, percentage, paired delta, CI bar, and up/down arrow count in `Primary` and `New bindings` matches the corresponding rows in [independent.png](../figures/independent.png).
- **Limitation / possible misreading:** Omits `Replication` and `Binding replication` shown in [independent.png](../figures/independent.png), which contain the negative replication and null binding-replication results.

### 31. [initial_family.png](../figures/initial_family.png)
- **Title / caption claim:** "Which pictures support a correct turn? · raw correct counts".
- **Visible evidence:** Exact two-quadrant subset (`Primary` out of 128 and `New bindings` out of 96) of [family_transfer.png](../figures/family_transfer.png), with identical cell counts across all 7 models and 8 families.
- **Limitation / possible misreading:** Omits `Replication` and `Binding replication` quadrants shown in [family_transfer.png](../figures/family_transfer.png).

### 32. [interaction.png](../figures/interaction.png)
- **Title / caption claim:** "How much of the change depends on both the image and the command?".
- **Visible evidence:**
  - `Change in interaction` (mean log odds) & `After normalizing scale` (cosine): Positive in `Primary` (`+0.25` log odds / `+0.05` cosine vs `converted`; `+0.32` / `+0.075` vs `sham`), collapsing to ~0 in `Replication` and `New bindings`, and turning slightly negative in `Binding replication` (`vs sham` cosine CI strictly < 0, ~-0.045).
  - `Squared change vs converted`: `Interaction` accounts for only `12%` in `Primary`, `6%` in `Replication`, `9%` in `New bindings`, and `7%` in `Binding replication`, whereas `Shared` accounts for `43%–62%` and `Command` for `22%–38%`.
- **Limitation / possible misreading:** Even on `Primary`, 88% of squared log-odds change vs `Converted` is non-interactive (`Shared` + `Command` + `Image`), and the image×command interaction disappears on `Replication`, `New bindings`, and `Binding replication`.

### 33. [mediation.png](../figures/mediation.png)
- **Title / caption claim:** "How much of the weight effect survives a single site swap?" — discovery boards only; dots show four layout means; insertion uses disconnected arm; removal compares edit with site restored.
- **Visible evidence:**
  - Left (mean change in target vs opposite log odds, `Full edit` dashed line ~+1.30): `B23 combined MLP` produces `Insertion` ~+0.98 and `Removal effect` ~+1.19; `B35 head 5` produces ~+0.24 / ~+0.27; `B31 all heads` produces ~+0.05 / ~+0.09; `B31 head 5` is near 0 (~+0.01 / ~0.00).
  - Right (`Correct answers and both signs correct`, `Off` 16/32 [6 pairs], `On` 22/32 [7 pairs]): `B23 combined MLP` yields `Insert` 18/32 (7 pairs) and `Restore` 18/32 (6 pairs); `B31 head 5` and `B35 head 5` yield `Insert` 16/32 and `Restore` 21/32; `B31 all heads` yields `Insert` 16/32 and `Restore` 19/32.
- **Limitation / possible misreading:** Small discovery-board sample (4 layouts, 32 turns). Despite `B23 combined MLP` carrying ~75–90% of the continuous log-odds shift, single-site insertion achieves only +2/32 turns (18 vs 16) and restoring it leaves 18/32 (still above `Off` 16), while `B31 head 5` shows near-zero single-site log-odds effect.

### 34. [multiplication.png](../figures/multiplication.png)
- **Title / caption claim:** "Turn sign × source heading in four shared expert channels" — requested physical bearing; each point is a live Block 23 product.
- **Visible evidence:**
  - Top scatters: `Choice` (`25/32 bearings`) separates `Right`, `Down`, `Left`, `Up` cleanly into four quadrants; `Pairs` (`16/48 bearings`) overlaps heavily along x=0; `Comet` (`9/32 bearings`) compresses near the origin with inverted/opposite-quadrant points (`Left` blue at both (-1, -0.5) and (+0.9, +0.5); `Down` green at (-1.1, -1.5)).
  - Bottom-left (`Transfer of the internal computation`): Mean requested-direction component is positive in `Beacon` (B23 +0.38, B31 +0.74) and `Pairs` (B23 +0.42, B31 +0.25), near zero in `Tile` (+0.004, +0.05) and `Tilepair` (+0.09, +0.002), and negative at B31 in `Comet` (-0.07).
  - Bottom-right (`Complete responses`, 208 selection turns): `Base` `109`, `Pi` `104`, `Converted` `101`, `Deleted` `101`, `Sham` `103`, `Product` `111`.
- **Limitation / possible misreading:** Live B23 product multiplication generalizes to `Beacon` and partially to `Pairs`, but fails on `Tile`, `Comet`, and `Tilepair`. On the 208 selection turns, `Product` (`111`) beats `Base` (`109`) by 2 turns, while `Converted` (`101`) and `Deleted` (`101`) underperform `Base` and `Sham` (`103`).

### 35. [native_readouts.png](../figures/native_readouts.png)
- **Title / caption claim:** "Cross-family access to the turned direction · selection only" — answer uses disconnected bank; readouts use only fit layouts; shading gives 95% of shuffled direction counts at penalty 0.1.
- **Visible evidence:**
  - `Block 23` (top): Left bars show `Native readout` (`13/48` Beacon, `19/48` Pairs, `8/48` Tile, `9/32` Comet, `8/32` Tile pair) and `Installed product` (`23/48`, `16/48`, `17/48`, `9/32`, `4/32`) mostly near or below 25% chance (`4/32` Tile pair, `8/48` Tile). Right ridge-sensitivity plot shows `Turned direction` (`49–59/208`) remaining completely inside the shuffled 95% chance band (~43–62) across all penalties (`0.01`–`10.0`).
  - `Block 31` (bottom): `Native readout` jumps on `Beacon` (`42/48`) and reaches `23/48` Pairs and `18/48` Tile, while collapsing below chance on `Comet` (`6/32`) and `Tile pair` (`6/32`). Overall `Turned direction` peaks at `95/208` (penalty 0.1), clear of the shuffled band, ahead of `Source` (`85`) and `Sign × source` (`75`).
- **Limitation / possible misreading:** Selection-only layouts using the disconnected bank. At Block 23, the native readout does not exceed shuffled chance for the turned direction; at Block 31, above-chance decoding is concentrated in `Beacon`/`Pairs`/`Tile` and fails on `Comet` and `Tile pair`.

### 36. [other_transfer.png](../figures/other_transfer.png)
- **Title / caption claim:** "Geometric transfer beyond a single turn" — all close requires every vertex within 50; position and centered shape errors use a 1000-unit side and lower is better.
- **Visible evidence:**
  - Left (`Unfitted transformations · raw correct`, out of 384): `Pi` leads (`228/384`: 70 `180°`, 85 `Vertical axis`, 73 `Horiz. axis`), followed by `Disconnected`/`Sham` (`226`), `Base`/`Converted`/`Zero` (`225`), and `Edited` lowest (`224/384`: `71/128`, `72/128` lowest Vertical, `81/128` highest Horiz.).
  - Right (`Ordered drawing · median errors on valid paths`, out of 16): `Pi` gets `15/16` valid (`1/16` all close, `11/45` bearings, `297.7` pos, `233.6` shape); `Converted` and `Zero` are identical (`12/16` valid, `0/16` all close, `13/36` bearings, `338.2` pos, `278.3` shape); `Edited` gets `13/16` valid, `0/16` all close, `18/39` bearings, `259.5` pos, `245.0` shape; `Sham` gets only `1/16` valid (`3/3` bearings, `22.7` pos, `23.3` shape).
- **Limitation / possible misreading:** `Edited` scores lowest overall on unfitted transformations (224/384) and gets `0/16` all-close drawings. `Sham`'s low `22.7`/`23.3` error reflects only 1 valid path out of 16. `Converted` and `Zero` are identical across both panels.

### 37. [output_field.png](../figures/output_field.png)
- **Title / caption claim:** "Does the hidden change track the correct turn or the answer given?" — partial cosines with recognition templates from separate layouts of same style; Goal removes measured-output component, Output removes goal component; no causal or single-request claim.
- **Visible evidence:**
  - `Arrow cards / 16 layouts`: `B31 H5 / bearing` tracks `Goal` across all three output representations (`+0.454` Log mass, `+0.381` Probability, `+0.512` Hard choice) with `Output` near zero (`+0.033` to `+0.061`). `B35 H5 / number` and `B35 H12 / number` track `Output` on Log mass (`+0.280`, `+0.304`), but under `Hard choice`, `B35 H5 / number` flips to `Goal` (`+0.266` vs `-0.084` `Output`).
  - `Other symbols / 32 layouts`: All `bearing` rows drop near zero or negative (`-0.123` to `+0.020`), while `B35 H5 / number` and `B35 H12 / number` track `Output` across all three metrics (`+0.116` to `+0.279`) with `Goal` near zero (`-0.011` to `+0.029`).
- **Limitation / possible misreading:** Purely observational partial cosines sensitive to output parameterization (`Hard choice` flips `B35 H5 / number` relative to `Log mass`). On `Other symbols`, B31 H5 loses Goal bearing tracking entirely, and B35 number subspaces track only the model's emitted answer.

### 38. [pair_decomposition.png](../figures/pair_decomposition.png)
- **Title / caption claim:** "A better average margin can accompany fewer correct pairs".
- **Visible evidence:**
  - Left (`Edited minus converted · mean log-odds change`): `Dial` and `Pencil` show positive `Signed contrast` (~+0.39, +0.59) and `Weaker sign` (~+0.45, +0.71). By contrast, `Path`, `Orbit`, `Post`, `Chain`, `House`, and `Joint` show large positive `Absolute bias` (+0.38 to +0.82, CIs > 0) paired with near-zero `Signed contrast` and strongly negative `Weaker sign` (-0.35 to -0.80, CIs < 0). `Walls` shows the opposite (`Absolute bias` ~-0.38, `Weaker sign` ~+0.37).
  - Right (`Percent of images · converted above, edited below`): `Edited` increases `Both right` in `Dial` (~45% -> ~61%) and modestly in `Pencil`, `Chain`, `Key`, but *reduces* `Both right` in 9 of 16 families (`Craft` ~85%->77%, `Orbit` ~44%->29% with added `Invalid`, `Post`, `Flag`, `Gate`, `Cup`, `House`, `Joint`, `Runner`).
- **Limitation / possible misreading:** Demonstrates that positive mean signed contrast can conceal rising directional bias that harms the weaker sign and lowers paired (`Both right`) accuracy in a majority of tested families.

### 39. [paired_novelbind.png](../figures/paired_novelbind.png)
- **Title / caption claim:** "New bindings · paired outcomes against converted Pi".
- **Visible evidence:** Top (`Pair gained · chain 06`): `Pi`/`Converted`/`Sham` fail CCW (`C✗`, Converted `-0.56`); `Edited` passes all 3 (`B✓ C✓ A✓`, `+0.39` CW, `+1.06` CCW). Bottom (`Pair lost · chain 03`): `Base`/`Converted`/`Sham` pass all 3 (`Converted` `+0.55`/`+0.88`); `Edited` fails CCW (`B✗`, `-0.73` vs `+0.98` CW).
- **Limitation / possible misreading:** Two single-layout case examples illustrating opposite outcomes; cannot represent overall `New bindings` family accuracy.

### 40. [paired_repeatbind.png](../figures/paired_repeatbind.png)
- **Title / caption claim:** "Binding replication · paired outcomes against converted Pi".
- **Visible evidence:** Top (`Pair gained · runner 03`): `Base` (`+1.44`/`+1.42`) and `Sham` (`+0.32`/`+1.00`) already pass all 3; `Converted` fails CCW (`-0.35`); `Edited` passes all 3 (`+0.07` CW, `+0.67` CCW). Bottom (`Pair lost · runner 02`): `Base`, `Pi`, `Converted`, and `Sham` all pass all 3; `Edited` fails CCW (`0✗`, `-1.98` vs `+0.79` CW).
- **Limitation / possible misreading:** Two isolated case examples; on `runner 03`, `Edited`'s CW margin (`+0.07`) is minimal and `Base`/`Sham` were already correct.

### 41. [paired_replicate.png](../figures/paired_replicate.png)
- **Title / caption claim:** "Replication · paired outcomes against converted Pi".
- **Visible evidence:** Top (`Pair gained · craft 11`): `Base` and `Pi` pass all 3; `Converted` and `Sham` fail CCW by answering `down✗` (even though their `Target vs opposite` log-odds bars are `+0.35`/`+0.50`); `Edited` passes all 3 (`+2.36`/`+0.45`). Bottom (`Pair lost · craft 01`): `Base`, `Pi`, `Converted`, `Sham` all pass all 3; `Edited` answers `down✗` on CW (`-1.40` CW vs `+8.63` CCW).
- **Limitation / possible misreading:** Two individual examples; illustrates both that "Target vs opposite" log-odds can remain positive when the model emits a third/unturned answer (`down`), and that `Edited` exhibits a strong `+8.63`/`-1.40` asymmetry on `craft 01`.

### 42. [paired_transfer.png](../figures/paired_transfer.png)
- **Title / caption claim:** "Primary · paired outcomes against converted Pi".
- **Visible evidence:** Top (`Pair gained · dial 01`): `Base`, `Converted`, and `Sham` fail both CW (`1✗`) and CCW (`2✗`) with `-2.45` to `-2.94` log odds; `Pi` passes CCW (`+2.08`) and fails CW (`-2.27`); `Edited` passes all 3 (`+0.29` CW, `+0.52` CCW). Bottom (`Pair lost · dial 03`): `Base`, `Pi`, `Converted`, and `Sham` pass all 3; `Edited` fails CCW (`2✗`) despite `+5.51` on the target-vs-opposite (`0` vs `3`) metric.
- **Limitation / possible misreading:** Two single-item examples; `dial 03` highlights how "Target vs opposite" log odds (`+5.51`) can remain strongly positive when the model selects an orthogonal wrong card (`2`).

### 43. [parallel_heads.png](../figures/parallel_heads.png)
- **Title / caption claim:** "Two neighboring heads recover the same direct turns" — Block 31, heads 5 and 6 share keys and values, one fixed readout from 96 direct recognition requests; bars split signed projection of attention output.
- **Visible evidence:**
  - `Correct turns`: On `New arrows` (n=256) and `Words` (n=32), `Answer`, `H5`, and `H6` all sit at ~94%–100%. On `Numbers` (n=32) and `More arrows` (n=96), `Answer` drops to `50%` and `~60%` while `H5` stays high (~94%, ~92%) and `H6` sits lower (~78%, ~77%). On `Spoke / badge` (n=128) and `Fan / taper` (n=128), `H5` (~55%, ~45%) and `H6` (~45%, ~45%) drop near or below `Answer` (~52%, `50%`).
  - `Physical signal by head` (`H5` + `H6` + `Rest`): `5.75` (`New arrows`), `5.19` (`Words`), dropping to `1.52` (`Numbers`), `1.46` (`More arrows`), `0.18` (`Spoke / badge`), and `0.02` (`Fan / taper`).
  - `Same 16 images`: Switching prompt vocabulary from `Words` to `Numbers` on the exact same 16 images cuts mean physical signal from `5.19` to `1.52` (consistent across all 4 layouts).
- **Limitation / possible misreading:** Development inputs with a single fixed readout. Both physical signal and head accuracy collapse on `Spoke / badge` and `Fan / taper` (`0.18`, `0.02`), and even on identical images `Numbers` loses >70% of the `Words` physical signal.

### 44. [partition.png](../figures/partition.png)
- **Title / caption claim:** "Attributing endpoint changes on complete four-option layouts".
- **Visible evidence:**
  - Left (`Share of the change vs conversion`): `Shared` (`29%–50%`), `Image` (`20%–25%`), and `Command` (`15%–29%`) dominate squared log-mass change across all 4 splits; `Command × axis` (`5%–7.5%`), `Other signed` (`5%–10%`), and `Ideal turn` (`~3%` Primary, `~1.5%` others) are small.
  - Right (`Average contribution over all component orders`, percentage points, restricted argmax): On `Primary`, `Command` (~+1.7), `Command × axis` (~+0.9), `Ideal turn` (~+1.5), and `Other signed` (~+0.7) have positive CIs above 0, whereas on `Replication` every component's CI straddles 0 (with `Command` ~-0.2 and `Command × axis` ~-0.55 negative).
- **Limitation / possible misreading:** Evaluated via restricted argmax on complete four-option layouts. `Ideal turn` contributes only ~1.5%–3% of squared change, and all positive `Primary` attributions lose significance or reverse point-estimate sign in `Replication`.

### 45. [physical_calibration.png](../figures/physical_calibration.png)
- **Title / caption claim:** "How closely can a place preference mimic the edit?" — first two rows omit entire target block from fitting; last two use only the other task; actual codebook supplied to this diagnostic.
- **Visible evidence:** Comparing `Edited` (diamond) against place-preference diagnostics (`Net correct vs conversion · four-option argmax`):
  - On `Dials`: `Edited` (+12 individual, +10 both) is closely matched or exceeded by `Center control by command` (+19, +14) and approximated by `Location × command` (+9, +6).
  - Cross-task `Orbits → dials` (fit only on Orbits, tested on Dials): `Center control by command` (+12, +10) and `Location × command` (+11, +8) match `Edited` (+12, +10) almost exactly.
  - On `Orbits` and `Dials → orbits`: `Edited` scores `0` (individual) and `-7` (both commands), whereas `Center control by command` predicts positive gains (`+8`/`+12` individual, `+2` both).
- **Limitation / possible misreading:** Diagnostic receives the actual codebook and uses four-option argmax. Demonstrates that a non-rotational place/location preference (`Center control by command` / `Location × command`), even when fitted out-of-task on Orbits, can mimic `Edited`'s `Dials` gains without capturing `Edited`'s `-7` regression on `Orbits` both-commands.

### 46. [pixels.png](../figures/pixels.png)
- **Title / caption claim:** "Checking the answer keys against the rendered pixels".
- **Visible evidence:** Six single-example verification cards: `Path · CW` (`north`), `Craft · CW` (`right`), `Orbit · CW` (`1`), `Gate · CCW` (`Closest contest · 1 · gap 0.125`), `Cup · CCW` (`Closest contest · 1 · gap 0.170`), `Line · 180 degrees` (`Maximum corner error 0.67 / 1000`).
- **Limitation / possible misreading:** Spot-check of 6 individual stimuli; confirms rendering fidelity on these examples but not across the full stimulus set.

### 47. [positions.png](../figures/positions.png)
- **Title / caption claim:** "Reading the actual display positions · fixed numbers around a center" — locations come from printed digits; each target location occurs equally often under each turn sign.
- **Visible evidence:**
  - `Dial`: Baseline models (`Pi`, `Converted`, `Zero`, `Disconnected`) heavily over-predict `Up` (`50–51` out of 128 vs 32 uniform) and under-predict `Down` (`12–13`), yielding poor `Down` accuracy (`11–12/32`). `Edited` shifts predictions strongly toward `Right` (`47`) and `Down` (`22`) and away from `Up` (`33`), raising `Right` (`31/32`), `Down` (`18/32`), and `Left` (`25/32`) while dropping `Up` (`25/32` vs `30–32`).
  - `Orbit`: Baseline models are relatively balanced (`24–25 Right`, `18–20 Down`, `24–28 Left`, `24–28 Up`, `0–1 Invalid`). `Edited` shifts predictions into `Right` (`28`) and `Down` (`31`) and away from `Left` (`19`) and `Up` (`16`, plus `2 Invalid`), improving `Right`/`Down` (`18/24`, `18/24`) while dropping `Left` (`11/24`) and `Up` (`8/24` vs `13–16`).
- **Limitation / possible misreading:** `Converted` and `Zero` are identical in all cells. Reveals that `Edited` induces a consistent spatial/position bias toward `Right`/`Down` and away from `Up`/`Left`, which happens to compensate for baseline `Down`-avoidance on `Dial` while causing net losses on `Orbit`.

### 48. [prefix.png](../figures/prefix.png)
- **Title / caption claim:** "Text activations change with a later image" — Converted Pi on numbered arrows, identical pre-image token IDs and positions within each command; four exact input repeats were identical; variation can arise from other parts of numerical implementation; measurements do not establish why.
- **Visible evidence:**
  - Left (`Opposite cues, same text`): At pre-image token positions (`0–67`), symmetric RMS differences between prompts differing only in the later image reach `~30%` (`B23`), `~43%` (`B31`), and `~57%` (`B35`).
  - Middle (`Bearing alignment`): Mean cosine between layouts is negative/near zero for `Text K` and `Text V` (`-0.031` to `+0.004`) vs positive for `Image K` (`+0.052` to `+0.084`) and `Image V` (`+0.046` to `+0.077`).
  - Right (`Replaying text attention`): `Causal mask` replay has `~1.0%–1.5%` relative output error across `B23`, `B31`, `B35`, versus `~55%–70%` for `Include future`.
- **Limitation / possible misreading:** Large pre-image activation differences (up to 57% RMS) occur despite identical pre-image token IDs/positions and low causal-mask attention replay error (~1–1.5%); as noted in the caption, the figure does not establish the cause (e.g., numerical/implementation/batching differences vs architectural non-causality).

### 49. [preservation.png](../figures/preservation.png)
- **Title / caption claim:** "Preservation and cost · small panels screen for damage".
- **Visible evidence:**
  - `Unchanged checks` (/16): `Edited` scores lowest on `Coding` (`2` vs `3` for all others) and `Code tests` (`2` vs `Base` `6`, `Pi`/`Disconnected` `5`, `Converted`/`Zero`/`Sham` `3`), ties `Base`/`Pi`/`Sham` on `Reasoning` (`12` vs `13`), and matches all models on `Language` (`15`), `Grounding` (`16`), `Tools` (`16`).
  - `Frozen spatial tasks` (/336): `Edited` improves `Compass` (`24/56` vs `17–22`), ties `Sham` on `Bridge 1` (`58/112`, below `Converted`/`Zero` `60`), is lowest on `Repeat` (`66/168`, tied with `Base`), and reaches `148/336` total (tied with `Sham`, slightly below `Converted`/`Zero` `150/336`, above `Base` `143` and `Pi` `137`).
  - `Desktop`: `Edited` matches `Sham` at `0/24` `Complete` (`Goal on disk` `14/24` vs `Base` `23/24`, `95/144` invalid actions).
  - Latency (`768 per arm`, ms): `Base` `94.7–97.4`, `Pi` `94.4–98.2`, `Converted` `95.6–99.0`, `Disconnected` `95.5–99.3`, `Zero` `97.6–100.8`, `Sham` `97.8–100.8`, `Edited` `97.9–100.6`.
- **Limitation / possible misreading:** Small screening panels (`16` per check, `24` desktop episodes). Note that `Zero` and `Converted` are identical on all accuracy panels yet differ by `2.0 ms` in median latency (`97.6` vs `95.6`), and `Edited` shows regressions on `Coding`/`Code tests` and `Desktop` while tying `Sham` on frozen spatial total.

### 50. [propagation.png](../figures/propagation.png)
- **Title / caption claim:** "Where the multiplication changes the decision · numbered arrows" — each dot represents one layout; compares change from disconnected bank with half the difference between opposing recognition states.
- **Visible evidence:** Across 11 stages (`23 streams`..`0–3 logits`) on 4 numbered-arrow layouts:
  - `Active edit` paired cosine similarity starts at `~0.25` (`23 streams`), dips to a minimum at `31 H5` (`~0.04`, one layout `-0.14`), rises at `31 attn` (`~0.25`) and `35 H5` (`~0.34`), dips to `~0.09` (`Final`), and reaches `~0.63` at `0–3 logits`. Projection onto recognition peaks earliest at `23 streams` (`~0.28`), dips at `31 H5` (`~0.06`), stays `~0.12–0.18` through `35 streams`, and drops to `~0.04`/`0.08` (`Final`/`0–3 logits`).
  - `Matched sham` turns strongly negative at `35 H5` (`~-0.31` cosine, `~-0.08` projection), `35 attn` (`~-0.18` cosine), and `0–3 logits` (`~-0.14` cosine, one dot `-0.39`).
- **Limitation / possible misreading:** Evaluated on only 4 numbered-arrow layouts relative to the disconnected bank. `31 H5` exhibits near-zero/mixed alignment on the edit trajectory, while `Matched sham` produces sizable negative alignment in Block 35 and output logits.

### 51. [query_check.png](../figures/query_check.png)
- **Title / caption claim:** "More signal can arrive from a region receiving less attention" — offline query prototype, heads 5 and 6, modeled changes on four numbered arrow layouts; right panel uses the same four arrow contexts for every donor; cannot establish transfer to a new shape.
- **Visible evidence:**
  - `Attention mass` & `Signed contribution`: For both `H5` and `H6`, `Numbers` attention mass *drops* (`-15.5` pp H5, `-23` pp H6) while `Source` (`+16`, `+18` pp) and `Suffix` (`+4`, `+12` pp) rise, yet `Numbers` still delivers positive `Signed contribution` (`+0.18` H5, `+0.38` H6) alongside `Source` (`+0.22`, `+0.50`) and `Suffix` (`+0.05`, `+0.31`).
  - `Borrowed queries`: On `Feather`, `Stripe`, `Hollow`, `Hole`, `Control`, `Active`, and `Sham` cluster closely (`~2.5–3.5`). Only on shaded numbered tasks (`Fan`, `Taper`) does `Active` (`~2.2`, `~2.6`) clearly exceed `Control` (`~1.05`) and `Sham` (`~0.3`).
- **Limitation / possible misreading:** Offline prototype evaluated inside the four arrow contexts rather than on novel shapes (as noted in caption). Shows attention-mass drop can coexist with positive signed contribution, and `Sham` substantially hurts `Fan`/`Taper` relative to `Control`.

### 52. [query_mode.png](../figures/query_mode.png)
- **Title / caption claim:** "A rank-one query change amplifies the local direction signal" — offline only, keys/values borrowed from earlier conversion, two B31 heads, four leave-one-layout-out fits; random controls have matched weight norms; 9 of 32 tie or beat active edit on individual turns; internal readouts only, no new answers.
- **Visible evidence:**
  - `Signed signal by layout`: `Active` (~2.8–3.9) roughly doubles `Control` (~1.4–2.2), while `Sham` (~0.35–1.9) and `Reverse` (~0.1–0.3) are lower.
  - `Mean cosine margin`: `Active` reaches `(~3.3, ~0.49)` vs `Control` `(~1.6, ~0.32)` centered among the 32 random controls (`~1.0–1.9`, `~0.21–0.36`).
  - `Readout accuracy`: `Turns / 32`: `Control` `29`, `Active` `30`, `Sham` `26`, `Reverse` `18`. `Pairs / 16`: `Control` `13`, `Active` `15`, `Sham` `11`, `Reverse` `4`.
- **Limitation / possible misreading:** Purely offline readout with borrowed K/V and no generated model answers. Despite doubling signed signal, readout accuracy gains only +1/32 turn (`29 -> 30`), and 9/32 norm-matched random controls match or beat the active edit on individual turns.

### 53. [readback.png](../figures/readback.png)
- **Title / caption claim:** "A query can encode a number while reducing attention to it" — Block 35, four arrow layouts, local calculations on measured query and key vectors; lower right uses joint 6D span after removing bearing; no responses were changed.
- **Visible evidence:**
  - `Crossed recognition queries in head 5` & `Two heads have opposite number effects`: In B35 H5, `Bearing` (`+0.46`/`+0.39`) and `Location` (`+0.51`/`+0.39`) matching-card log-mass contrasts are positive, whereas `Number` is negative (`-0.33`/`-0.37`), opposite to `H12` (`+1.68`/`+1.37`) and `H2` (`+0.48`/`+0.37`).
  - `The edit moves head 5 toward the number code`: `Edit` displaces H5 positively along `Bearing` (`+1.09`/`+1.44`) and `Number` (`+0.18`/`+0.21`) templates and negatively on `Location` (`-0.15`/`-0.07`).
  - `Contribution from location and number features`: `Edited` yields a **negative** change in log attention to target vs opposite (`-0.16` arrow templates, `-0.115` spoke/badge templates; `Sham` `-0.02`/`-0.01`, `Q-only edit` `~0.00`/`+0.015`).
- **Limitation / possible misreading:** Local non-causal calculation on 4 arrow layouts. Shows that although `Edited` shifts B35 H5 toward the number template, H5's number query suppresses attention to the matching number card and the joint location+number feature contribution is net negative.

### 54. [read_strength.png](../figures/read_strength.png)
- **Title / caption claim:** "A word-report query can lift the signal even with the wrong turn sign" — same 16 images, word and number responses, signed displacement through all 16 heads of B31; query swap holds number-prompt keys/values fixed; no model response was changed.
- **Visible evidence:**
  - `Swap into number context`: `Words` (`5.19`) vs `Numbers` (`1.52`). Inserting `Gate` (`1.72`), `Query` (`3.26`), or `Both` (`3.57`) lifts signal, but inserting `Other sign` (wrong turn sign) also lifts it to `3.07`.
  - `Word gain at block 31` (Mean `3.67`): `Query` (~1.81) and `Unresolved` (~1.53) dominate `Gate` (~0.33).
  - `Word gain at block 35` (Mean `0.71`): Signal shrinks ~5× and >80% (~0.59) is `Unresolved` (`Query` ~0.10, `Gate` ~0.02).
- **Limitation / possible misreading:** Local replay without changed model responses. The `3.07` lift from `Other sign` (vs `3.26` `Query`) shows the swapped query acts largely as an unsigned prompt-mode boost rather than carrying turn-specific direction, and most of the Block 35 gain is `Unresolved`.

### 55. [rebind.png](../figures/rebind.png)
- **Title / caption claim:** "Changing the number and location of every answer" — local replay of B35 H5, actual final input after edit with K/V from another layout; all comparisons reuse four development layouts.
- **Visible evidence:**
  - `Gain for the new bearing code` (4×4 matrix): Same-layout diagonal cells (orange boxes) are small (`0.24`, `0.20`, `0.08`, `0.14`), whereas off-diagonal cross-layout cells are mostly `0.60–1.03` (one cell `0.32`).
  - `All 16 layout combinations`: `Edit` shows `+0.62` `Bearing` with `-0.19` `Original slot` and `-0.15` `Original number`; `Q-only` shows `+0.57` `Bearing` with near-zero slot/number (`-0.03`, `+0.02`); `Native` is `+0.14`; `Sham` and `Q sham` are near 0.
  - `Same-layout calibration`: `Q-only` reaches `+0.53` (`Measured` and `Fixed K,V`), whereas `Edit` drops to `+0.17` (`Sham` `-0.10`).
- **Limitation / possible misreading:** Local B35 H5 replay on 4 development layouts. Pooling all 16 combinations inflates `Edit`'s bearing coefficient (`+0.62`) via off-diagonal cross-layout pairings (`0.32–1.03`), while same-layout gain (`+0.17`) is >3× weaker than `Q-only` (`+0.53`).

### 56. [relay_head.png](../figures/relay_head.png)
- **Title / caption claim:** "Block 31, head 5 carries the turn on arrows but loses it on spokes" — percentage of turns with same-image mean removed for diagnosis; directions use screen coordinates, down positive.
- **Visible evidence:**
  - Top 2D scatters: `Describe the arrow` separates all 4 bearings (`Decoded 30/32`, `Answered 30/32`); `Choose a numbered arrow` preserves quadrant separation (`Decoded 26/32`, `Answered 16/32`); `Choose a numbered spoke` collapses into an overlapping cluster near `(0,0)` (`Decoded 11/64`, below 25% chance, vs `Answered 36/64`).
  - Bottom-left (`same-image mean removed`): `Direction on same image` (`100%` side / `100%` bearing), `Numbered arrow` (`94%`/`94%`), `Numbered arrow fit` (`98%`/`96%`), `Triangle in disc` (`78%`/`63%`), dropping sharply on `Marked spoke` (`50%`/`31%`), `Fan` (`53%`/`31%`), and `Taper` (`62.5%`/`37.5%`).
  - Bottom-right (`Numbered arrows · 4 layouts`, target log-odds change): `Reversed patch` `-0.74`, `Forward patch` `+0.65`, `Sham weight` `0.00`, `Active weight` `+0.73`.
- **Limitation / possible misreading:** Bottom-left percentages use same-image mean centering; even so, B31 H5 bearing decoding collapses near 25% chance on `Marked spoke`, `Fan`, and `Taper`, and causal patching is tested only on 4 `Numbered arrows` layouts.

### 57. [replication_examples.png](../figures/replication_examples.png)
- **Title / caption claim:** "Replication and other transformations · first layout in each family".
- **Visible evidence:** 12 single-layout examples (`Craft`, `Orbit`, `Post`, `Walls` CW; `Cup`, `House`, `Joint`, `Runner` CW; `Dial` 180°, `Map` vertical mirror, `Path` horizontal mirror, `Pencil` 180°) comparing `Goal`, `Pi`, and `Edited`. `Pi` and `Edited` agree on all 5 correct items (`Craft`, `Runner`, `Dial`, `Path`, `Pencil`) and produce the *exact same wrong answer* on 6 of 7 errors (`Orbit` 1 vs 3, `Walls` up vs right, `Cup` 3 vs 0, `House` D vs B, `Joint` A vs B, `Map` W vs N), differing only on `Post` (`Pi` W, `Edited` S, `Goal` N).
- **Limitation / possible misreading:** Single first-layout example per family; cannot quantify family accuracy, though it shows `Edited` largely preserves `Pi`'s error modes on these 12 examples.

### 58. [replication_inputs.png](../figures/replication_inputs.png)
- **Title / caption claim:** "Replication and other transformations · first layout in each family".
- **Visible evidence:** Displays the exact same 12 stimulus panels as [replication_examples.png](../figures/replication_examples.png), labeled only with `Correct response` (`down`, `3`, `N`, `right`, `0`, `B`, `B`, `2`, `3`, `N`, `east`, `up`) and no model outputs.
- **Limitation / possible misreading:** Stimulus-and-ground-truth reference only; contains no model predictions or evaluation scores.

### 59. [resident.png](../figures/resident.png)
- **Title / caption claim:** "Same pixels, different readout · resident" — one of 16 shared images; each image gets both turn directions; four layouts change labels and positions.
- **Visible evidence:** On identical 16 shared images (32 turns), `Name direction` scores `31/32` with strong positive target-vs-opposite log odds (`+2` to `+12`, single `✕` on `Left` CW), whereas `Choose numbered arrow` drops to `19/32` (`Down`: `1/8 ✓`, negative log odds down to `-9`; `Left`: `3/8 ✓`; `Right`: `7/8 ✓`; `Up`: `8/8 ✓`).
- **Limitation / possible misreading:** Single model (`resident`) on 16 shared arrow layouts; demonstrates that card-selection failures are concentrated on `Down` and `Left` targets even when `Name direction` on the exact same pixels is `31/32`.

### 60. [rolecheck.png](../figures/rolecheck.png)
- **Title / caption claim:** "What do two attention heads carry across five types of matching task?" — development only, 12 counterbalanced blocks, 384 turns; templates use recognition on other blocks; four-image centering is a diagnostic.
- **Visible evidence:**
  - `Unturned source · cosine`: Negative throughout, peaking in magnitude at `35 H5 Number` (`-0.51`), `35 output Number` (`-0.41`), `31 output Number` (`-0.30`), and `23 streams Heading` (`-0.25`).
  - `Requested turn · cosine`: Weak everywhere (max `+0.18` at `31 H5 Heading`, `+0.10` at `31 output Heading` and `35 H5 Number`; `End` only `+0.03, +0.03, +0.05`).
  - `On the model's mistakes` (/180): `Correct heading` is decoded `92/180` (`51%`) in `B31 H5` and `52/180` (`29%`) in `B35 H5`; `Emitted number` is decoded `104/180` (`58%`) in `B31 H5` and `108/180` (`60%`) in `B35 H5`.
- **Limitation / possible misreading:** Development only with four-image diagnostic centering. `Requested turn` alignment is weak across all stages, while `Unturned source` exhibits a strong negative Number alignment at `35 H5` (`-0.51`), and on errors `B31 H5` tracks `Emitted number` slightly more often than `Correct heading`.

### 61. [source_structure.png](../figures/source_structure.png)
- **Title / caption claim:** "What survives in the estimated source direction? · development only".
- **Visible evidence:**
  - Left (`components of the two-channel estimate`): `Opposite-heading contrast` makes up `74%` (`Arrows`) and `61%` (`Beacon`) at `B23`, and `80%`/`76%` at `B31`, but drops sharply on `Pairs` (`22%` B23, `25%` B31), `Comet` (`17%`, `16%`), `Tile pair` (`~9%`, `25%`), and `Tile` (`~3%`, `~7%`), where `Mean offset` dominates (`86%–96%` on `Tile`, `85%` on `Tile pair` at B23).
  - Right (`Source classification (%)`): `Arrows` (~78–92%) and `Beacon` (~58–81%) classify well above 25% chance across alignment methods, `Pairs` and `Tile` reach ~31–56%, while `Comet` and `Tile pair` fall at or below 25% chance under `Installed` and `Offset + rotation` (`12%–25%`).
- **Limitation / possible misreading:** Development only. Outside `Arrows` and `Beacon`, the two-channel source direction estimate is heavily contaminated by `Mean offset` and `Axis only` components and fails to classify `Comet` or `Tile pair` above chance.

### 62. [suppression.png](../figures/suppression.png)
- **Title / caption claim:** "Which part of the query change limits the response?" — Block 35, head 5, local attention to correct card vs its opposite, four discovery layouts; location and number account for 7.5% of squared query motion and jointly oppose 0.283 of bearing's 0.680 log units; no responses or scores are adjusted.
- **Visible evidence:**
  - Left (`Cross the initial query and the change`): `Edited` achieves only `+0.33` on `Same layout` and `Other initial query` (vs `+0.53` for `Q-only edit`, `-0.08` for `Sham`), but jumps to `+0.73` under `Other change` and `Both from others` (averaging `+0.64` vs `Q-only`'s `+0.52`).
  - Right (`Partition the same-layout result`): `Edited` combines `+0.68` from `Bearing` with negative offsets from `Card location` (`~-0.17`), `Printed number` (`~-0.11`), `Other shared` (`~-0.05`), and `Remainder` (`~-0.015`), whereas `Q-only edit` gets `+0.52` from `Bearing` with negligible negative offsets.
- **Limitation / possible misreading:** Local B35 H5 attention decomposition on 4 discovery layouts without response adjustment. Shows that small location and number query terms (7.5% of squared motion) selectively cancel ~42% of the same-layout bearing attention gain (`0.283 / 0.680`) in `Edited` but not in `Q-only edit`.

### 63. [symbol_changes.png](../figures/symbol_changes.png)
- **Title / caption claim:** "Answer-number changes on the 336 frozen images · each number is correct 84 times".
- **Visible evidence:** Two 4×4 matrices (`Converted answer` 0–3 rows × `Edited answer` 0–3 columns):
  - `Number of changed responses` (57 total changes): `Edited` shifts heavily out of `3` (`3 -> 2`: `19`, `3 -> 1`: `10`, `3 -> 0`: `3`, totaling `32` exits) while shifting into `3` only `6` times (`0 -> 3`: `3`, `1 -> 3`: `2`, `2 -> 3`: `1`).
  - `Net correct from those changes`: `3 -> 1` (`+3`), `1 -> 2` (`+2`), `2 -> 1` (`+2`), offset by `0 -> 3` (`-3`), `0 -> 2` (`-2`), `2 -> 0` (`-2`), `3 -> 2` (`-2`), summing to `-2` net (`148` vs `150` out of 336).
- **Limitation / possible misreading:** Reveals a strong digit-selection shift away from `3` toward `1` and `2` that nets `-2` overall across 57 changed answers; does not break changes down by `Compass`, `Bridge 1`, and `Repeat`.

### 64. [transfer_examples.png](../figures/transfer_examples.png)
- **Title / caption claim:** "Transfer · first layout in each family".
- **Visible evidence:** 8 first-layout panels (`Dial`, `Map`, `Path`, `Pencil`, `Chain`, `Flag`, `Gate`, `Key` CW): `Edited` improves `Dial` (`Goal 1`, `Pi 2`, `Edited 1`), matches `Pi` correctly on `Pencil` (`right`), and produces the exact same wrong answer as `Pi` on the remaining 6 (`Map` `S` vs `W`, `Path` `east` vs `north`, `Chain` `D` vs `A`, `Flag` `A` vs `D`, `Gate` `3` vs `2`, `Key` `3` vs `1`).
- **Limitation / possible misreading:** Single first-layout example per family; illustrates shared error patterns with `Pi` outside `Dial`.

### 65. [transfer_inputs.png](../figures/transfer_inputs.png)
- **Title / caption claim:** "Primary and arbitrary-label transfer · first layout in each family".
- **Visible evidence:** Exact same 8 stimuli as [transfer_examples.png](../figures/transfer_examples.png), displaying only `Correct response` (`1`, `W`, `north`, `right`, `A`, `D`, `2`, `1`) with no model outputs.
- **Limitation / possible misreading:** Stimulus-and-ground-truth reference only.

### 66. [turn_errors.png](../figures/turn_errors.png)
- **Title / caption claim:** "Wrong axis, reversed command or no turn? · percentage of decisions by family".
- **Visible evidence:** 100% stacked bars (`Correct`, `Opposite turn`, `Copied source`, `Opposite source`, `Invalid`) for `Pi`, `Disconnected`, `Sham`, `Edited` across all 16 families:
  - `Dial`: `Edited` increases `Correct` (`77%` vs `66–70%`) by reducing `Opposite turn` (`16%` vs `30%`).
  - `Map` (`80–89%`), `Post` (`49–62%`), and `Walls` (`41–46%`) are dominated by `Copied source` (no turn).
  - `Path` is uniform `25% / 25% / 25% / 25%` across all 4 models.
  - `Craft` (`Edited` `84%` vs `Disconnected` `90%`, `Sham` `88%`, `Pi` `85%`) and `Orbit` (`Edited` `57%` vs `Sham` `60%`, `Disconnected` `58%`, with small `Invalid`) show no `Edited` gain.
  - `New bindings` and `Binding replication` have almost no `Copied source`, splitting across `Correct` (`31–54%`), `Opposite turn` (`26–53%`), and `Opposite source` (`0–36%`), with `Edited` trailing or matching controls.
- **Limitation / possible misreading:** Percentages are rounded to integers (very small segments are unlabeled). Highlights distinct failure regimes across families (`Copied source` vs `Opposite turn` vs `Opposite source`).

### 67. [turn_maps.png](../figures/turn_maps.png)
- **Title / caption claim:** "Does the same turn work on all four headings?" — each square is one command on four related images; number at right counts perfectly rotated sets of four.
- **Visible evidence:** Grid of 4-heading patterns (`Correct rotation`, `Always copy`, `Constant`, `Other permutation`, `Partial`, `Invalid`) for `Converted` vs `Edit` (`CW` and `CCW`) across 16 families:
  - `Primary`: `Edit CCW` rises to `20/64` vs `Converted CCW` `10/64` (driven by `Pencil` and `Dial`), while `CW` stays `11/64` vs `11/64`; `Map` shows many `Always copy` cells; `Path` is 100% `Constant`.
  - `Replication`: `Edit CW` drops from `9/48` (`Converted`) to `4/48` (losses on `Craft`), `CCW` stays `7/48` vs `7/48`, and `Orbit` has `Invalid` squares (`2` on `Edit CW`, `1` on `Converted CW`).
  - `New bindings`: `Edit` achieves `0/48` (`CW`) and `0/48` (`CCW`) vs `Converted` `1/48` and `2/48`.
  - `Binding replication`: `Edit` gets `0/32` (`CW`) and `1/32` (`CCW`, on `House`) vs `Converted` `0/32` and `0/32`.
- **Limitation / possible misreading:** Complete 4-heading equivariance (`Correct rotation`) is largely confined to `Pencil` and `Craft`, decreases on `Replication CW`, and is `0/96` for `Edit` on `New bindings`.

### 68. [valuepool.png](../figures/valuepool.png)
- **Title / caption claim:** "Can a fixed readout recover the local signal?" — Converted Pi, intrinsic head vectors and offline substitutions on 32 numbered-arrow turns; diamonds show fraction of pictures with both commands correct; no actor answer changed.
- **Visible evidence:**
  - `B31 H5 · bearing` (out of 32): `Measured` (`28`, `13/16` pairs), `Reconstruction` (`28`, `13/16`), `Fixed query and gate` (`28`, `12/16`), `Keep values adaptive¹` (`28`, `12/16`), and `Average suffix values¹` (`28`, `13/16`) all preserve decoding, whereas `Average image values¹` (`23`, `8/16`), `Fixed attention and gate` (`22`, `7/16`), `Average both values¹` (`21`, `6/16`), `Fixed from recognition` (`10`, `1/16`), `Uniform image only` (`8`, `0/16`), and `Exchange both values¹` (`4`, `0/16`) drop sharply.
  - `B35 H5 · digit`: All 11 rows sit between `9` and `14/32` with pairs at `0/16` or `1/16` (`Measured`: `13/32`, `0/16` pairs).
- **Limitation / possible misreading:** Offline substitutions on 32 numbered-arrow turns in `Converted Pi` only (`¹` rows average across both commands on the same image). Shows B31 H5 bearing depends specifically on adaptive image-token attention/values, while B35 H5 digit is near chance throughout.

### 69. [windows.png](../figures/windows.png)
- **Title / caption claim:** "GPU windows on Atlas · 1 Hz device samples".
- **Visible evidence:** Three VRAM/job/launch timelines: `W1 · Discovery and weight edits` (`20,358` calls, `05:31:10 UTC`, ~73 min, ~21 launches, ~31 GiB VRAM when active), `W2 · Transfer and preservation` (`16,175` calls, `06:21:51 UTC`, ~42.5 min, 4 launches), `W3 · Replication and site swaps` (`7,260` calls, `06:42:56 UTC`, ~20.7 min, 5 launches).
- **Limitation / possible misreading:** Operational execution telemetry only; contains no behavioral or mechanistic measurements.

---

## Synthesis

### Strongest Overlooked Patterns
1. **The `Primary` accuracy gain does not survive independent replication and is concentrated in `Dial` + `Pencil`:**
   - In [independent.png](../figures/independent.png) (vs the partial [initial_comparison.png](../figures/initial_comparison.png)), `Edited` rises on `Primary` (`50.8%` vs `Base` `46.5%`, `Converted`/`Zero`/`Disconnected` `46.9%`, `Sham` `45.9%`) but drops to the **lowest** accuracy of all 7 models on `Replication` (`46.6%` vs `Base` `50.0%`, `Sham` `47.4%`; `-3.4` pp vs `Base` with CI strictly `< 0`), and ties or trails baselines on `New bindings` (`45.3%` vs `Base` `46.6%`) and `Binding replication` (`41.0%` vs `Disconnected` `43.0%`).
   - In [forecast.png](../figures/forecast.png), both pre-registered ("shaded cells fixed before replication") predictions fail on independent data: `Orbit Down` moves only from `8/24` (`Converted`) to `10/24` while `Edited` drops lowest on `Right` (`17`) and `Up` (`19`), and `Craft Left` reverses to lowest of all (`18/24` vs `Converted` `23/24`, `Pi` `22/24`, `Sham` `19/24`).
   - In [turn_maps.png](../figures/turn_maps.png), complete 4-heading rotation on `Replication CW` drops from `9/48` (`Converted`) to `4/48` (`Edit`), and `New bindings` hits `0/96` (`0/48` CW, `0/48` CCW).

2. **Spatial/digit bias and place-preference mimicry underlie much of the apparent `Primary` effect:**
   - [positions.png](../figures/positions.png) shows `Edited` shifts predictions strongly toward `Right` and `Down` and away from `Up` (and `Left` on `Orbit`). On `Dial` (where `Pi`/`Converted`/`Zero`/`Disconnected` under-predicted `Down` at `12–13/128`), this bias repairs `Down` (`12 -> 18/32`) and boosts `Right` (`24 -> 31/32`); on `Orbit` (where baselines were balanced), the same `Right`/`Down` shift (`28`, `31` of 96) collapses `Up` (`8/24` vs `13–16`) and `Left` (`11/24` vs `13–15`).
   - [physical_calibration.png](../figures/physical_calibration.png) demonstrates that a non-rotational place-preference model (`Center control by command`, `Location × command`) fitted *only* on `Orbits` (`Orbits → dials`) reproduces `Edited`'s `Dials` gains (`+12` individual, `+10` both) identically.
   - [symbol_changes.png](../figures/symbol_changes.png) shows an analogous digit shift on the 336 frozen images (`32` shifts out of `3`, mostly `3 -> 2` [`19`] and `3 -> 1` [`10`], vs only `6` shifts into `3`), netting `-2` (`148` vs `Converted` `150`).
   - [pair_decomposition.png](../figures/pair_decomposition.png) and [interaction.png](../figures/interaction.png) confirm that `Edited` adds `Absolute bias` (`+0.38` to `+0.82`) that reduces `Both right` paired accuracy in 9 of 16 families, while image×command `Interaction` accounts for only `6%–12%` of squared log-odds change (`Shared` + `Command` dominate at `67%–84%`) and disappears outside `Primary`.

3. **`Converted` and `Zero` are behaviorally identical across every evaluation, while `Base` outperforms `Runtime`/`Pi`/`Converted` on several benchmarks:**
   - Across [desktop.png](../figures/desktop.png), [desktop_states.png](../figures/desktop_states.png), [drawing_other.png](../figures/drawing_other.png), [drawing_quarters.png](../figures/drawing_quarters.png), [family_transfer.png](../figures/family_transfer.png), [independent.png](../figures/independent.png), [other_transfer.png](../figures/other_transfer.png), [positions.png](../figures/positions.png), and the accuracy panels of [preservation.png](../figures/preservation.png), `Converted` and `Zero` show exact identical cell counts and drawing paths (differing only by `2.0 ms` median latency in [preservation.png](../figures/preservation.png)).
   - In [development_comparison.png](../figures/development_comparison.png), all matched `Runtime` baselines sit at `101–104/208` (5–8 turns below `Base` `109/208`), so positive `Edit vs matched runtime` bars largely recover lost runtime-baseline performance rather than clearly beating `Base` (only `multiply23` `111` and `cascade` `110` exceed `Base` `109`). Similarly, `Base` leads all variants on `Replication` (`50.0%` in [independent.png](../figures/independent.png)), `Desktop Goal on disk` (`23/24` in [desktop_states.png](../figures/desktop_states.png)), and `Code tests` (`6/16` in [preservation.png](../figures/preservation.png)).

4. **Off-target spill and preservation regressions in syntax-sensitive tasks:**
   - [conditional_spill.png](../figures/conditional_spill.png) shows substantial estimated L2 changes on non-turn `read` inputs (`0.35–4.7`) at the final prefill position and on `Guard image` (`med ~0.38, max ~3.0`) and `Guard other text` (`max ~1.4`) at earlier positions.
   - [desktop.png](../figures/desktop.png), [desktop_states.png](../figures/desktop_states.png), [desktop_case_1.png](../figures/desktop_case_1.png), [desktop_case_2.png](../figures/desktop_case_2.png), and [preservation.png](../figures/preservation.png) show `Edited` completes `0/24` desktop tasks (with `95/144` invalid actions and `14/24` goal on disk vs `Base` `23/24`) and scores lowest on `Coding` (`2/16`) and `Code tests` (`2/16`).

### Key Counterexamples (Mechanistic Claims vs Plotted Data)
- **Readable direction without causal control:** In [decode_and_patch.png](../figures/decode_and_patch.png), `Name direction · same pixels` reads `~100%` at B31 (Panel A), yet direct patching on `Word report B31` averages `~0` causal log-odds shift (Panel C), and all Rank-2 weight tests (`Turn23` `100`, `Pi` `104`, `Sidecar` `103`, `Zero` `103`) score below `Base` (`109`, Panel D).
- **Unsigned/norm-matched lift vs genuine turn-sign computation:** In [query_mode.png](../figures/query_mode.png), doubling signed signal only raises readout accuracy by `+1/32` turn (`29 -> 30`) and **9 of 32 norm-matched random controls** tie or beat the active edit on individual turns. In [read_strength.png](../figures/read_strength.png), swapping a word-report query with the **wrong turn sign** (`Other sign` `3.07`) lifts B31 signal almost as much as the right-sign `Query` (`3.26`).
- **Head-level contradictions and internal suppression:**
  - In [causal_routing.png](../figures/causal_routing.png), `B31 H14` puts heaviest raw attention on the *wrong* output card during CW/CCW turns, and live patching `31/10+11` drives target log odds to `-0.43` (`All four at 31` net `-0.10`).
  - In [propagation.png](../figures/propagation.png) and [mediation.png](../figures/mediation.png), `31 H5` shows near-zero local propagation (`~0.04` cosine) and near-zero single-site swap effect (`+0.01`/`0.00`), while `Matched sham` produces strong negative Block 35 alignment (`-0.31` to `-0.42` in [coordinates.png](../figures/coordinates.png), [propagation.png](../figures/propagation.png)).
  - In [readback.png](../figures/readback.png) and [suppression.png](../figures/suppression.png), B35 H5 anti-attends to the matching number card (`-0.33`/`-0.37`, opposite to H12 `+1.68`), and its small location+number query terms (`7.5%` of motion) cancel `-0.283` of `Bearing`'s `+0.680` same-layout gain (`Q-only` `+0.53` vs `Edit` `+0.17` in [rebind.png](../figures/rebind.png)).
- **Failure of mechanistic signals outside numbered arrows / `Beacon`:** Across [bearing_search.png](../figures/bearing_search.png), [factor_link.png](../figures/factor_link.png), [frames.png](../figures/frames.png), [headingcheck.png](../figures/headingcheck.png), [native_readouts.png](../figures/native_readouts.png), [output_field.png](../figures/output_field.png), [parallel_heads.png](../figures/parallel_heads.png), [relay_head.png](../figures/relay_head.png), and [source_structure.png](../figures/source_structure.png), bearing/turn readouts and B23 product coding break down on `Comet`, `Tile`, `Tile pair`, `Marked spoke`, `Fan`, `Taper`, and `Other symbols` (and drop >70% on identical images when switching `Words -> Numbers` in [parallel_heads.png](../figures/parallel_heads.png)).
- **Metric artifacts:** Positive "Target vs opposite" log-odds values occur on wrong orthogonal/unturned responses ([paired_replicate.png](../figures/paired_replicate.png), [paired_transfer.png](../figures/paired_transfer.png)); `Sham`'s `22.7`/`23.3` median drawing error in [other_transfer.png](../figures/other_transfer.png) reflects conditioning on `1/16` valid path; and passive out-of-style readouts in [direct_sites.png](../figures/direct_sites.png) decode `Target direction` at `Final` on 5/12 model error turns.

### Unresolved Questions
1. **Why `Converted` and `Zero` match identically across every accuracy, drawing, and desktop panel** while differing by `2.0 ms` in median latency ([preservation.png](../figures/preservation.png)), and why `Disconnected` diverges from `Converted`/`Zero` on desktop and drawing tasks yet nearly matches on `Primary`/`Replication`.
2. **Why pre-image text activations differ by up to `57%` RMS** across inputs with identical pre-image token IDs and positions when only the later image changes ([prefix.png](../figures/prefix.png)), given causal-mask replay error is only `1.0%–1.5%`.
3. **How multi-site interactions bridge the single-site swap gap** in [mediation.png](../figures/mediation.png) (`Insert` `16–18/32` vs `On` `22/32`) and cause joint edits (`Only 23` `+10`, `Only 31` `+5`, `Both` `+9`) to cancel completely on `pairs` (`+3/+3 -> 0`) in [composition.png](../figures/composition.png).
4. **What distinguishes `Dial`/`Pencil`/`Craft`/`Beacon` from `Map`/`Path`/`Post`/`Walls`/`Comet`/`Tile pair`**, where baselines copy the source (`Map`/`Post`/`Walls`), collapse to uniform chance (`Path` `25/25/25/25`), or lose source-direction contrast to `Mean offset` ([source_structure.png](../figures/source_structure.png), [turn_errors.png](../figures/turn_errors.png)).
5. **How much of `Edited`'s desktop and coding loss comes from the edit vs the `Pi`/conversion baseline**, since `Base -> Converted` already drops `Code tests` (`6 -> 3/16` -> `Edited 2/16`) and `Desktop Goal on disk` (`23 -> 16/24` -> `Edited 14/24`) in [preservation.png](../figures/preservation.png).
6. **Whether any mechanistic variable measured on the 4 discovery layouts predicts out-of-sample accuracy** on `Replication`, `New bindings`, or `Binding replication`, as current mechanistic dissections ([arrival.png](../figures/arrival.png), [choice.png](../figures/choice.png), [mediation.png](../figures/mediation.png), [rebind.png](../figures/rebind.png), [suppression.png](../figures/suppression.png)) reuse the 4 discovery layouts and [development_comparison.png](../figures/development_comparison.png) notes unadjusted selection intervals.
