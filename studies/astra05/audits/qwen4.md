# Astra05 · Qwen4 Pi visual audit

Each original figure was inspected in a separate request. The model summarized its own notes in a final text-only request. The observations below are model readings and may contain errors.

**Strongest spatial patterns**
- bearing_search.png: B31/H5 = 254/256, darkest teal, vs 70 and 57 in card panels.
- positions.png: Up column darkest (51; 50) vs Down lightest (12–22).
- propagation.png: Active edit ≈ +0.63 vs Matched sham ≈ −0.15 — sign reversal.
- paired_replicate.png: Edited −1.40 (CW) vs +8.63 (CCW).
- windows.png: W2 VRAM flat ~32 GiB to ~42 min then zero; W1 spans ~73 min.
- desktop.png: "Complete" only in Wires block; none in Shelf.

**Counterexamples**
- initial_comparison.png: longest left bar (Edited 260/512) but Sham +4.9 exceeds Edited ~+4.3.
- native_readouts.png: Beacon Native 42/48 > Actual 40/48, sole inversion.
- multiplication.png: Comet Block 31 ≈ −0.07, only negative.
- direct_sites.png: row 04 H12/Attn "up" breaks teal "left".
- paired_novelbind.png / paired_repeatbind.png: single-cell exceptions (A ✓; "0 ✗").
- desktop.png: legend's orange "Premature done" has no visible cell.

**Cross-panel comparisons invalid**
Different denominators (family_transfer.png 128/96/64; headingcheck.png 128 vs 256), different axes (forecast.png 0–32 vs 0–24; paired_transfer.png −3–3 vs 0–6), different color ranges (attention.png ±1.045 vs ±0.037).

**Cannot establish**
No colorbar in arrival.png, coordinates.png, factor_link.png, rebind.png, rolecheck.png, initial_family.png — shade mapping inferred. No error bars (causal_routing.png) or significance markers (output_field.png). Inverted axes (multiplication.png, relay_head.png) decouple height from sign. Printed claims unverifiable: coupling.png r +0.78; suppression.png 0.283/0.680/7.5%; desktop_case_1.png red captions; pixels.png "contest · 1" vs glyph matching 0; transfer_inputs.png arrow→"3" vs caption "1"; replication_examples.png "Pi 1/Edited 1" vs marker near node 2. Causality disclaimed (arrival.png, output_field.png, prefix.png).

## Image ledger

### [arrival.png](../figures/arrival.png)

Observation: In the "Wide product at 23" row, the Pre-MLP cell reads +0.81, the table's darkest blue, exceeding its Final state +0.77. Limitation: No colorbar/legend is printed, so hue-to-value mapping is inferred; also the footnote warns alignment indicates information, not causal control, so high cosine values shouldn't be read as causal effects.

### [attention.png](../figures/attention.png)

Observation: In the top "By factor" panel (B31), the Values row has the longest bars (≈3.5–3.9), while in the bottom panel (B35) the Query row's teal bar is longest (≈0.11). Limitation: the two heatmaps use different symmetric-log color ranges (±1.045 vs ±0.037), so matching colors across rows do not indicate equal magnitudes, and individual small cells are hard to read precisely.

### [bearing_search.png](../figures/bearing_search.png)

Observation: In the bottom "Direct reports" heatmap the gold-boxed cell B31/H5 reads 254 (of 256), the darkest teal and highest value, compared with 70 and 57 in the two card panels. Limitation: the header claims "actual model 244," so the boxed 254 exceeds that baseline; moreover many cells sit at chance (32/128, 64/256), so the highlight may overstate a single-head effect rather than a robust transfer.

### [calibration.png](../figures/calibration.png)

Observation: In the Fan panel the four sub-icons are labeled 0, 3, 2, 1 (non-sequential), while the Taper panel's are ordered 0, 1, 2, 3. Limitation: the Fan ordering may just illustrate rotations rather than a sequence, and the small sub-icons (e.g., Fan "2") are hard to parse precisely, so their exact orientation is uncertain.

### [causal_routing.png](../figures/causal_routing.png)

Observation: In the bottom-left grouped bar chart, the purple "Same-layout query" bar for 31/14 is tallest (~0.48), while its red "Reversed" bar is negative (~-0.17). Limitation: No error bars are shown, so differences may not be significant; additionally the faint colored patches overlaid on the top-row cards are partly illegible, limiting precise reading of attention locations.

### [choice.png](../figures/choice.png)

Observation: In the right panel, rows like "Native 23" and "Wide 23" show long teal bars extending to roughly +0.7 paired with orange bars near −0.45, indicating opposite-signed cosine contributions. Limitation: the right panel carries no legend for the teal/orange bars, so mapping them to Head 12/Head 5 is inferred from the left legend; exact magnitudes are read off axis ticks rather than printed, so they are approximate.

### [composition.png](../figures/composition.png)

Observation: In the right heatmap, the "tile / Both" cell shows +4 (darkest blue), the largest value among the five layout rows, while "tilepair / Only 23" shows −1 (orange), the only negative. Limitation: In the left scatter, points overlap densely near the origin, so individual coordinates and the circled "different top choice" markers cannot be read precisely; the dashed diagonal's fit is interpretive, not measured.

### [conditional_spill.png](../figures/conditional_spill.png)

Observation: In the left "Final prefill position" panel, the tan "Guard text only" row sits far left (dot ≈3×10⁻³, cross ≈2×10⁻²), well below the teal/blue Fit and Discovery rows clustered near 10⁰–10¹. Limitation: the logarithmic axis lacks fine tick labels, so exact values are unreadable; moreover the caption states Guard rows are fitting anchors separate from the scored suite, so comparing them directly to Fit rows could mislead.

### [coordinates.png](../figures/coordinates.png)

Observation: Under "Read the arrow," the Digit column is darkest blue for 35 H5 (+0.93), 35 heads (+0.92), and 35 output (+0.89), while "Sham effect" Digit for 35 H5 is the most saturated red (−0.42). Limitation: no color-scale legend is printed, and the caption's claim that each contrast flips sign with command and source cannot be verified, since only one signed value per cell is shown.

### [coupling.png](../figures/coupling.png)

Observation: In the B31 "command-sensitive part" panel, teal (Beacon) points rise steadily, reaching log-odds ≈1.5 near measured product ≈1.4, indicating a positive association. Limitation: this trend is driven largely by one category, and the printed r +0.78 is a claim I cannot verify from the points alone; correlation here does not prove components predict the shift. No region is illegible.

### [decode_and_patch.png](../figures/decode_and_patch.png)

In panel D, the gold "Sham" bar (98) is visibly shorter than the teal "Base" bar (109), while "Sidecar" and "Zero" bars look equal length (both 103). Limitation: judging small numeric gaps (e.g., 103 vs 104) by bar length alone is imprecise, so equal-looking bars could mislead; the printed numbers, not bar length, are authoritative. All labels here are legible.

### [desktop.png](../figures/desktop.png)

Observation: Dark-green “Complete” cells appear only in the right (Wires) block—e.g., Pi at columns 4, 6, 13 and Converted/Zero at 4, 6, 10, 13—while the left (Shelf) block contains none. Limitation: The legend defines an orange “Premature done” category, yet no orange cell is visible, so that condition is unrepresented; additionally, column IDs are non-sequential, risking misread ordering.

### [desktop_case_1.png](../figures/desktop_case_1.png)

Observation: In the top "Pi complete" row, panel 3 highlights both "Elm" (Source) and "Pond" (Destination) in green and circles the Connect button, captioned click(858, 916); panel 4 then reads "Saved successfully." Limitation: The six bottom "Edited incomplete" panels look visually identical (no highlights), so their red captions ("Invalid syntax," "Length limit") are printed claims not evidenced by the images. Tiny status text (e.g., "No changes saved") is partly illegible.

### [desktop_case_2.png](../figures/desktop_case_2.png)

Observation: In the bottom row, panel 5 highlights the "Tide" button green with status "Unsaved changes" and a red ring over "Save selection"; panel 6 keeps "Tide" green but reads "Saved successfully". Limitation: the red circular rings (top row 6, bottom rows 4–5) are annotation overlays, not part of the interface, so treating them as error or selection states would be a misreading.

### [desktop_states.png](../figures/desktop_states.png)

Observation: In the right panel, the sixth bar (Sham by row order) shows 30 Invalid plus a small blue segment totaling 31, with no green “Done” segment, matching the left table’s Sham Complete=0. Limitation: The right panel’s bars carry no row labels, so aligning them to left-panel conditions (Base, Pi, …) is an inference from order, not printed; tiny unlabeled blue slivers (e.g., Converted, Zero) are illegible.

### [development.png](../figures/development.png)

Observation: In each column the red dot's position matches the blue arrow's direction above it (col 1 right→dot right; col 2 down→dot bottom; col 3 left→dot left; col 4 up→dot top). Limitation: The bottom-row option labels read 0, 2, 1, 3, a non-sequential order easily misread as a left-to-right sequence; also the teal arrows differ in color from the blue, so treating them as encoding the same mapping is an interpretation, not a printed claim. All text is legible.

### [development_comparison.png](../figures/development_comparison.png)

Observation: In the right panel ("Edit vs matched sham"), lens35 and signed31 show red intervals centered below zero, contrasting with the teal positive intervals of most other programs. Limitation: The caption states intervals are descriptive and do not account for choosing the largest estimate, so reading the top rows (e.g., multiply23) as genuinely superior is a plausible misreading.

### [direct_errors.png](../figures/direct_errors.png)

Observation: Among the Stripe panels, the red marker sits at the bottom in 08, 09, 11 and 12, but on the right edge in panel 10 (Stripe 05 / CW). Limitation: The marker's position is only a visual cue; the figure never explicitly maps bar location to the printed compass letters, so reading "right" as "E" is an interpretation, not a stated rule.

### [direct_sites.png](../figures/direct_sites.png)

Observation: In row 04 (Hole 06 CCW), the Block 35 "H12" and "Attn." cells are red "up", breaking the otherwise teal "left" pattern across that row.

Limitation: Heatmap cells display only categorical letters (N/S/E/W/up/left), not numbers, so the footnote's "rounding residual" is not visible; the right-hand bar values must be estimated from the axis, not read exactly.

### [drawing_other.png](../figures/drawing_other.png)

Observation: In row 12 (Mirror), the Base, Pi, Converted, Zero, Sham and Edited panels each report "3 of 3" correct bearings with low errors (22–35), unlike Disconnected's "0 of 3". Limitation: the pale dashed goal lines are easily mistaken for solid solution segments, so apparent overlap may be overstated; "Invalid"/"stop" cells lack numeric errors and could be misread as perfect matches.

### [drawing_quarters.png](../figures/drawing_quarters.png)

Observation: In row 04 CCW, the "Converted" and "Zero" panels both read "69 / 3 of 3"—the grid's lowest error with all quarter-turns correct—whereas "Base" reads "Invalid". Limitation: the solid purple path in those panels is a small U-shape that does not obviously overlay the dashed goal, so the low numeric error could be misread as a visual match.

### [factor_link.png](../figures/factor_link.png)

Observation: In the left heatmap, the “Tile pair” row shows the smallest fractions (e.g., 4/32 under Target, 5/32 under Source), rendered in the palest green. Limitation: No colorbar or legend defines the blue–green scale, so equating darker blue with higher counts is an interpretation, not a printed claim; the bold versus regular numerals are likewise unexplained.

### [family_examples.png](../figures/family_examples.png)

Observation: In the "Spoke · fit" panel the target shows a vertical blue rod with a red dot at the bottom; option 3 reproduces this orientation. Limitation: the caption beneath reads "Target 2 Output 0", conflicting with the visually matching option 3, so the printed output label may not correspond to the matching tile or could be misread.

### [family_transfer.png](../figures/family_transfer.png)

Observation: In the Primary panel, the Pencil column is darkest (Edited 118, Pi 116) while Map is palest (5–11), a strong within-panel contrast. Limitation: each panel uses a different denominator (128, 96, 64), so identical-looking shades across panels do not represent equal proportions; comparing colors across panels would be a misreading. No region is illegible.

### [forecast.png](../figures/forecast.png)

Observation: In the Dial panel the shaded "Down" group shows Edited=25, far above its Pi/Converted/Sham bars (12/13/11), unlike the uniform "Up" group (31 each). Limitation: the left panels use a 0–32 axis while the right panels use 0–24, so bar heights across panels are not directly comparable; the shading's meaning ("fixed before replication") is a printed legend claim, not independently verifiable from the bars.

### [frames.png](../figures/frames.png)

Observation: In the middle panel, the B35 H12 "Arrows" row shows the largest labeled pooled-cosine contribution (0.350), dominated by the orange "Number" segment. Limitation: segment widths are only approximate; printed totals give no per-role values, and the footnote warns much signed signal lies outside this subspace, so a large bar should not be read as a full explanation.

### [frozen_examples.png](../figures/frozen_examples.png)

Observation: In the bottom-left "Repeat / tracking" panel, frame 4 is a solid gray square marked "?", hiding the four disks and green spoke. Limitation: the tiny green spoke angles in frames 1–3 are too fine to measure, so the printed "constant 45 degrees" claim cannot be visually verified and the rotation direction could be misread.

### [headingcheck.png](../figures/headingcheck.png)

Observation: In the left “Numbered arrows” panel, the brown “Quartet mean” bar (118/128) has the longest dark fill, reaching roughly 92%, exceeding “Raw” (113/128). Limitation: The two panels use different denominators (128 vs 256), so comparing bar lengths across panels is misleading; additionally, the orange diamond markers are unlabeled, so their “both signs correct” values are only approximate.

### [independent.png](../figures/independent.png)

Observation: In the Replication panel's right forest plot, the Base row's interval is colored red/orange and lies entirely left of zero (−3.4), while all other rows are dark blue. Limitation: no legend explains the red color, so reading it as "significant" is interpretation, not a printed claim. Separately, the dotted line marks +5, yet Primary's Sham point (+4.9) sits just left of it, easy to misread as exceeding +5. All text is legible.

### [initial_comparison.png](../figures/initial_comparison.png)

Observation: In the top-left "Primary" panel, the teal Edited bar is the only one surpassing 50% (260/512, 50.8%), visibly longer than Base/Pi (238/512). Limitation: the longest left bar does not imply the largest paired gain—top-right shows Sham at +4.9 points exceeds Edited's ~+4.3, and all top-right intervals fall left of the +5 dotted line, so reading "Edited best" across both panels would be a misreading.

### [initial_family.png](../figures/initial_family.png)

Observation: In the left "Primary" heatmap, the Pencil column is darkest (Edited 118, Pi 116) while the Map column is palest (Pi 5), visually indicating Pencil pictures most often support a correct turn. Limitation: No color-scale legend is printed, so the shade-to-count mapping is inferred rather than given; the bold "Edited" row labels could be misread as a statistical significance marker rather than mere emphasis.

### [interaction.png](../figures/interaction.png)

Observation: In the right panel, the Primary row's green Interaction segment is labeled 12% inside the bar, while the Replication and Binding replication rows place their small green labels (6%, 7%) above the bar rather than within the segment.

Limitation: The Primary row's printed shares sum to 101% (45+14+30+12), a rounding artifact, so the segments are not exactly proportional; the 6%/7% above-bar labels could also be misread as separate totals. Left/middle panels give no printed values, only dot positions.

### [mediation.png](../figures/mediation.png)

Observation: In the B23 combined MLP row, the orange removal-effect bar (~1.2) is longer than the teal insertion bar (~1.0), and two isolated dots sit near 1.75–1.85, right of the dashed "Full edit" line. Limitation: those far-right dots carry no label, so assigning them to B23 is interpretation; without fine gridlines the exact bar lengths remain uncertain. No region is illegible.

### [multiplication.png](../figures/multiplication.png)

Observation: In the "Transfer" panel, Comet's Block 31 (purple) bar extends left of zero (negative, ≈ −0.07), unlike every other row. Limitation: the scatter panels' vertical axis is inverted ("down positive"), so a dot's visual height does not match its numeric sign; additionally, dense overlapping dots in the Pairs and Comet panels are illegible individually.

### [native_readouts.png](../figures/native_readouts.png)

Observation: In Block 31, Beacon's Native readout bar (42/48, teal) is longer than its Actual answer bar (40/48, navy), the only case where readout exceeds actual. Limitation: The right-panel shaded band is captioned as 95% shuffled counts at penalty 0.1 yet spans all penalties, so readers may misread it as a per-point confidence interval.

### [other_transfer.png](../figures/other_transfer.png)

Observation: In the right table, the Sham row's Bearings cell shows 3/3 with the darkest blue fill, while its Valid cell is 1/16 with the palest fill. Limitation: shading appears per-column, so dark blue does not uniformly mean "better"; the caption notes lower is better for Position/Shape, so a dark cell there could indicate worse error, risking misreading.

### [output_field.png](../figures/output_field.png)

Observation: In the Arrow-cards heatmap, "bearing" rows peak in Goal columns (e.g., +0.512, +0.454, dark teal), whereas "number" rows peak in Output columns (e.g., +0.304, +0.297). Limitation: The caption explicitly disclaims causal or single-request claims, so these partial cosines cannot be read as the hidden change "tracking" a turn; dark shading may also be misread as statistical significance, though no significance markers appear.

### [pair_decomposition.png](../figures/pair_decomposition.png)

Observation: In the left panel, "Path" places the Weaker-sign point near −0.8 with a long interval, while its Absolute-bias point sits near +0.9, illustrating opposite bearings; correspondingly the right-panel Path bar shows no teal "Both right" segment.

Limitation: Right-panel segments carry no numeric labels, so proportions are only approximate, and the title's causal claim is an interpretation not directly verifiable from the marks.

### [paired_novelbind.png](../figures/paired_novelbind.png)

Observation: In the top "chain 06" table, the Edited row is the only one with a check under CCW (A ✓); every other row shows C × there. Limitation: the two log-odds bar charts use different x-axis ranges (top −0.5 to 1.0; bottom −1.0 to 1.5), so bar lengths are not directly comparable across panels, risking misreading of effect sizes.

### [paired_repeatbind.png](../figures/paired_repeatbind.png)

Observation: In the lower "Pair lost · runner 02" table, the Edited row's CCW cell reads "0 ✗" in red—the only failure in that table—while every other cell shows a green check.

Limitation: The two log-odds charts use different horizontal scales (top ≈ −0.5–1.5; bottom ≈ −2–2), so comparing bar lengths across the two rows would be misleading. No region is illegible.

### [paired_replicate.png](../figures/paired_replicate.png)

Observation: In the bottom-right "Target vs opposite" chart, the Edited row's teal (Clockwise) bar points left at −1.40, while its purple (Counterclockwise) bar extends far right to +8.63—a sign reversal absent in other rows. Limitation: The two charts use different x-axis ranges (top −1–4, bottom −4–10), so bar lengths cannot be compared across panels; the plane icons' orientations (down vs left) could also be misread as indicating rotation rather than required direction.

### [paired_transfer.png](../figures/paired_transfer.png)

Observation: In the dial 01 table, "Edited" is the only condition with all three green checkmarks (Read 3✓, CW 2✓, CCW 1✓), matching its positive log-odds bars (+0.29, +0.52).

Limitation: The two log-odds charts use different horizontal scales (top −3 to 3; bottom 0 to 6), so comparing bar lengths across rows would mislead. All text is legible; no illegible region noted.

### [parallel_heads.png](../figures/parallel_heads.png)

Observation: In the middle panel, the "Words" bar (5.19) and "Numbers" bar (1.52) equal the two highlighted values in the right panel, which drops from 5.19 (Words) to 1.52 (Numbers). Limitation: The right panel's caption reads "Four layouts and their mean," yet only two x-positions (Words, Numbers) are plotted, so the individual layouts are not visible and a reader could misread these two points as the entire dataset.

### [partition.png](../figures/partition.png)

Observation: In the left panel, the "Shared" row's light-blue "Binding replication" bar (~50%) is the longest, exceeding its orange (~44%) and teal (~37%) bars. Limitation: The right panel displays only Primary and Replication dots, so the left panel's "New bindings" and "Binding replication" categories lack counterparts there, inviting a false cross-panel comparison; the "restricted argmax" note is also unexplained.

### [physical_calibration.png](../figures/physical_calibration.png)

Observation: in the right panel (“Both commands”), the Orbits and Dials→orbits rows show teal bars extending left of zero and diamond markers near −7, whereas the left panel places those diamonds at positive ~12. Limitation: the mid-figure diamonds sit between the two axes, so they could be misread as left-panel values; no printed numeric labels confirm exact magnitudes.

### [pixels.png](../figures/pixels.png)

Observation: In the Gate·CCW panel the rendered glyph is a right-side vertical bar with top/bottom arms opening leftward, visually matching option "0", yet the printed caption reads "closest contest · 1". Limitation: this mismatch means either the answer key or my orientation reading is wrong; the small option digits and gap values (0.125, 0.170) are legible, but their correctness is interpretive, not directly verifiable from pixels.

### [positions.png](../figures/positions.png)

Observation: In the top-left Dial "Predicted locations" heatmap, the Up column is consistently darkest (e.g., Disconnected 51; Pi/Converted/Zero 50) while Down is lightest (12–22), indicating Up is the most frequent predicted position.

Limitation: The Invalid column reads 0 for every Dial row, so its near-white shading is uninformative; reading intensity there as meaningful would be a misreading. The bold "Edited" values suggest emphasis not quantified by the color scale.

### [prefix.png](../figures/prefix.png)

Observation: In the right panel, orange "Include future" markers cluster near the top (above 10¹) while teal "Causal mask" markers sit near 10⁰ across B23, B31, B35, showing a clear vertical separation.

Limitation: The logarithmic y-axis lacks intermediate tick labels, so exact values are illegible; the caption also warns the measurements do not establish why, so any causal interpretation would be unsupported.

### [preservation.png](../figures/preservation.png)

Observation: In the Desktop panel, the Base row's "Goal on disk" cell (23/24) is the darkest blue, whereas the Edited row shows 0/24 for both Done and Complete. Limitation: cell colors mix different denominators (e.g., 76/142 vs 23/24), so shading intensity cannot be read as a single comparable proportion; a darker cell does not necessarily mean a higher success rate.

### [propagation.png](../figures/propagation.png)

Observation: In the top panel, the "0-3 logits" group shows the tallest teal "Active edit" bar (≈0.63) paired with a negative brown "Matched sham" bar (≈−0.15), a clear sign reversal. Limitation: The title mentions "numbered arrows," yet no arrows are visible, and the caption's "disconnected bank" is undefined, leaving the plotted quantities' meaning ambiguous.

### [query_check.png](../figures/query_check.png)

Observation: In the right "Borrowed queries" panel, the Fan and Taper rows show markedly longer connector lines (Sham near 0.3 to Active near 2.2–2.5) than the tightly clustered upper rows, and both lie within a light shaded band. Limitation: The band's meaning is supplied only by the caption ("marks numbered tasks"); visually it is ambiguous, and the small markers make exact values illegible, so treating Fan/Taper as the numbered tasks relies on printed text rather than the plot itself.

### [query_mode.png](../figures/query_mode.png)

Observation: In the right "Readout accuracy" panel, the teal Active bar is tallest in both groups, labeled 30 (Turns/32) and 15 (Pairs/16). Limitation: the vertical axis is in percent while only integer counts are printed, so bar heights must be inferred; the red Reverse bar (count 4) is too short to read its percentage precisely. The middle scatter's gray control points overlap and are illegible individually.

### [read_strength.png](../figures/read_strength.png)

Observation: In the right panel ("Word gain at block 35"), each stacked bar is dominated by the light‑blue "Unresolved" segment, with only thin orange "Gate" and small blue "Query" portions; the Mean total is 0.71. Limitation: Only total values are printed per bar, so the individual Gate/Query/Unresolved contributions cannot be read precisely, risking misattribution of the gain to the wrong component.

### [readback.png](../figures/readback.png)

Observation: In the top-left panel, Bearing and Location bars extend right of zero (teal ≈ +0.45, orange ≈ +0.4 log mass), whereas Number bars extend left (≈ −0.3 to −0.4). Limitation: bars carry no printed values, so magnitudes are inferred only from axis ticks; in the top-right panel the highlighted H5/H12 markers' exact x-positions are illegible, and the footnote's "no responses changed" is a printed claim, not visible evidence.

### [rebind.png](../figures/rebind.png)

Observation: In the "Gain for the new bearing code" heatmap, the orange-outlined diagonal cells (0.24, 0.20, 0.08, 0.14) are the lightest, lowest values, while off-diagonal cells such as 1.03 are darkest. Limitation: no colorbar or legend is printed, so the shade-to-gain mapping is inferred; a viewer could misread the orange borders as marking high gain rather than the original (low) pairings.

### [relay_head.png](../figures/relay_head.png)

Observation: In the bottom-left horizontal bars, "Direction on same image" shows both "Correct side" and "Correct bearing" near 100%, the longest pair. Limitation: the top scatter panels use inverted y-axes (down positive per legend), so a point high on screen is a negative value; this is easy to misread as a positive bearing. The right scatter's small labels (11/64 vs 36/64) remain legible.

### [replication_examples.png](../figures/replication_examples.png)

Observation: In the "Orbit · clockwise" panel, four numbered nodes (0 top, 1 right, 2 bottom, 3 left) surround a dark center dot, with a single red dot placed below center toward node 2. Limitation: the caption states "Pi 1 / Edited 1," yet the red marker lies near node 2, so the claimed clockwise orientation cannot be confirmed from the visible marker alone.

### [replication_inputs.png](../figures/replication_inputs.png)

Observation: In the "Post · clockwise" panel, two outlined circles labeled B (left) and A (right) sit on an otherwise blank field, with no arrow or marker. Limitation: the caption "Correct response N" is a printed claim; nothing visible in that panel indicates a direction, so the intended transformation could plausibly be misread.

### [resident.png](../figures/resident.png)

Observation: In the right heatmap ("Choose numbered arrow", 19/32), the Down row contains dark-red cells marked × (first two Clockwise columns), whereas the left heatmap's Down row is uniformly blue with ✓. Limitation: per-cell log-odds values are not printed—only color and ✓/×—and ✓/× may denote sign rather than correctness, so reading them as accuracy is a plausible misreading.

### [rolecheck.png](../figures/rolecheck.png)

Observation: In the right-hand bar chart, the orange B35 H5 bar for "Emitted number" (108/180) extends farther right than the teal B31 H5 bar (104/180), both past a dashed line near 25%. Limitation: the heatmap shows no color-scale legend, so mapping darker red to more negative cosine is interpretation, not a printed claim; the dashed reference line is also unlabeled. All numeric cells are legible.

### [source_structure.png](../figures/source_structure.png)

Observation: In panel B23, the Tile bar is almost entirely gray "Mean offset" labeled 96, with only thin teal, orange, and purple slivers near 100. Limitation: those slivers carry no printed numbers, so their exact shares are illegible. A plausible misreading is treating the right-hand scatter's multiple markers per row (circle, triangle, square, ×) as a single source-classification value, when each marker denotes a different alignment condition.

### [suppression.png](../figures/suppression.png)

Observation: In the right panel, the Bearing row's teal "Edited" bar is the longest positive contribution (≈+0.68), while the Card location and Printed number bars extend left of zero (negative). Limitation: the caption's exact figures (0.283, 0.680, 7.5%) are printed claims, not readable from the axis ticks, and the small orange sham bars near zero cannot be measured precisely.

### [symbol_changes.png](../figures/symbol_changes.png)

Observation: In the left matrix, the cell at converted answer 3 / edited answer 2 is the darkest blue with value 19, the largest count, while diagonal cells show em-dashes (no change). Limitation: the right panel's diverging red/blue scale and signed entries (e.g., −2 vs +2) could be misread as frequencies rather than net correctness, and the title's "each number is correct 84 times" claim is not visually verifiable from the cells.

### [transfer_examples.png](../figures/transfer_examples.png)

Observation: In the Path panel, a blue right‑angle polyline links a red dot (lower‑left) to a green dot (upper‑right). Limitation: the printed "clockwise" label and captions (e.g., "Goal north") are claims not confirmed by the geometry—the red dot sits at lower‑left, not north—so the rotation mapping is a plausible misreading. The small option thumbnails in Chain and Flag are partly illegible.

### [transfer_inputs.png](../figures/transfer_inputs.png)

Observation: In the "Dial · clockwise" panel a solid blue arrow points horizontally right toward the node labeled "3", while the caption below reads "Correct response 1". Limitation: The arrow's orientation need not encode the answer; assuming it indicates the correct label (3) would be a misreading, since the printed answer is 1 (the bottom node).

### [turn_errors.png](../figures/turn_errors.png)

Observation: In the Primary panel, the four “Path” rows each divide into four near-equal segments (Path/Pi: 26, 24, 25, 25), whereas “Map” rows are dominated by a single blue-gray “Copied source” segment (Map/Sham = 89). Limitation: thin purple “Invalid” slivers (e.g., Orbit/Edited, Replication) carry no printed numbers, so their magnitude is only estimable; reading them as zero would be a misreading.

### [turn_maps.png](../figures/turn_maps.png)

Observation: In the Primary family, the Path column is entirely purple ("Constant") across all four rows, whereas Dial and Pencil contain green ("Correct rotation") squares. Limitation: the right-hand totals (e.g., 11/64) aggregate the whole family, so they cannot be read as a per-heading count for Path; additionally, purple "Constant" and pale "Partial" squares are small and easy to misread.

### [valuepool.png](../figures/valuepool.png)

Observation: In the right "digit" panel, the brown rows "Keep values adaptive", "Average image values", "Average both values", and "Exchange both values" all show bar value 14, while their diamonds sit near 0–2. Limitation: diamonds lack numeric labels, so exact both-correct fractions are illegible; a reader could mistakenly equate bar length with diamond position.

### [windows.png](../figures/windows.png)

Observation: In W2 the teal VRAM trace holds near 32 GiB until ~42 min, then drops to zero, leaving the right half of the panel empty, whereas W1's trace persists across the full ~73-min axis. Limitation: the dark-blue "logged job active" ticks are very short and could be mistaken for axis marks; the printed call counts (e.g., 20,358) are textual claims, not visually verifiable from the plot.
