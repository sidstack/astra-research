# Astra05 · Can a programmed rotation survive the trip to an answer?

[Study overview](README.md) · Public results edition. References to internal runs, tools and source files describe the original study. This edition omits private data and operational material.

**Independent Qwen4 weight study · 17 December 2026**
[Visual brief](BRIEF.pdf) · [All scores and intervals](RESULTS.md) · [Query follow-up](DIRECTION.md)

[1 Question](#s1) · [2 Weight construction](#s2) · [3 All programs](#s3) · [4 Transfer](#s4) · [5 Bias controls](#s5) · [6 Mechanism](#s6) · [7 Preservation](#s7) · [8 Audit](#s8) · [9 Next experiments](#s9)

## Verdict

**Keep production Pi. Retain the derivative for research.** I programmed a signed multiplication into four existing shared-expert channels of Qwen4. It fired with very high fidelity and changed decisions in the intended direction on a subset of new tasks. The gain was too small for the precommitted threshold, failed to generalize to a fresh set of families, and came with regressions on coding contracts and desktop completion.

The most important result is a separation between calculating a rotation and using it. On familiar arrows, an internal vector can indicate the correct turned direction on trials where the model selects the wrong number. The weight intervention improves some of those decisions. On unfamiliar symbols, even the input to the multiplication is often wrong. In replication the edit also pushes the model toward giving one answer under either turn command. That preference can overwhelm an improved response to the instruction.

| Prespecified decision | Evidence | Result |
| --- | --- | --- |
| At least five percentage points over every primary reference | 260/512 against 238 Base, 238 Pi, 240 converted, 240 zero and 235 sham. Gains range from 3.91 to 4.88 points. | Fail |
| Positive lower bounds, gains in three families, more pictures solved both ways | All required lower bounds above zero. Three of four families improve vs conversion. Both turns correct on 95/256 vs 82. | Pass on primary |
| Evidence beyond a fixed answer bias | Eleven newly successful pairs vs conversion could not both have been fixed by constant answer offsets. Place preferences explain some of the largest aggregate gain. | Narrow evidence |
| Independent robustness | 179/384 against 192 Base, 185 Pi, 184 converted and 182 sham. Both turns correct on 54/192 vs 66 converted. | Fail |
| Preserve other capabilities | 63/96 guard successes vs 67 Pi and 66 converted. Zero of 24 completed desktop tasks vs two Pi and four converted. | Fail |
| Inference cost | Median +2.33% and empirical p95 +1.60% against conversion, measured after warmup. | Pass |

The decision was made on the original protocol and single frozen lead. There was no attempt to replace the candidate after seeing its independent performance. This is a negative result for promotion and a positive demonstration of a programmable, causally effective local operation. The strongest verified change was local. To pass the size requirement the edited model needed at least 266 correct on the primary panel, six more than it achieved. Even that would have left the independent replication and preservation failures.

![Primary, replication and binding comparisons with uncertainty](figures/independent.png)

<a id="s1"></a>

## 1 · What was tested

### Why use rotated choices?

Turning by 90 degrees has a simple exact algebra. The same picture can prompt two opposite commands. Asking both lets us detect a preferred answer that merely happens to be right on one trial. A second intervention on the task is to permute the locations and identities of the response cards. A transformed orientation can then be correct internally even while the model chooses the wrong card. Finally, asking for the unturned object tests recognition under the same visual convention.

I treated earlier Astra findings as development evidence. I checked the original turn table and signed-gate plot with their numerical files and hashes. The latter suggested opposing effects of axis and polarity at one head on just two layouts. It did not settle whether a rotation was missing, whether it was expressed in a usable frame, or where to write. The new working hypotheses and chronological decisions distinguish those alternatives.

On fresh resident Pi, naming the turned direction of an arrow or the relative location of a red marker gave 64/64. Choosing a number for a rotated arrow on a display with four cards gave 19/32. The required **axis** was correct on 32/32, and the model could match the unturned arrow on 16/16. The harder task also changes the pixels. So I reused exactly those 16 choice images and requested directions directly, strictly as a diagnostic. The result was 31/32, with 15/16 correct under both commands versus 7/16 for the numbered response. All four downward-clockwise choices were wrong across different mappings. Wording and answer format differ in this diagnostic. The experiment identifies a behavioral dissociation.

![The same pixels support accurate direction reports and poorer choices](figures/resident.png)

[Input and output examples from the development sets](figures/family_examples.png)

Original Base and Pi agreed on all 144 initial discovery decisions. They differed on only one of the 48 same-image direction probes. An early checkpoint transplant lacked a useful positive contrast on these observations. I instead looked for internal signals that the model already computes and a way to build a missing product. The findings do not exclude specialization elsewhere or errors common to the checkpoints.

### Separation of roles

* **Discovery** used arrows, relative positions, permuted matching boards and direct interventions. Most localized causal results have only four layout units. Reusing the images makes these hypothesis-generating observations.
* **Fitting** used separate layouts. The chosen program's linear maps used 624 terminal states across 52 layouts, plus 112 terminal anchors and sampled image, text and suffix rows. The directions came from the model's own recognition states. Other candidates also used the precommitted fit enrichment. No independent evaluation response was a fit target.
* **Selection** used 26 more layouts, 208 turns and 104 recognition checks on new visual styles. It compared 14 programmed variants. The winner was fixed at **05:33:14 UTC** by decision record and hash manifest. The ranking used extra correct decisions over each program's own unedited runtime. The first actual weight intervention had been measured by 04:30.
* **Independent measurement** used the same single program and six controls. Primary had 64 new layouts in four families. Replication had 48 more in four different families in a fresh GPU window, reversing arm order. Additional binding panels used another 48 and 32 layouts. Other operations used 32 layouts for half turns and reflections, plus a separately committed construction diagnostic. New cases were kept out of selection. The established visual and preservation suites were run unchanged. Only the development split of the native desktop benchmark was used. Its sealed validation and final cases were excluded.
* **Post-decision analysis** revisited the same stored responses and development traces. Predeclared site substitutions, drawing, and two exploratory directional forecasts have distinct timestamps. Analyses motivated by already observed outcomes are identified below. None changed the verdict.

The actor received only the normal request, visible pixels and defined interface. Answer keys, structural descriptions, thresholds and scoring code stayed with the evaluator. The comparison used identical per-item prompts, image bytes, reasoning off, greedy generation and fixed token limits across arms. The new direction panels used eight tokens. Construction used 96 for the coordinates. The original tests kept their own budgets. Interactive trajectories necessarily diverge once model actions differ. The harness compares the shared history and grades every full episode.

An independent pixel audit recovered all 1,704 development and 2,688 new directional keys from displayed information and the explicit conventions, including the same-image control. For 16 drawings, source and target vertices were reproduced to within 0.667 units on a 0–1000 scale. This checks the renderer and key logic. It cannot resolve human ambiguity about a new symbol's canonical orientation. See [examples](figures/pixels.png), numbers and audit method.

### Seven matched arms

| Name in this report | Actual computation |
| --- | --- |
| Base | Read-only Qwen4-35B-A3B iq4r original Base |
| Pi | Read-only original Pi |
| Converted | Pi with swirt, 53 BF16 entries and adapter runtime enabled, no selected adapter |
| Zero | Same as converted, selecting the laboratory zero adapter |
| Disconnected | Pi with swicore, replacement channel pairs at blocks 23 and 31, corresponding original outgoing columns erased, no new write |
| Sham | Disconnected plus a norm-matched alternative write with the same incoming features |
| Edited | Disconnected plus the calculated multiply23 write |

Blocks and heads are zero-based. Converted includes 10 attention output matrices, 41 shared down matrices including the extra prediction block, and two fused gate and up matrices. All scored independent runs used the stock Radiance libraries. Activation transport was used only in development. The arm manifest includes the two parent digests and exact additions. Temperature, speculation, context, concurrency and cache configuration were matched. No model reviewers, external planner, extra tools, gradient training, online estimates or additional decoding steps were introduced.

**Conversion is consequential.** Relative Frobenius error of conversion on the original 50 shared-down and attention-output entries was about 0.15–0.16%. The observed primary responses changed on 52 of 768 trials between stock Pi and the 53-entry runtime. The all-zero adapter matched the converted model on all 2,704 new stock requests, including generated token likelihoods and top-20 results. Strict judgments on the original tasks also agreed. Converted and disconnected have equal primary turn totals but different responses. Each control is informative. See sidecar audit, primary runtime comparisons and restoration.

### Statistics and thresholds

A trial is correct only under the original parser and termination rule. All errors, including malformed text and out-of-vocabulary responses, remain errors. For the new directional trials I also compared first-token probability mass for the target against its opposite, summing visible case and whitespace variants. Log margins are natural logarithms. A missing alternative is missing, never given an arbitrary tiny probability. Both required alternatives were present on all four quarter-turn panels in all seven arms. Wider four-option decompositions state their smaller complete-case denominators.

Intervals in the report are paired percentile bootstrap intervals with 10,000 draws and seed 50517, resampling **layouts within families**. The source orientations, two instructions and the recognition judgments are repeated observations. Frozen visual tasks use the original groups. Guard and desktop contrasts resample cases or episodes within type. These intervals describe variation over layouts in these particular tasks. With four families per main panel they do not quantify robustness to an arbitrary new family. Exploratory subdivisions and development search have no multiplicity adjustment. The [numerical supplement](RESULTS.md) gives every primary reference, a four-layout block sensitivity check and individual gains and losses.

The primary decision required at least five points over each parent, conversion, zero and sham, positive lower limits, gains in at least three families against the strongest aggregate comparator, more images solved under both commands, and evidence beyond fixed token offsets. Separate gates protected original visual performance, recognition, each guard, individual tool correctness, desktop completion, false declarations and latency. A favorable average could not compensate for a failed preservation requirement.

<a id="s2"></a>

## 2 · How the weight program was made

### Locating a write

A high decoding score can come from a variable that has little downstream influence. I tried both reading representations and changing them. On numbered discovery arrows, internal direction was much easier to decode in late attention than the behavior suggested. But a cross-board, direct-word donor at block 31 changed the last hidden state substantially while moving the endpoint log margin by only −0.013. An on-board recognition donor that also carried the appropriate number changed it by +1.013. Across boards that fell to −0.036. The distinction motivated changing the recipient's representation of direction before the answer was bound.

Within block 23, recognition patterns from other boards supplied a more transferable **diagnostic direction**. A measured terminal-row addition at the attention output moved the margin by +0.430, and reversing it by −0.379. At the combined feed-forward output a norm-two addition gave +0.708 and its negative −0.689. Analogous local recognition fields after the feed-forward operation at blocks 19, 27, 31 and 35 gave +0.049, −0.229, −0.105 and −0.038. Giving block 31 the earlier block 23 field at norm three instead gave +0.928. These probes use known geometry. They establish leverage and selectivity on discovery. None was a scored model.

![Decoding and causal changes by block](figures/decode_and_patch.png)

[Attention targeting](figures/causal_routing.png)

A distinct hypothesis concerned copying from a visual alternative. At block 31, heads 10 and 11 increased attention to the desired card under a geometric query change, yet their joint post-gate perturbation **lowered** target log odds by 0.426. Inverting their sign while retaining heads 6 and 14 in the original direction gave +0.683 on two boards and +0.951 on two more. Reversing the entire perturbation made both effects negative. Block 35 head 5 showed +0.333 on the first two, +0.367 on the second two. These are live post-gate perturbations constructed from a local reconstruction. The value vector and downstream interpretation of each head matter as much as which location receives attention.

### Four channels realize the multiplication

Let a source heading be one of the row vectors right (1,0), down (0,1), left (−1,0) and up (0,−1). Let k be +1 for clockwise, −1 for counterclockwise and 0 for recognition. With screen coordinates and J whose rows are (0,1) and (−1,0), the requested turned direction is **k u J**. A single linear readout of this product had generalized poorly. A shared expert already contains multiplication.

I estimated three linear functions of the normalized 2,048-dimensional input x to the shared expert, giving an instruction sign k̂ and two source coordinates û. The fit minimized a squared-error objective plus the average squared projection of each protected group and ridge 0.001. Weights were 3 for image rows, 2 for other prompt text, 0.7 for preceding suffix positions and 4 for the separate terminal anchors. I rescaled each solved column by its inverse fitted gain. This last operation changes the ridge solution. No answer number, location of the correct option, final vocabulary direction or independent score appears in the objective.

Four channels of low observed contribution were selected at B23. Their zero-based indices are 300, 313, 234 and 162. Each pair receives opposite gate rows ±2.25 k̂ and the same up value 1.6 ûⱼ. Because σ(a) + σ(−a) = 1,

    [SiLU(a) − SiLU(−a)] b = a b.

The two pair differences therefore supply 3.6 k̂ û. I removed the original outgoing columns and wrote the rotated result through a BF16 adapter. The two destination rows of F are unit directions taken from attention-output differences between opposite **recognized** orientations. Their cosine is −0.286. The right angle is exact in the coefficient plane, with an oblique embedding into the hidden state. The ideal added contribution at the combined feed-forward output is

    2.8 · g(x) / 0.178824 · k̂ û J F

where g is the existing shared-expert gate. Its magnitude varies by token. The model is still executing its native network. The operation also runs on earlier tokens. Neither the diagnostic donors nor other calls are needed at inference.

The exact equations and dimensions, FP64 solve, installer and independent dual solution specify the full construction. The outgoing adapter uses rank-four factors and has effective rank two. It requires the matching gate/up and down overlay. The locked overlay includes four more repurposed but disconnected B31 channels, indices 115, 386, 412 and 175. Those deletions are part of the measured model. Removing them would create another untested variant.

**Sham design.** Let D be the erased columns and B the four replacement columns. Keep B's projection onto the span of D. Rotate the orthogonal part into a random orthogonal complement with its Gram matrix preserved. This preserves BᵀB and DᵀB before rounding, hence also (B−D)ᵀ(B−D). Any input to the four channels then has the same added norm. The realized sham/active norm ratios were 1.000635 for the write, 1.000599 including deletion and 1.000204 including the changed B23 gate and up rows. Active and sham output weights have cosine 0.000675. This is one deterministic orientation control. It cannot estimate the distribution of all possible random edits.

### What actually ran

An independent dual solve from the raw prefill captures recovered the B23 and B31 maps within maximum absolute differences of 1.56 × 10⁻¹³ and 7.30 × 10⁻¹⁴. All selected channel indices and all installed BF16 weights matched. Four matrices changed relative to conversion. On 48 discovery captures the measured product had cosine **0.999991** and relative error 0.00427 against its local analytic target. The real down increment reached 0.999998 cosine, the change after gating and expert combination 0.999972. Replay at the measured BF16 boundary had zero mismatches. The mean L2 change was 2.64 after expert combination and 24.10 in the final representation. Logit contrasts agreed with the first-token interface within 9.54 × 10⁻⁷.

![Product on discovery and unfamiliar development symbols](figures/multiplication.png)

Data · Local fidelity · Sham fidelity · Dual solve · [Propagation](figures/propagation.png) and values

This fidelity concerns the product of the **estimated** variables. On 208 disjoint selection turns B23 estimates the sign correctly 170 times, the source 77 times and both 62 times. The product points the right way 69 times, including seven double errors that cancel. Mean target-minus-opposite movement versus disconnection is +0.519 when the product points correctly and −0.078 otherwise. Yet nine of the 16 individual gains over disconnection occur when this estimate is wrong. A continuous push, unintended writes elsewhere and threshold effects are all relevant.

Suppression on calibration anchors also has limits. Estimated median write magnitude on the terminal row is 3.27 on discovery turns, 0.34 in recognition and 0.002 on protected text. Earlier image rows of the image controls still have median 0.375 and peak 3.005. These are local magnitudes. The held-out preservation tests decide whether an error matters to the user.

[Estimated versus achieved behavior](figures/factor_link.png) · [Effects on other tokens](figures/conditional_spill.png)

<a id="s3"></a>

## 3 · Programs that did and did not work

All numbers in this section are development results with repeated use for selection. The table compares transformed responses out of 208. Ref means each program's unedited conversion. Each sham belongs to that particular program. A gain over a weak reference may be smaller or disappear against Base (109) or Pi (104).

| Program | Ref | Edit | Sham | What the experiment changed |
| --- | --- | --- | --- | --- |
| turn23 | 103 | 100 | 98 | Direct rank-two map into the B23 attention output. A real local effect with poor task transfer. |
| chrono23 | 103 | 102 | 104 | Protected three suffix positions. Much smaller image spill, no behavioral advantage. |
| focus23 | 103 | 103 | 102 | Protected final-position version. Tied the reference. |
| lens35 | 102 | 103 | 105 | B35 head 5 query, preserving gate rows. Discovery gain lost against sham. |
| signed31 | 101 | 98 | 104 | Reversed two opposing B31 head directions. The activation signs did not generalize in the estimated inputs. |
| multiply23 | 101 | **111** | 103 | Signed SwiGLU product at B23. Sole selected program. |
| multiply31 | 101 | 106 | 105 | Same destination written later. Better estimates on discovery arrows. Only one more success than sham. |
| cascade | 101 | 110 | 100 | Both product writes. Better continuous margin, one fewer success than B23 alone. |
| native23 | 104 | 105 | 100 | Native encoding at B23 only. One net success over the bit-preserving Pi control. |
| wide23 | 101 | 105 | 103 | More fitting styles for the input map, unchanged outgoing factors. |
| widepair | 101 | 105 | 100 | Both wider solves. Equal accuracy to wide23. |
| switcher | 103 | 102 | 101 | Transfer from the internal task state of direction reporting without supplying a heading. |
| head5 | 103 | 107 | 103 | B31 head 5 direction projected into the earlier recognition field through the output matrix. |
| relay | 101 | 109 | 103 | Compose multiply23 and head5. Largest selection log-margin gain, lower accuracy than the selected lead. |

[All program intervals, recognition, pairs and gains/losses](RESULTS.md#development-programs) · Raw comparisons · [Program plot](figures/development_comparison.png) and data

These changes tested different failure mechanisms.

* The early turn23 correction had local cosine 0.999382 and exact BF16 replay. Estimated RMS image displacement relative to the local output fell from 18.71% to 1.99% with chrono23 and 2.78% with focus23. Improving temporal specificity was insufficient.
* The lens35 and signed31 query changes achieved 0.999761 and 0.999805 directional cosine. The untouched query heads stayed unchanged. The head signs were useful on idealized development displacements. The learned spatial features still had to work on an unfamiliar icon.
* Native23 changed only two original-encoding entries. The matching no-op preserved all 312 selection outputs and reported probabilities. Native23 recovered the intended product to cosine 0.999676 and the write to 0.999972. It gained 11 and lost 10 vs original Pi. Comparing this version to multiply23 also changes the precision, the extent of conversion and the dormant B31 deletion. It cannot isolate a single quantization effect.
* Wide23 gave a better product on selection, 75/208 vs 69, while losing six correct model outputs relative to multiply23. On a held-style diagnostic a coordinate-free fit to the difference of the model's two possible turned recognition states had no consistent advantage. The wide31 factors were constructed and retained. They were measured as part of widepair only.
* For head5, a direct addition raised discovery log odds by 0.663 and its reversal lowered them by 0.756. Its active weight delivered 0.999973 cosine and improved five cases while losing one against its converted runtime on selection. The image-row displacement remained substantial. Estimates with additional suppression remain offline diagnostics.
* Direct task transfer in switcher and the two exact compositions were also checked at the affected sites. Replaying the measured FP32 accumulation resolved a few BF16 discrepancies seen when simulating it in double precision. An arithmetic precision mismatch at a rounding boundary is distinct from failure of the underlying program.

A complete experiment ledger, results register and development launch record retain each test, including negative and sham outcomes.

### Combining the two products

The disconnected runtime, multiply23, multiply31 and cascade form a true 2 × 2 intervention. I verified that both active factors were byte-identical to their corresponding singles. Pre-write states matched at the corresponding locations. On discovery the actual later contribution at combined feed-forward output had cosine 0.864 conditional versus standalone. On the 208 selection turns, mean log-margin increments relative to disconnection were +0.120, +0.213 and +0.332 respectively, with interaction −0.001 [−0.039, +0.036]. The additive change of the four centered log masses predicted 200/208 joint choices, cosine 0.956 with the measured change. It would have produced 109 correct. The measured combination produced 110.

Relative to B23 alone, adding B31 fixed three answers and broke four, −0.48 points [−2.88, +1.92]. The beacon family contributed 81.8% of the B31-only mean margin gain. On the paired-pointer family each component added three correct but their combination added zero. Here it was mostly possible to combine effects in score space. Their relationship to the decision thresholds limited the benefit.

![Composition measured against the common disconnected parent](figures/composition.png)

Values and per-item counterfactual · Factor audit. Joint shams for cascade and widepair were independently drawn. Their outgoing factors differ from the single shams, so there is no matched factorial sham estimate. For relay the late standalone edit used a different conversion, and widepair lacks a wide31 standalone measure. Neither supports that same four-cell calculation.

<a id="s4"></a>

## 4 · Transfer outside development

The [numerical supplement](RESULTS.md) reports family scores and paired comparisons. The public [transition data](data/pairs.json) give gains and losses for both commands by panel.

### Primary · a measurable effect, concentrated on dials

On 512 new quarter turns the edit gained 44 and lost 22 versus Base, 39 and 17 versus Pi, 37 and 17 versus conversion, 36 and 16 versus disconnection, and 39 and 14 versus sham. All seven arms gave valid choices on all 512 trials.

| Reference | Correct | Edited advantage in points [95%] | Both signs correct / 256 |
| --- | --- | --- | --- |
| Base | 238 | +4.30 [1.76, 6.84] | 83 |
| Pi | 238 | +4.30 [1.76, 6.84] | 81 |
| Converted | 240 | +3.91 [1.37, 6.25] | 82 |
| Zero | 240 | +3.91 [1.37, 6.25] | 82 |
| Disconnected | 240 | +3.91 [1.76, 6.05] | 82 |
| Sham | 235 | +4.88 [2.34, 7.42] | 81 |
| Edited | 260 | — | 95 |

Resampling the 16 four-layout blocks instead of 64 individual layouts leaves the estimated advantage over conversion at +3.91 points [2.34, 5.47]. This does not change the point-estimate gate. Requiring both signs to be correct on the same image yields 21 newly solved and eight newly lost images, +5.08 points [1.17, 8.98]. Axis accuracy is identical, 332/512. Recognition falls to 243/256 from 245 converted, 247 Pi and 249 Base. The recognition gate used Pi and conversion.

The overall count conceals different tasks.

* **Fixed numbers around a dial.** 87→99/128 against conversion. The 12 net gains are accounted for by initially downward hands, 13→25/32. Opposite-direction errors fall 40→20. Wrong-axis errors rise 1→9.
* **Pencil orientation.** 113→118/128. Leftward starts improve 17→23/32. Recognition of an object's business end is an easier case here than reasoning over two landmarks.
* **Relative map direction.** 8→11/128, still poor. Correct means pointing from the blue circle to the red square after a transformation.
* **Last segment of a path.** 32→32/128, with the edited model giving east on every turn. The 128 decisions include zero images solved under both commands.

![A gained pair and a lost pair, with the actual layouts and log margins](figures/paired_transfer.png)

Shown cases · All dial gains · All dial losses · [Family comparisons](figures/family_transfer.png) and values

On the first pictured dial, the downward pointer must turn to 2 or 1. Converted Pi switches the two. The edit moves the two target-versus-opposite log margins from −2.48 and −2.45 to +0.29 and +0.52. The second picture shows the danger of the same metric. The edited model assigns the required number 5.51 log units more than its opposite but selects a third number on the other axis. In every score above the actual full response decides correctness.

### Replication · same program, reverse order and new families

In a new pod, four common warmups per arm exactly matched the first window, including generated tokens and top-20. Reversing arm order addresses some time and launch effects. New stimuli and task language mean that this is a test of generalization across families, while exact same-input repeatability is assessed separately.

The edited model solved **179/384** compared with 192 Base, 185 Pi, 184 converted, 184 zero, 184 disconnected and 182 sham. The change is −3.39 points [−6.51, −0.26] against Base, −1.56 [−4.95, 1.82] against Pi, −1.30 [−3.91, 1.30] against conversion and −0.78 [−3.91, 2.34] against sham. Eighteen wins and 23 losses against conversion conceal a large paired reversal. Both commands were correct on 54/192 versus 66/192. Only **one** new pair was solved and **13** were lost, −6.25 points [−9.90, −3.13]. Recognition was 192/192 in six arms and 191 for Base. The edit twice returned the invalid digit 9 on the orbit task. Both responses count as errors.

![Fresh aircraft, with one new pair and one regression](figures/paired_replicate.png)

[Family tables](RESULTS.md#replication)

After primary scoring, but before this replication, I recorded two narrow predictions. A red ball starting below a hub improved from 8 to 10/24 vs converted and from 7 to 10 vs sham. Its mean margin moved +1.405 and +1.321. The accuracy intervals include zero, and only one of twelve images was correct on both commands in each of these arms. On leftward aircraft the second prediction **failed**. Despite recognition of all the aircraft in that cell and a higher mean margin, 23/24 became 18/24 vs converted. The example above shows the model becoming more confident in down under the command where down is correct and switching to down under the other command too. The forecast, [illustration](figures/forecast.png) and per-cell scores retain the original forecasts and the misses.

### Additional binding, rotations and reflections

With new cards depicting chains, flags, gates and keys, the program scored 174/384. Both originals scored 179, conversion 173, disconnection 174 and sham 165. Correct axis on 337 trials coexisted with only 26 correct pairs in 192 images. The direction sign remained the difficult part. On cups, houses, joints and runners in the second binding panel, 105/256 tied Base and exceeded Pi's 99, yet fell short of conversion's 109, disconnection's 110 and sham's 108. The edit solved only eight images under both commands, compared to 17 converted.

On half turns and two mirrors, 224/384 compares with 225 Base, 228 Pi, 225 converted and 226 sham. The three edited counts were 71, 72 and 81 of 128 against converted counts of 73, 78 and 74. Pooled target-versus-opposite log margin fell 0.236 [0.080, 0.391] vs converted. A favorable result on one reflection does not support general geometric transfer. [Supplementary scores](RESULTS.md#other-geometric-operations) · [First binding examples](figures/paired_novelbind.png) and data · [Second binding examples](figures/paired_repeatbind.png) and data.

### What if each task family counts equally?

The four quarter-turn panels together include 16 unfamiliar families. This retrospective sensitivity check keeps the original primary and replication decisions separate. Across 1,536 turns, the edit answered 718 correctly, compared with 714 Base, 701 Pi, 706 converted, 706 zero, 708 disconnected and 690 sham. Correct answers under **both** commands on the same picture tell a different story. The edit solved 183/768, compared with 197 Base, 183 Pi, 192 converted, 192 zero, 194 disconnected and 187 sham.

The primary families have 16 layouts each. The second binding panel has only eight per family. Giving each family equal weight reduces the single-turn advantage over conversion to +0.33 points and puts it at −0.10 vs Base. Both-command accuracy is lower than **every** comparator under this weighting. Against conversion, the paired change stays between −3.37 and −1.35 points after omitting any one entire family.

I also enumerated all 256 ways to take one family from each panel, retaining every layout in each selected family. The edit beats all five required controls on single turns in 77 mixtures and on both single turns and paired success in 12. Even the largest advantage over the best reference in a mixture is just +2.99 points. These overlapping mixtures describe sensitivity to family selection. They do not provide independent replicates or replace the prespecified intervals.

!Every family, including the costs of losing command pairs

### Does the same command work across all four starting directions?

I noticed a sign imbalance after scoring and looked at entire layouts. In primary transfer, the net improvement over conversion was **18/256 counterclockwise and 2/256 clockwise**. The difference of these gains was 6.25 points [1.56, 10.94]. A complete rotation must map all four starting directions to their correct neighbors under the same command. Complete counterclockwise rotations increased from 10 to 20 of 64 layouts. Clockwise stayed at 11. The total of 31 complete rotations is close to the 33 expected from randomly matching the four source columns within families at the observed success rates. The count gives little reason to infer a new ability to apply a rule consistently.

In replication, complete clockwise rotations fell from 9 to 4 of 48 and counterclockwise stayed at seven. On the two new binding panels together, just **one of 160** layout-command combinations was perfect with the edit vs three with conversion. These are diagnostic counts. Individual trials remain the preregistered outcome.

One tempting check would be to ask whether the two measured functions undo each other. On primary transfer the answer is yes on 11 layouts for conversion and 10 for the edited model. But six of those 11 and one of the 10 simply copy the source under both instructions. Requiring both directions of an edge to be **correct**, clockwise at one heading and counterclockwise at its neighbor, gives 84→94/256 on primary and 58→54/192 on replication. No model received feedback or additional calls in these tests.

![All four headings under one command, by layout](figures/turn_maps.png)

<a id="s5"></a>

## 5 · Spatial signal, calibration and preference

The analyses below distinguish mechanisms behind the frozen outcomes. Their estimates are descriptive. None was available to an actor at inference.

### Why an improved average can lose pairs

For one picture let g₊ and g₋ be the log ratios of the correct number to its opposite, with the order reversed for the other turn. Define

    T = (g₊ + g₋) / 2
    B = (g₊ − g₋) / 2
    weaker margin = T − |B|.

T measures the change with the instruction in the target direction. B is the tendency to favor one of the two opposites on that particular picture under either command. Any fixed offset to each answer token cancels in T. A nonpositive T cannot be turned into two strictly positive margins by such offsets. This gives direct witnesses. Eleven of the 21 newly correct primary pairs against conversion have such a witness. Positive T alone cannot guarantee success because the common preference, the other two options and format errors still matter.

| Change against conversion in log units | T | Absolute common preference | Weaker margin |
| --- | --- | --- | --- |
| Primary | +0.245 | +0.198 | +0.047 |
| Replication | +0.068 | +0.354 | −0.286 |
| New bindings | −0.013 | +0.152 | −0.165 |
| Binding replication | −0.026 | +0.286 | −0.312 |

On primary the T interval is [0.146, 0.345], and the weaker-margin interval is [−0.110, 0.205]. On replication, T changes by [−0.021, +0.161] around its point estimate of +0.068. The common preference increases [0.195, 0.509] and the weaker margin decreases [−0.481, −0.093]. **Nine of 13 lost pairs still show T > 0** but the common preference dominates. Three lose to the other axis despite positive margins against the opposite. One has nonpositive T. This explains why the average moved favorably while reliable performance fell.

![Contribution of instruction and preference in each family](figures/pair_decomposition.png)

### Canceling both image-only and command-only effects

I also crossed two opposite sources and both commands, writing the log odds for one fixed pair of alternatives as C + rA + kB + rkH, where r is the source sign and k the command sign. H is the double difference divided by four, with axes oriented to reward correct turns. A shift depending only on the image or only on the command cannot change it. Averaging H gives the same grand signed contrast. The advantage of the decomposition is to check **where** that interaction already exists.

Against conversion, primary mean H rises 0.245, also +0.317 against sham. A scale-normalized cosine increases by 0.051 [0.017, 0.087] vs conversion, but only by 0.005 [−0.025, 0.036] in replication. The number of positive H values on primary falls from 98 to 97 of 128. Every newly complete axis was already positive in the converted model. Complete four-trial axes increase 25→34/128 on primary and decline 18→14/96 in replication. Every dial and pencil axis already had positive H before the edit. A parsimonious interpretation is that the edit sometimes made existing direction information easier to use.

A separate four-choice calculation measures proximity to a single ideal signed rotation across both axes. It uses 63/64 primary layouts where all four alternatives have logged probabilities in all arms. A missing fourth option on one pencil layout excludes that whole layout from this diagnostic only. The ideal field accounts for 3.1% [2.0%, 4.4%] of the squared change. A symmetric average over orders of adding the components of the log-mass difference assigns +7.47 correct choices to it and +8.43 to a command effect independent of the source. The other signed components add +4.38 and +3.72. Common motion costs five. These are allocations of the **restricted** change from 234 to 253 of 504. The ideal contribution in replication is +2.22 [−1.28, 5.87] vs conversion and −0.48 [−4.10, 3.13] vs sham. See equations, [interaction chart](figures/interaction.png) and values, [partition chart](figures/partition.png) and values.

### A spatial calibration control matches the strongest aggregate gain

In a post-outcome control, I estimated the converted model's mean log-mass preference for each **physical response location**, separately by command, on the orbit images. I subtracted that preference when calculating an argmax on the dial images. Only this analysis used the actual location-to-number mapping. It used neither source heading nor edited responses to estimate the preference.

On dials this procedure yielded 99/128 and 39/64 correct pairs. Those are exactly the edited totals. It reproduced only 12 of the 37 actual changed choices. It also cannot create a mean H improvement on the full balanced design. A separate estimator of the edit movement by sign and location on orbits explained 33.7% of squared dial changes. An estimator by sign and response number gave only 88/128.

These observations support two simultaneous conclusions. The edit caused changes that fixed token calibration cannot explain. The dial **count** alone is weak evidence for a new spatial algorithm because a simple place preference can match it. Replacing the physical mapping or subtracting priors would be an additional inference procedure and was never applied to a scored model.

Calibration study · [Side-by-side estimates](figures/physical_calibration.png) and values · Positions recovered from the pixels

<a id="s6"></a>

## 6 · What changes inside the model?

This section separates three kinds of evidence. Replacing an actual activation and measuring the final output tests causal leverage on the observed trajectory. Decoding a representation shows information available to a chosen readout. Replaying one attention operation with substituted inputs tests its arithmetic locally. Only the unmodified forward passes under the stated weight programs count toward model capability.

### Live causal swaps on the frozen program

I started a new instrumented engine after the independent tests. I repeated the disconnected and edited discovery cases. The 3,024 comparable disconnected and 3,312 edited tensors matched their original captures. At each tested site I transferred the actual last-position activation from edited to disconnected, then performed the reciprocal substitution on the edited model. Both use exactly the same stimulus. No target direction, answer token or model reviewer determines the vector. All 256 substitutions across eight conditions matched their local targets. Removing the adapter restored all 3,024 comparable tensors and the original responses.

| Site at last prefill token | Edited signal inserted into disconnection | Effect removed when restored in edited |
| --- | --- | --- |
| B23 combined feed-forward output | +0.982 | +1.188 |
| B31 attention head 5 after gating | +0.011 | −0.005 |
| All B31 attention heads after gating | +0.055 | +0.098 |
| B35 attention head 5 after gating | +0.241 | +0.273 |

Units are the mean change in natural-log odds, measured on 32 turns from four discovery layouts. The full observed shift is +1.309, with accuracy 16→22/32. Inserting the B23 output alone reaches 18 and restoring that one output in the edited model returns it to 18. Changing the other token positions and their interactions therefore matters. At B35 head 5 the effect is positive on all four boards in both directions. Effects measured on different trajectories cannot be summed as mediation percentages. B31 head 5, useful as the origin of a different weight edit, transmits little of this edit through that single activation. All B31 heads together have small mean effects but restoring them costs three correct choices. The optional fifth group of probes was omitted to honor the request reserve.

![Bidirectional site swaps on the exact installed program](figures/mediation.png)

### Source estimation limits the product

An image can supply a strong constant offset to the source estimate even when its orientation changes. Decomposing the two source coordinates over all four headings, the source-independent offset occupies 9% of their energy on discovery arrows at B23, compared with 63% for paired pointers, 96% on tiles, 66% on comets and 85% on tile pairs. On selection the source estimate improves from 77 to 100/208 after subtracting a mean estimated from other layouts of that family. Allowing a rotation or a general orthogonal transformation of the frame then gives 87 and 85. This weakens the idea that a single rotated local convention fully explains the errors. These are privileged analyses using other images. No mean subtraction was installed.

There is some linkage to the endpoint. Across 104 selection images, the signed component of the B23 product correlates with the change in T relative to disconnection at r = 0.531 [0.416, 0.645], versus −0.061 for sham. After removing family-by-source means the correlation is 0.281. At B31 the corresponding values are 0.784, 0.027 and 0.380. On comets and tile pairs the within-family associations reverse. The remaining 508 native channel activations at B31 contain more accessible physical direction than those at B23 on several direct tasks, but they also struggle on new symbols. A native turn readout at B31 gets 42/48 on the direct navigation pointer and six of 32 each on comet and tile pair. The diagnostic measures one linear map. Other information could remain accessible in the block.

[Source components](figures/source_structure.png) and data · [Coupling to log odds](figures/coupling.png) and data · Native-channel analysis

### A heading can be accessible while a number is wrong

On the original O plus shared-down conversion, I used four unit recognition templates from other arrow layouts to read a turned **bearing** from the actual vector at B31 head 5. No centering on the test image set was required. With whole counterbalanced blocks held out this recovered 113/128 bearings, 50/64 command pairs and the right bearing on 41 of the 54 trials where the model gave a wrong number. The model produced 74/128 right numbers and 27/64 complete pairs. The gains occurred in each of four arrow blocks. On four other styles the same within-style procedure got only 80/256 bearings versus 130 correct model responses. A direction readout does not know which of four randomized digits denotes it.

![Behavior and single-input internal heading readout](figures/headingcheck.png)

Values · Method and controls · [Other heads](figures/rolecheck.png) and data

This distinction also appears in the temporal order of the real interventions. I used centered class means as number templates from **recognition only** on 16 different layouts with spokes and badges. At each recorded site I projected the vector change caused by an edit onto these four templates. I compared the resulting numbers with the change in the four centered first-token log masses. This analysis does not use the outcome logits to fit the templates. At the input to B35, bearing templates using the actual card key can already track the decision change for multiply23, multiply31 and the B31 head5 edit with cosines 0.64, 0.70 and 0.76. The number templates need no key.

For the early B23 product, number alignment is already +0.67 at B35 input. For the two B31 programs it is −0.13 and −0.04 there, but rises to +0.68 and +0.64 in B35 head 5 and +0.77 and +0.78 by the pre-MLP state. Adding each B31 write on top of the original product reproduces the transition. Separate templates from arrow recognition preserve it. This is compatible with more than one opportunity for binding a direction to a number. It is also possible that an earlier computation is present in a code these particular templates cannot read.

![Change in number alignment through block 35 for different programs](figures/arrival.png)

### Two readers and a direction-blind query change

I tested whether a different recognition frame on each board could rescue the weak direction signal. Even using recognition of the physically rotated version of the same display, B31 H5 had positive signed alignment on 16/16 arrow layouts but only 17/32 other layouts. With bearing templates learned on separate blocks, partial cosine with the goal after controlling for the score-weighted output was +0.454 on arrows and +0.004 on other symbols. These are measurements with privileged information.

A fixed four-way readout from 96 unturned arrow and disk requests needs no board key. Two adjacent B31 heads, H5 and H6, each decode **254/256 direct turns**, including ten of the model's twelve errors. They share keys and values, agree on 255 turns and miss the same two. Their projected contributions reinforce one another. On fan and taper cards each reads only 57/128 directions compared with 64 correct model responses. On the same 16 conventional arrow images, the full projected direction response drops from 5.190 to 1.518 when a number is requested. The entire instruction changes. The paired result cannot identify a vocabulary effect alone.

![Two direct readers and the effect of requiring a number](figures/parallel_heads.png)

Values · [All 80 heads](figures/bearing_search.png) and data · [All twelve errors](figures/direct_errors.png) and data

One counterfactual motivated a separate **unserved prototype**. Replaying attention with the word-report query on the numbered context gives 3.264. The query from the *opposite* turn gives 3.071. A query can therefore change how strongly these heads read a signal supplied elsewhere. I fit a single scalar distinguishing coded turns from other inputs and used it to switch on the mean shift in the two raw queries. The rank-one request contains no requested direction. I retained an active and sham BF16 matrix in the prototype directory. These are separate from all live candidates and from the frozen program.

Holding out one of four discovery layouts in each fit, the two-head projection increased from 1.629 to 3.311 versus 0.794 for the matched sham. This calculation uses real q31rt inputs and borrowed keys and values. An alternative input profile gave 1.410 to 3.175. The two-head mean readout went from 29/32 to 30/32 in the first calculation. **Nine of 32 additional random controls met or exceeded 30.** None matched the active mean cosine margin. The program warrants a live test only if natural contexts on unfamiliar shapes provide the necessary values. No new answers were generated, no independent data were used, and the retained all-layout prototype is in sample.

[Full follow-up, assumptions and controls](DIRECTION.md) · [Query calculation](figures/read_strength.png) and data · [Weight replay](figures/query_mode.png) and data · [Region and donor checks](figures/query_check.png) and data

### Looking inside attention

The following local analyses use the measured, pre-cache keys and values of the original O plus down conversion. They cover the four discovery layouts. Where a weight program changed earlier tokens its true full key and value sets were not captured. I kept the observed reference arrays fixed in those calculations. The live intervention results above are independent of this approximation.

**B31 head 5.** With actual queries, keys, values and gates, reconstruction of the signed bearing interaction has 0.84% relative error. Exchanging the clockwise and counterclockwise variables on each picture and averaging marginal contributions over all exchange orders gives +3.835 from post-prefix values, +0.731 from their keys, +0.151 from the query, −0.006 from gating and +0.004 from prefix keys and values. Units are multiples of this head's recognition contrast. The measured gain is 4.707. These values are contextualized vectors. They include post-image text states as well as the image region. The instruction occurs before the image.

A fixed mean query and gate from other turns still recovers 28/32 bearings with each request's own keys and values. Keeping native weights but exchanging post-prefix values across signs leaves four correct and zero complete pairs. This favors a contribution from what is being read. Uniform pooling gives eight. Copying a recognition query and gate gives 13. See partition, [actual attention regions](figures/attention.png) and values, [pooling controls](figures/valuepool.png) and values.

**B35 head 5.** Its signed digit interaction is smaller relative to its own recognition geometry and reconstructed with 4.67% relative error. Along that template, the query supplies +0.110 and the values and gate oppose it by 0.034 and 0.020. With fixed attention and gate the remaining signed effect is near zero. A separate Q-only weight control gives cosine 0.980 between the measured head change and the estimate using reference keys and values. For multiply23 that cosine is 0.748, with relative vector error 0.674. Projecting onto the signed digit contrast gives +0.166 estimated and +0.175 observed. This supports a specific query contribution and leaves substantial vector change unexplained.

**Changing the assignment.** I paired the B35 query of each layout with every other layout's visual keys and values, preserving source and instruction, then compared the effect with the number associated with the desired bearing, donor slot or donor number. The mean coefficients in this local reconstruction are +0.622 for bearing, −0.192 for slot and −0.147 for number. The matched sham gives −0.019, −0.023 and −0.020. The bearing coefficient stays between 0.592 and 0.663 upon omitting any one donor or receiver. The stronger evidence is about the direction of the change under this local calculation. These rearrangements are synthetic states with no measured final accuracy.

The edit also helps less on its own card arrangement than on every crossed pairing. Exchanging only the initial query and gate changes the mean digit effect from +0.166 to +0.187. Exchanging only the displacement gives +0.709. This persists without softmax and when the initial query norm is restored. In the actual-layout calculation, 32.8% of squared query movement lies in the signed bearing component. The location and number components together occupy 7.5% but subtract 0.283 from the bearing component's +0.680 log units of correct-versus-opposite card attention. Even a separate six-dimensional span from other symbols captures part of this opposing effect. These decompositions use differences between two models and multiple layouts. They do not implement a correction on a single request.

Query approximation and units · [Changing assignments](figures/rebind.png) and data · [Local partition](figures/suppression.png) and data · Other-symbol test

**Opposite signs for number information.** On independent spoke and badge recognition queries crossed with the arrow keys, B35 head 5 favors cards with the same bearing (+0.398 log mass) and location (+0.391), yet attends less to a card with the same number (−0.383). The number sign is negative on each donor block and receiving layout, also in the raw pre-softmax average. The edit actually moves the query **toward** the recognition template for the target digit. That direction reduces its attention to the corresponding number. The location component has the reverse combination of signs. The model's own native query on its own keys still favors the correct card overall. The analysis cannot establish that suppressing any particular feature would improve the answer.

**A counterexample to using decodability alone.** Head 12 of the same block shows a strongly positive number association. Using the four discovery card sets as a fixed reference, the number with highest attention in this crossed readout identifies 185/224 actual development choices. It identifies 84 of 100 wrong choices, including 34/38 arrow errors. On errors the selected digit exceeds the correct digit in 86 cases and by +0.493 log units on average, positive as a layout mean in all 28 layouts. In contrast, head 5 has difference −0.107. After centering within layout and command, the head 5 difference is negative on 77/100 errors.

The H12 readout tracks the four-way logit change for multiply23 at cosine +0.720, but only −0.048 for multiply31 and −0.050 for the B31 head5 program. The Q-only lens35 edit raises discovery margin by 0.457 with H12's query exactly unchanged. Being able to read the model's impending error gives a useful measurement. It does not suffice to locate a general lever.

![Choice information across heads and weight perturbations](figures/choice.png)

Values · [Feature signs](figures/readback.png) and values · Choice method · Testing on actual weight changes

**Unexpected numerical effect.** Under a changed picture with identical preceding token IDs and positions, pre-image key vectors varied by roughly 10–12% relative RMS in the sampled layers. Repeating an identical request matched all 88 tensors checked. Replaying the causal mask gives 0.99–1.55% relative error in the measured pre-image attention output, compared with 66–76% when allowing future positions. Source-direction patterns in those prefix keys and values did not generalize across the layouts. Fixing a common prefix per command barely moved the relevant gains. The cause is unresolved. The measurements do not support direct attention to future positions as an explanation for the rotation effect. Checks · [Figure](figures/prefix.png) and values.

<a id="s7"></a>

## 7 · Transfer to existing tasks and preservation

### Frozen visual tasks

Across the unchanged compass, bridge1 and repeat sets the edited model scored **148/336**. Base scored 143, Pi 137, conversion and zero 150, disconnection 147 and sham 148. Against Pi it gained 27 and lost 16, +3.27 points [0.00, 6.55] across 84 original groups. Against converted it gained 15 and lost 17, −0.60 points [−3.27, 2.08]. The apparent lift over Pi is fully matched by sham and exceeded by conversion.

The predictions became more varied. On these balanced quartets, the number 3 was given 117 times by converted Pi and 91 by the edit. Of 57 changed responses, 19 went from 3 to 2 with a net loss of two on that transition. The number of quartets with a constant response fell from 26 to 16. That variation did not improve the aggregate over conversion. The program solved only two of eight original compass spatial cases and three of 24 repeat spatial cases. [All original families](RESULTS.md#frozen-visual-tasks) · [Individual illustrations](figures/frozen_examples.png) and data · All original changes.

### Coding, reasoning, language, visual grounding and tools

| Frozen panel | Base | Pi | Converted | Edited |
| --- | --- | --- | --- | --- |
| Six guards together / 96 | 68 | 67 | 66 | 63 |
| Language / 16 | 15 | 15 | 15 | 15 |
| Reasoning / 16 | 12 | 12 | 13 | 12 |
| Grounding / 16 | 16 | 16 | 16 | 16 |
| Native function calls / 16 | 16 | 16 | 16 | 16 |
| Coding / 16 | 3 | 3 | 3 | 2 |
| Executable expression / 16 | 6 | 5 | 3 | 2 |

The edited model lost four guard cases and gained none against Pi, −4.17 points [−8.33, −1.04]. The change against conversion is zero gains and three losses. Both fail the requirement of no decline on any guard. Language, reasoning, grounding and function calling matched Pi by count, and there were no new tool errors. Median grounding distance was 1.19 pixels versus 1.08 for Pi and 1.11 for conversion. Small ceiling-limited panels do not establish capability equivalence.

The lost coding response included the correct value 49 inside an explanation. Two expressions reproduced the Pi strings inside Markdown backticks. The third replaced multiplication with exponentiation outside the permitted operator subset. These are real failures of the required interfaces. They support a format or contract explanation for several losses and are insufficient to establish loss of arithmetic knowledge. The original scores stand.

![Guard and visual results under matched controls](figures/preservation.png)

### Object manipulation and completion

On 24 strict, original native development desktop episodes the edited model completed **zero**. Base and Pi completed two each. Conversion and zero completed four each, disconnection two and sham zero. All successful controls were in the wires application. No arm issued a false completion. There were 95 invalid actions in the edit's 144 turns. These included 24 spaces before a click parenthesis, nine truncated replies and 62 other invalid replies.

Every desktop frame, saved state, action and score was independently replayed through the native Qt code. The edited model achieved the correct saved state in 14 episodes. In five it did so on its final step. In nine it saw the correct state and still had time to submit a valid completion. Across those remaining 22 decisions it issued 20 invalid responses and two redundant saves. In eight of the nine it used a completion phrase under a narrow, retrospective text check. That diagnostic cannot earn the required completion. In contrast Base saved 23 goals and completed two. The distinction between hitting the correct target, saving and terminating is substantial for all arms.

The 67 identical-history queries available between the edited model and conversion contain no shared saved-state opportunity. A claim that the edit directly damaged one specific completion token on an identical final screen would go beyond these data. Desktop audit · [Goal-state analysis](figures/desktop_states.png) and numbers · All saved, incomplete episodes · All lost episodes.

### Drawing and construction

The precommitted drawing check used 16 previously unused paths with four ordered vertices, transformed by a rotation or reflection. No specific illustration was used as an optimization target. Success required a valid ordered coordinate list, with **each** vertex within 50 units on the 0–1000 scale. The edit achieved 0/16 versus one each for Base and Pi. Thirteen edited drawings were valid compared with 15 Pi and only one sham. On path 12 the average error is 22.3 but the worst vertex misses by 62.03. The difference between those measures matters for construction.

The edited outputs have lower marginal median error among valid drawings. On the 12 paths valid for both edited and Pi, the median paired position error change is +4.06 units, with five lower, six higher and one tied. Centered shape error changes by −8.55. Format failure makes unpaired valid-only medians unreliable. The evidence does not support a construction gain. All paths · [Quarter turns](figures/drawing_quarters.png) and data · [Other operations](figures/drawing_other.png) and data.

### Efficiency

For each arm, 768 post-warmup primary requests used 259,200 prefill positions, 1,536 generated tokens and zero cached positions. The edited client median was 97.87 ms and empirical p95 100.63 ms. These were 95.64 and 99.04 ms for converted, 94.40 and 98.24 ms for Pi, and 94.65 and 97.38 ms for Base. Both cost limits passed. These are observed serial client timings, including transport in one window, with nonrandomized arm order. They cannot establish an intrinsic speed improvement. [Serving costs](RESULTS.md#primary-serving-cost).

<a id="s8"></a>

## 8 · Integrity and limitations

### What is independently checked

1. The input generators rebuilt 1,554 files over 14 phases, including 1,512 PNG files, byte for byte. A separate image audit used visible geometry and printed labels to check keys. Public stimulus staging excluded the answer files.
2. The lab tests and original harness tests passed, and the preflight hashes verify the original code, manifests, lab library build and source projection sidecar. The protocol and split checks retain the original bytes of subsequently extended notes and the initial transport.
3. One isolated process reconstructed the lead and control. A second reconstruction covered all **61 serialized weight, adapter and configuration payloads** including the non-selected candidates. Every SHA256 matched. The independent dual check used the alternate small system for the readout coefficients.
4. The chronology reconstructed 43,988 measured calls across 365 job records and 29 successful engine launches. It rehashed 8,514 traces, totaling 17,933,696,136 bytes. An alternate raw evaluator agreed on five spatial panels and all seven arms. A separate audit reconstructed 4,015 original HTTP bodies, including 991 native desktop decisions.
5. In a fresh Atlas directory I regenerated 539 evaluation, analytical and chart artifacts from the measured inputs. All 103 non-interim independent outputs besides the live budget timestamp were byte-identical. All 69 chart PNGs were exact. Forty-eight floating-point records differed within tolerance, with a largest absolute difference of 4.85 × 10⁻¹². The numerical tables, chronological development record and local viewer also rebuilt byte-identically. Both unserved query overlays and their factors were regenerated separately from the live payloads. This tests reproducibility conditional on the saved measurements. The fresh replication window and the cold restarts separately test live repeatability.
6. The local viewer covers 22,943 scored model requests on 1,368 images, guard cases or episodes. Its test exercised all cases and reference filters using Qt's JavaScript engine with a simulated DOM, and verified 2,397 local asset paths. All 67 distinct links into the viewer were also tested for navigation. The separate edition audit checks the combined manuscript against all six source texts, decompresses every PDF page and independently verifies the 256 family mixtures from the original answer keys. A full browser was unavailable on Atlas. Visual inspection used the scientific PNGs, original examples and raster previews from the same drawing code as the PDF. I checked the PDF structure and reproducibility without an independent PDF renderer.

### Corrections and scope

* Early development attempts rejected an incompatible inherited control vector before scoring. No such vector was used. One alias validation rejected an otherwise served zero request. It was billed conservatively and excluded, then repeated under a transport accepting only the exact requested identifier or its exact configured alias. No answer text, budget or grade was changed. A stock checksum invocation initially needed the container shell. Both transport and launcher predecessors are retained under ops/locked.
* The early narrative experiment index was reassembled after a write replaced its preceding entries. Original protocols, decisions, receipts, activation data and weights were intact. Development commands are reconstructed from the actual receipts and launch identities. Their recorded order is authoritative.
* The random horizontal slot field was unused by the dial and orbit renderers. Older auxiliary slot histograms in symbols.json and the per-arm aggregate records for these two families therefore do not describe the screen. Use the actual physical positions recovered from the PNGs. No correct answer, axis, pair or eligibility score changed.
* The older auxiliary L2 and maximum of the native attention-output **input** for lens35 and signed31 and their shams used an unnormalized Hadamard transform. Divide those fields by 128. Corrected physical L2 values for the two active edits are 0.5554 and 0.6299. The corrected values and raw-times-gate check are in querypath.json. This does not affect the Q estimates, projection outputs, endpoint, BF16 product check or selection.
* During readback work, a few lines defining Agenda and Mixer in the shared desktop renderer were visible. They are recorded as development context in the audit. No instance, key, screenshot or score from a sealed desktop split was accessed. No stored independent result was used to choose another program.
* Internal captures are development measurements. There were no instrumented hidden-state measurements of the independent families. Local K,V simulations are subject to runtime, cache and intervening-token differences. No numerical alignment, including the very high local cosine, promises transfer. Sample size in independent families and the single sham orientation per program further limit inference.

<a id="s9"></a>

## 9 · What to test next, in order

1. **Distinguish a late binding operation from a late choice readout.** This has the strongest new mechanistic support. Hold the physical bearing fixed while changing the number and slot. Use unfamiliar asymmetric shapes, balanced codebooks and actual Q,K,V captures on a matched runtime. Compare reciprocal swaps of B35 H5, H12 and the complement on the B31-only program, including the gate and raw read separately. A number readout that tracks errors but whose substitution barely moves decisions is a poor editing target. The measured B23 trajectory already provides a control. Demand prospective transfer to other symbols.
2. **Find a source feature with a stable frame and little shared preference.** Directly test the transformation law under physical turns and reflections, across unfamiliar shapes, before installing another product. Use source estimates available on one request. Family centering or paired views are diagnostic targets only. Require improvement in both the weaker command margin and both-correct accuracy, along with preserved recognition and low nuisance response. A stable readout of sign alone is inadequate.
3. **Test whether both B31 readers have the right values to retrieve.** The unserved [query shift](DIRECTION.md) is the most concrete follow-up. Capture natural K,V and gated reads on independently drawn numbered shapes. Separate image and suffix by reciprocal swaps. Require an increase in actual joint command accuracy beyond multiple shams and conversion. Reject this route if the effect requires grafting in arrow contexts or if it only increases projection magnitude.
4. **Reduce unintended effects with a smaller, native-format program.** Use conversion-only and deletion-only controls, test early rows and nonspatial terminal anchors, then run the strict coding and completion checks. The native B23 experiment shows feasibility and little gain. Pursue this after a better mechanism demonstrates a reason to expect transfer.
5. **Reconsider a checkpoint transplant only with a real differential.** The original parents agreed on the initial discovery choices, and the measured shared-down entries were identical. A transplant could be justified by reproducible, counterbalanced behavioral complementarity in a new development set and an actual donor computation. A blind weight mixture has little support from this study.

The continuation brief preserves the decisive counterexamples. The immediate research asset is a reversible product that can be installed, measured and removed exactly, together with a set of conditions under which its local success ceases to predict the model's behavior.
