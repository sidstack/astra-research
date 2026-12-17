# Can the same heads read a direction and answer with a number?

[Study overview](README.md) · Public results edition. References to internal runs, tools and source files describe the original study. This edition omits private data and operational material.

**Astra05 · E57–E64 · exploratory follow-up**
[Report](REPORT.md#s6)

There is a strong direction signal in two adjacent attention heads on conventional arrows. In a local calculation, one rank-one change to the query projection makes that signal much stronger when the answer has to be a number. **The new change has no model-answer evaluation.** Nine of 32 extra random controls at least match its number of correctly decoded internal headings. Its strongest evidence is the increase in signed margin. The independent trial of the earlier B23 product remains conclusive for the promotion decision.

All analyses here occurred **after** the independent decision. They use the earlier development measurements on Pi. No new actor requests, selection scores, or changes to an existing candidate. The main runtime in this follow-up is the O plus down conversion. A second calculation uses the actual inputs to the BF16 Q projection on the q31rt control, with approximate context. These profiles and the lead's 53-entry conversion are distinct. The words *target*, *issued* and *readout* refer to three different things throughout — the correct bearing, what the model actually said, and the result of a fixed linear diagnostic on a hidden vector.

## 1 · Test the strongest rescue of a weak internal signal

Perhaps every layout defines its own internal coordinates. If so, a common direction template could miss a competent computation. I compared each coded turn to the recognition activations of the same display with the source physically rotated. This diagnostic uses extra inputs unavailable during single-request inference. Let R(s) be the recognition vector at heading s, U(s,k) the turn vector at sign k, and let indices increase clockwise modulo four.

    A(s) = [R(s+1) − R(s−1)] / 2
    Y(s) = [U(s,+) − U(s,−) − U(s+2,+) + U(s+2,−)] / 4

A true turn into the recognition representation has Y = A. Arbitrary source effects alone and command effects alone disappear. A and Y each have two opposite pairs of rows. The layout-specific two-axis fit below even allows the axes to mix. It is an upper bound on the fraction of measured Y energy explainable by that linear span, conditional on this representation and the four observations. No conclusion about nonlinear computation follows.

At block 31 head 5, the pooled cosine is **+0.200 on 16 arrow layouts and +0.029 on 32 other layouts**. It is positive on 16/16 and 17/32 respectively. Allowing a separate two-axis map per layout puts 11.0% and 6.0% of Y energy in the recognition span. The four layouts in a counterbalanced block separate physical bearing, printed number and card position for an additive code. A complete common frame for other symbols did not emerge from using each board's own recognition states.

![Within-board geometry and role contrasts](figures/frames.png)

### Does a correct direction survive after accounting for the answer?

In E58 I used the first-token log masses of the four actual choices to construct a score-weighted recognition field. All four were available on each of 384 turns. I estimated recognition templates by role using other whole blocks of the same style, then used the known board key for measurement. At each site a single scalar projection removes the component shared with the competing field.

* For the bearing template of B31 H5, partial cosine of the measured field with the correct turn given the output field was **+0.454 on arrow layouts and +0.004 on other layouts**. Replacing log masses with issued one-hot choices gives +0.512 and +0.007.
* For the number template of B35 H12, the reverse question is revealing. Partial cosine with the output given the correct turn was +0.304 and +0.252. Both remain positive with one-hot choices. For B35 H5 the arrow estimate falls from +0.280 to −0.084 with that substitution. A readout of the score vector and a readout of its winner need not agree.

This is a partial association, conditional on a particular measurement of output. It cannot separate a cause from a correlated process. The contrasts use the layout and both instructions. The next diagnostic drops that information.

[Output plot](figures/output_field.png)

## 2 · What can one head recover on one request?

Center the four **training** class means and normalize each. Score an individual attention head's post-gate vector against those four unit directions. Do not center on the test layout or supply the card key. The readout returns a physical heading. Selecting the printed number would require solving another problem.

I took all 80 heads available in five blocks. A fixed basis from 96 direct, unturned arrow and disk requests gave the following at B31. The cases are grouped by layout. The direct examples cover four further design families. The two sets of numbered non-arrow symbols each contain two families.

| Task | Layouts | Actual answers | H5 | H6 | Mean of both cosine scores |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct turns, four additional styles | 32 | 244/256 | 254 | 254 | 254 |
| Name direction on the arrow board | 4 | 30/32 | 31 | 31 | 31 |
| Identify number on those same images | 4 | 16/32 | 30 | 25 | 28 |
| Identify number on further arrow boards | 12 | 58/96 | 88 | 74 | 84 |
| Spoke and badge cards | 16 | 66/128 | 70 | 58 | 69 |
| Fan and taper cards | 16 | 64/128 | 57 | 57 | 61 |

Changing the training prototypes to numbered arrow recognition gives H5 252/256 on direct turns and 66 and 55 of 128 on the two card panels. With the direct basis, the site with the best spoke/badge turn readout is H5. Its partial cosine falls from +0.218 to +0.041 on fan/taper. In an exploratory check over eight blocks, 17 of 256 sign patterns reach the observed peak across 80 heads for the pooled partial association. With the other basis, 62 of 256 do. The sign symmetry is unproven and this survey followed extensive development work. Neither calculation is a confirmatory probability of generalization.

![All surveyed heads and sets](figures/bearing_search.png)

### Inspecting every direct mistake

The 12 errors come from 10 layouts. Eleven used a compass letter, one a word. Alphabet, prompt and layout were not independently randomized. The model answered every direct recognition input correctly. H5 recovered 10 missed turns. A different probe that learns only from recognition on the other three direct styles using the same alphabet gave 254/256 at the **whole projected B31 attention output**. On 11/12 errors its margin favored the goal over the issued direction. That figure was 8/12 at B35 output, 9/12 after B35 and 5/12 at the final representation. These sites use different templates. This pattern does not establish a causal moment when information disappears.

![All twelve incorrect direct decisions and readouts](figures/direct_errors.png)

Case values · [Comparison across layers](figures/direct_sites.png) and data · Method · Individual projections

For the whole output, the FP64 sum of per-head matrix contributions had relative error 0.00166 at B31 and 0.00165 at B35. Rounding the reconstruction to BF16 reduced the errors to 0.000064 and 0.000069. There were still 347 and 357 unequal elements out of 786,432 respectively. The partition keeps the measured rounding remainder.

## 3 · A pair of related readers

H5 and H6 share keys and values. On 256 direct trials they gave the same heading on 255, failing on the same two. Both recovered 126/128 complete pairs compared with 117 for the model. Each of the two projected contributions was positive on every one of the 32 direct layouts. The cosine of their signed vectors is 0.956 before projection and 0.596 after their separate O columns. Their directions are similar enough to reinforce one another, with little error complementarity here.

Use the unit difference of opposite projected recognition prototypes for each desired turn. The physical signal is the mean dot product of Y with these unit vectors. The measured B31 output on the four direct styles is **5.746 units**. H5 contributes 2.598, H6 contributes 3.106, and the other 14 heads sum to 0.042. Small total contributions can hide cancellation. A separate, earlier residual basis gives 0.349, 0.245 and −0.051. Signal size depends on the reference. The units are distances along a recognition direction in the residual vector.

On the exact same 16 arrow images, switching from reporting direction to choosing a number drops the B31 projection from **5.190 to 1.518**. It drops on each layout. The corresponding projections on further numbered arrow layouts, spoke/badge and fan/taper are 1.456, 0.178 and 0.016. Only the first comparison holds the pixels fixed. It still changes multiple parts of the instruction.

![Shared heads and same-image signal](figures/parallel_heads.png)

## 4 · Does the query pick up a direction already in the context?

E62 uses measured raw attention Y₀ and sigmoid gate G for the local identity X = G ⊙ Y₀. Y₀ denotes a pre-gate vector. Y above denotes a contrast across commands and sources. For number D and word W, split the difference as

    ΔX = (G_W−G_D) ⊙ (Y₀_W+Y₀_D)/2
       + (G_W+G_D)/2 ⊙ (Y₀_W−Y₀_D) + ε

On W, only the last head's gate was directly logged. Reconstruct both gates from the actual inputs and the query matrix, and repeat with the elementwise gated/raw ratio. Replayed post-gate vectors differ by about 0.23% RMS. To estimate the query term in the second line, substitute W's observed, position-aligned query for D's with all pre-cache D keys and values fixed. This calculation reproduces D at 1.521 vs measured 1.518. It cannot reproduce the full W context, which was never captured.

The +3.672 gain across all B31 heads divides into +0.323 from gate, +1.797 from query on fixed D context, +1.551 unresolved, and about +0.002 in reconstruction and rounding. The same terms from the ratio estimate are +0.324, +1.797, +1.551. At B35, +0.581 of +0.708 is unresolved. That remainder includes changed values and keys, their interaction with the query, and numerical mismatch. A single-context swap gives no unique causal allocation to these terms.

**The key control is the opposite command.** Using just the word query gives 3.264. Using the word query for the *opposite sign on the same picture* gives 3.071, still much higher than 1.521. Gate alone gives 1.718. The direction of the response can be supplied by the context, while the query changes its strength. This motivated testing a single direction-blind shift.

![Query and gate substitutions](figures/read_strength.png)

## 5 · A new offline weight prototype

I constructed two reversible RAD2 overlays separate from the 14 live candidates. They have **never been served**. Both replace the B31 query-and-gate matrix at BF16 precision. The proper no-edit control is q31rt. The only additional differences are the 512 raw query rows of heads 5 and 6.

1. Fit a scalar aᵀx to one on 224 coded turn prompts. Penalize its activity on image, text, suffix, recognition, direct and anchor states. Solve by a single FP64 ridge system with λ = 0.002. No heading, sign or label appears in the target.
2. On each training picture take the raw pre-normalization query difference for naming the direction versus choosing the number. Average over headings and both signs. Stack the two heads' means to form b. Request ΔW = b aᵀ. Construct the sham by rotating b within each head to a random orthogonal direction of equal length.
3. Quantize W + ΔW to BF16. Read it back and verify every row of the overlay. Quantization gives a perturbation close to rank one, without a post-rounding rank guarantee. The full-data weight change has cosine 0.999879 to its request, magnitude 10.56% of those rows and sham/active norm ratio 0.999992. This is a substantial change to two heads.

The held-layout result uses **four different fits** for b. The pooled shifts from the other three layouts align at cosine 0.901–0.958 with that of the omitted layout. Cosine of the raw query displacement with its requested rank-one change on q31rt inputs is 0.999997. The stored prototype uses all four boards. It is in sample. No independent evaluation used either form.

### What the numbers actually measure

The first row of contexts below uses O-plus-down inputs, measured gates and full pre-cache K,V. The second substitutes q31rt inputs and gates but still borrows K,V and the physical readout from the earlier profile. Both use the BF16 query weights. The projected signal is the **sum over H5 and H6 only**, using those same four discovery boards. Neither row is a new live response.

| Inputs for local calculation | No edit | Held active | Held sham | Reversed | All-board active | All-board sham |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier conversion | 1.410 | 3.175 | 0.646 | 0.090 | 3.192 | 0.349 |
| q31rt, context proxy | 1.629 | 3.311 | 0.794 | 0.177 | 3.322 | 0.472 |

In the second row H5 and H6 add 0.457 and 1.224. The four layout changes are +1.291, +2.003, +1.751 and +1.681. Applying the mean unscaled by the fitted scalar gives 3.331. Giving each example its own raw shift gives 3.053. A distinct live B31 query program (signed31) provides a calibration for H6. Its projected effect was estimated at +0.1062 vs +0.1057 measured. The vector cosine was 0.953 with substantial relative error of 0.327. The matched sham had +0.0033 vs −0.0005. No analogous live query change was measured on H5. This check supports using the proxy cautiously.

![Query prototype and controls](figures/query_mode.png)

### A stronger projection gives only one additional correct readout

With the two normalized head scores averaged on q31rt inputs, 29/32 become 30/32 (+2, −1). Complete pairs go from 13/16 to 15/16. Cosine margin against the strongest competing direction rises from 0.325 to 0.487 and increases for both commands. H5 stays at 30/32 while H6 rises from 26 to 29. Recognition remains weak in this readout, unchanged at 7/16. The earlier profile gives 28→30 turns and 12→15 pairs. No change in actual answers can be inferred.

An additional 32 orthogonal controls, with post-rounding norms within 0.006% of the active shifts in every fold, give signed projections of 0.929–1.912 and mean margins of 0.214–0.357 on q31rt inputs. **Nine controls equal or beat the active readout count. Two equal or beat its pair count.** None reaches the active signed projection or margin. The controls share data and computation. They give a reference for orientation, without creating additional independent layouts.

### Where does the additional signal come from?

The source half contributes +0.724, digit region +0.562, post-image suffix +0.364, option glyphs +0.031 and prefix about +0.002. The shifts are additive components of softmax-weighted, gated values. They are not deletion effects. Mean mass on digits **falls** by 15.5 and 23.2 percentage points at H5 and H6 while their contributions increase. Examining attention mass alone would have suggested the wrong direction.

The scalar averages 0.923 and 0.933 on fan and taper donor queries, versus 0.136–0.186 on four direct styles. In a synthetic cross, I paired 64 queries per style with each of the four recorded arrow contexts matched by sign and source. With the stored overlay, fan donor queries move from 1.053 to 2.224 and taper from 1.036 to 2.552. The actual natural signal on these two card styles was tiny. This cross keeps the very arrow values that may contain the missing answer. It shows a query's response to a different context and gives **no evidence of better performance on fan or taper images**.

![Region contributions and cross-context query effects](figures/query_check.png)

## What would change the conclusion?

A new study could measure this query edit with the exact conversion, unedited parent and multiple shams, capturing all positions on unfamiliar coded shapes. Measure both the gate and its ungated values. First establish that the desired direction exists on those natural inputs. Require transfer of the signed effect to actual decisions in both directions on the same pictures. Then test preservation and independent families under a separate lock. A larger local cosine, a successful donor swap or another improvement on four arrow boards alone is insufficient.
