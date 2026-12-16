# Methods for checking how a visual state becomes an action

These are methods from this development study. Reuse its data and code only with explicit authorization. A fresh independent study needs new hypotheses and examples. The [protocol](protocol.md), [time-ordered notes](ledger.md) and [report](../REPORT.md) distinguish prospective decisions from exploratory analyses.

## READ · isolate the operation

**Separate the screen from the question.** Vary the requested identity at fixed pixels, the selected identity at fixed words and the save indicator at fixed selection. Include a wrong choice that is already saved. Check whether changing one factor affects the very same pixels under the other factor. Match token positions or restrict a raw exchange to genuinely aligned inputs. Keep a layout, its states and both exchange directions together in all sample counts and resampling.

For the four states, use signs \(s\) for saved and \(m\) for match. At a fixed read, decompose the representation exactly as

\[
x_{sm}=\bar{x}+sS+mM+smI,\qquad I=\frac14\sum_{s,m} sm\,x_{sm}.
\]

The interaction \(4I\) measures how much the effect of saving depends on matching. It can arise before or inside a receiver. Use clean versus pending and clean versus wrong saved as two additional differences. Their normalized sum and difference are orthogonal if both exist. An effective probe for the sum can have very little power to distinguish the errors. For several nonorthogonal mean contrasts stored as rows of \(U\), solve \((UU^\top)P=U\) and check conditioning. Preserve the orthogonal residual. Report both ordering and crossing a midpoint fixed on a different application.

[Four-state coordinates](status_geometry.py) · [Common and distinct components](value_split.py) · [Midpoint tests](wording.py)

**Check what a head can write.** In grouped-query attention, multiple heads use the same values. For head \(h\), the linear map from a value to a scalar answer contrast at fixed gains has row

\[
l_h^\top = r^\top D W_{O,h} H \operatorname{diag}(f_h).
\]

Here \(r\) is the difference of output rows, \(D\) combines the four-stream injection and final read coefficients, \(H\) maps into the stored Hadamard basis, and \(f_h\) is the actual sigmoid gate. Check the head sum against the measured coded input and record the rounding terms. Vary one of mass, value, gate and output block at a time in the calculation. If shared values give opposing signs under different output blocks, high attention alone cannot identify the useful receiver. Raw projections at different depths need separate calibration.

[Projection decoding](attention_gate.py) · [Grouped readers](shared_value.py) · [Coded columns](residual_transport.py)

## FIX · test the proposed route

**Separate content from routing.** For any paired forward passes use \(\Delta(pV)=\bar p\,\Delta V+\Delta p\,\bar V\), with bars denoting arithmetic midpoints. The first term is the mean of two value substitutions with queries and keys held at each endpoint. To split the second term at one head, let \(p_i\) denote each softmax probability, \(v_i\) the scalar projection of its value and

\[
L_i=\frac{\Delta p_i}{\Delta\log p_i}, \qquad a=\frac{\sum_i L_i\bar v_i}{\sum_i L_i}.
\]

Use the continuous limit when the denominator vanishes. The probability contribution to the signed read is

\[
\sum_i L_i(\bar v_i-a)\frac{\Delta q^\top\bar k_i+\bar q^\top\Delta k_i}{\sqrt d}.
\]

The centering cancels the common log normalizer. Check both the total and sensitivity to allocating centering over positions. A large key contribution locates a change at that input. Its origin may be several layers earlier. A cue log ratio cancels the softmax denominator, but absolute attention also depends on the remaining keys. When the final query changes, the same token's key and value may change as well. Explicitly test their omission against a recorded intervention.

[Signed decomposition](signed_attention.py) · [Position sensitivity](status_sources.py) · [Terminal key and value check](self_attention.py)

**Check a recurrent state without materializing the whole history.** For decay \(a_t\), key \(k_t\), update strength \(b_t\) and column value \(v_t\), the measured recurrence has form

\[
S_t=a_t S_{t-1}(I-b_t k_tk_t^\top)+b_t v_tk_t^\top.
\]

Start with the final scaled query \(u\) and walk backwards. The coefficient transported from the current value is \(w_t=b_t k_t^\top u\). Continue with \(u\leftarrow a_t(u-w_t k_t)\). Check the sum of weighted values against the recorded read, including key grouping and chunk resets. A recent token can carry information it acquired from the image much earlier.

[Contraction and direct oracle](recurrent.py) · [Paired state changes](recurrent_route.py)

**Test downstream use.** Exchange measured components in both directions, include a self exchange and record the response on later inputs and the actual terminal preference. Compare the same applied perturbation under frozen later updates, a matched random direction where available, and the full change. A difference from the frozen calculation leaves an unassigned response. It does not identify a unique downstream path. Never promote a probe score, a changed margin or a syntactically repaired response to native task success.

## WRITE · test a persistent hypothesis

For an input change \(d\), protected rows \(A\) and positive definite cost \(C\), minimize \(r^\top Cr\) subject to \(Ar=0\) and \(d^\top r=1\). With orthonormal null basis \(N\), take \(z=N(N^\top CN)^{-1}N^\top d\), then \(r=z/(d^\top z)\). Verify the optimum independently with the Lagrange multiplier equations. Reject rank or feasibility failures. The tested rank-one construction was \(\Delta W=(Wd)r^\top\) in the actual encoded-input basis. Its control retained the same \(r\) and rotated the output orthogonally with equal norm.

Check the unchanged export, group scales, signed code bounds, rounding, saturation, protected inputs and observed live projection. A successful arithmetic match can coexist with failed behavioral transfer. In this study the control and targeted update gained the same task. All edits were rejected.

[Locked specification](supplement.md) · [Fit and byte verification](check_programs.py) · [Independent code verification](realize.py) · [Behavioral gates](supp_eval.py)
