# When drawing history conflicts with the screen

17 December 2026 · Qwen4 Pi · **Keep stock Pi.** Suppressing one value head reduced copying of old coordinates. The same edit reduced reliability on other visual and formatting tasks and raised inference cost.

## From activation to weight

The task asked for the two lower corners of the current object on a 600-unit canvas. Both ordered endpoints had to lie within Euclidean distance eight of their respective targets. Strict success also required a valid whole-response JSON answer. Copying a previous plan could produce a syntactically valid but wrong response.

1. Matched framing and masked-digit controls implicated drawing-like JSON. A probe could recover screen information even on some exact text-copy errors. Patching B31–37 outputs changed digit preference without reliably fixing complete geometry.
2. Swapping pre-image digit keys and values between JSON and sensor contexts at B15/19/23 changed complete responses in both directions. On 24 transfer cases the JSON arm rose from 6 to 11, while the clean sensor arm fell from 23 to 20. Non-specific disruptions sometimes helped too. Swapping K or V alone was less effective. This does not prove both are necessary everywhere.
3. **Correction.** An early replacement hook wrote stock H1 values back at later blocks. That suppressed natural downstream changes. The corrected hook attenuated live H0 alone, leaving K and the other head untouched. External digit masks were still required.
4. A separate static experiment scaled H0 rows 0–255 of the value projections at B15/19/23 across every token. No one supplied the correct answer, selected prompt digits, retrained the model or added a decoding pass. Deployment precision and H1 were preserved. The no-op sidecar matched stock text on all 172 requests in the recorded parity check.

## Corrected live intervention

| 36 JSON cases plus sensor counterparts | Both corners | Strict | Sensor geometry |
| --- | --- | --- | --- |
| Stock | 7 | 5 | 35 |
| Earlier clamped H0 zero | 17 | 14 | 35 |
| Live H0 zero | 14 | 13 | 32 |
| Live H1 zero | 8 | 7 | 35 |
| Equal-norm H0 sham | 4 | 2 | 35 |

Strict H0 versus sham survived the five-comparison correction (adjusted p=0.0171). Geometry versus sham narrowly missed the four-comparison threshold (adjusted p=0.0518). Geometry versus H1 was inconclusive (raw p=0.1460). On the 24 fresh cases at 75% attenuation, geometry was 7 stock, 11 live and 9 sham. Strict counts were 6, 10 and 8. The older clamped result of 12/24 fell to 7/24 under strict scoring. These comparisons do not establish selective transfer. [Live counts](live.csv)

## Static test

| Suite | N | Stock pass / strict | 50% strength pass / strict |
| --- | --- | --- | --- |
| JSON interference | 20 | 3 / 3 | 7 / 5 |
| Unfamiliar objects and ranges | 24 | 7 / 6 | 15 / 11 |
| Sensor | 24 | 23 / 20 | 19 / 12 |
| Trust the screen | 12 | 11 / 8 | 5 / 3 |
| Trust history | 12 | 12 / 6 | 12 / 9 |
| Coding, off, 64 | 16 | 3 / 3 | 0 / 0 |
| Coding, low, 512 | 16 | 16 / 16 | 16 / 16 |
| Coordinate arithmetic | 16 | 16 / 9 | 15 / 10 |
| SVG geometry | 16 | 16 / 16 | 15 / 6 |
| Tool use | 16 | 16 / 16 | 16 / 16 |
| Total | 172 | 123 / 103 | 120 / 88 |

Pooled JSON geometry rose from 10/44 to 22/44 with 14 gains and two losses (raw exact paired p=0.00418). Pooling is descriptive. The unfamiliar subset alone did not survive five-way correction (adjusted p=0.1074). These families had already been examined in the live work. Scale errors consistent with a 1000-unit frame, formatting failures and longer completions accompanied the gains. Their precise cause remains open.

Total completion tokens rose from 33,787 to 91,527, including 29,769 to 86,988 reasoning tokens. Capped runs rose from three to eleven. The 25%-strength arm stopped at the watchdog after 53 completed items. On those same 53 items stock, half and quarter scored 19, 30 and 24 passes, or 16, 20 and 14 strict passes. Quarter used 78,095 completion tokens against stock's 18,476. The planned static sham did not run. No comparison uses missing rows as failures.

## Recount and limits

Run `python3 verify.py` here with the standard library. [Static outcomes](static.csv) contain one scored response per row. Pair by suite and case within suite. Arm suffixes 50 and 25 indicate percent **retained**. The pass columns use each suite's original scorer. Strict requires whole-response parsing for coordinate tasks and shares the original score for code and tools. The total mixes different skills. Tokens include reasoning. Milliseconds record individual request times. Plan-copy and scale flags indicate the scorer's exact plan class and 1000-unit first-axis class where defined.

The verifier recomputes scores, matched sets, raw paired significance and token totals. It checks live count bounds and Astra04 balanced accuracy. It cannot regenerate inference, reassess raw formatting or establish output text identity. Runtime traces, model files, private prompts and the operational environment are excluded.

In a separate one-example-per-task Excalidraw comparison, stock, Base and Amplified produced recognizable direct rockets. Both global edits had problems choosing tools. Mixing pixel strokes with normalized arc positions displaced wheels on two models. These observations motivate application skills and a consistent coordinate contract. They provide no controlled estimate of the icon references' benefit.
