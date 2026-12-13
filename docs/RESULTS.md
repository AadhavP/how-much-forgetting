# Results and interpretation

[Overview](../README.md) · [Method](USAGE.md) · [Reproduction map](REPRODUCE.md)

**Question.** How much must a final projection change to recover old decisions under different definitions of preservation? We distinguish a minimum on a set of known cases from performance on unseen requests. The benchmark evaluates simulated tool selection and short exact greedy completions. It does not run account operations or measure end-user utility.

## 1. Cost on a known panel

A SmolLM2-135M model routes English requests to eight tools through its own vocabulary. A Spanish update breaks 25 of 165 formerly correct English decisions. We require one matrix to restore all 165. We add Spanish requests in nested panels and keep either the updated MLP contributions or the updated winning tool IDs fixed. The protected set includes errors. This analysis uses test inputs and labels directly.

![Correction norms as more Spanish decisions are protected](cost_curve.png)

| Protected Spanish rows | State preservation | Choice preservation |
| ---: | ---: | ---: |
| 0 | 1.95% | 1.95% |
| 576 | 34.12% | 2.87% |
| 1,280 | 114.25% | 3.53% |
| 1,524 | 1,086.27% | 3.67% |
| 1,536 | Full measured rank | 3.67% |
| 1,600 | Full measured rank | 3.67% |

Percentages use the original update's Frobenius norm as denominator. When the protected inputs have full column rank, the only correction annihilating all those rows is zero. The intermediate numerical transition is sensitive to conditioning and row order. The refined grid and choice comparison were follow-ups. The last choice-preserving solution kept all 1,600 measured decisions after rounding yet individual tool scores moved by as much as 2.57. See [archived bounds](../reference/capacity.json).

## 2. Transfer to held requests

Each CLINC150 domain has an old model with four services, then adds four more. The two competing optimizations use the same up to eight successful old and eight successful new validation calls. Three SmolLM panels had fewer eligible calls. Each domain has 64 old and 64 new test requests. We count old calls that were correct before the update and remain correct. The new denominator includes all requests.

| Method | SmolLM2 old / 287 | New / 640 | Qwen2.5 old / 593 | New / 640 |
| --- | ---: | ---: | ---: | ---: |
| New tasks only | 0 | 318 | 78 | 604 |
| Keep new states | 37 | 445 | 160 | 605 |
| Keep new choices | 122 | 504 | 326 | 587 |
| Joint regression on identical cases | 180 | 307 | 495 | 568 |

![Held old and new differences across model and domain](transfer.png)

Relative to the new-task model, choice preservation lost 35 previously correct new calls and gained 221 on SmolLM2. Qwen lost 26 and gained nine. State preservation lost seven and gained 134 on SmolLM2, and lost one and gained two on Qwen. Joint regression retained more old calls in aggregate. A smaller correction does not by itself decide which model to release.

This comparison was designed after seeing earlier results. The two families share domains and test prompts. Treat the 19 evaluable comparisons as paired descriptions. There is no independent estimate of deployment benefit or population-level confidence interval. [SmolLM2 counts](../reference/smol.json) · [Qwen2.5 counts](../reference/qwen.json)

## 3. Where the generated call breaks

The wider benchmark has twenty releases per family. Each incumbent receives one same-domain and one distant-domain update. Each side has 640 unique requests used twice. The old buffer contains 64 intent-balanced prompts. Prompt-only repair matches old residuals at the last input position. Full rehearsal follows the old model's greedy answer up to a closing parenthesis, end token or ten tokens, including wrong answers.

![First failure location on previously correct full calls](call_outcomes.png)

Among 574 old SmolLM2 successes, prompt-only repair got 496 first tokens right but completed just 71 calls. Rehearsing generated answers retained 432. On Qwen the corresponding counts were 1,156 first tokens, 565 calls and 1,135 calls out of 1,186. Joint labeled replay retained 460 and 1,146. The generated approach needs more forward computation than prompt-only repair.

Prompt-only forecasts were frozen before held scoring in each family. Projected activation coverage gave Spearman correlations of −0.127 and 0.212 with net recovery. A labeled preview after fitting gave 0.838 and 0.948. These data do not establish a transferable pre-repair predictor. Generated rehearsal followed inspection of SmolLM2 outcomes. Joint replay controls and the failure decomposition are exploratory. [SmolLM2 counts and estimates](../reference/smol_calls.json) · [Qwen2.5 counts and estimates](../reference/qwen_calls.json)

## 4. A required argument and two updated blocks

On 60 unused services, SmolLM2 must include a synthetic profile number. The same ten incumbents and 480 requests per side are paired across update placements. Only 129 old calls were correct initially. One domain had zero old successes and failed to acquire new calls.

| Method | Last block old / 129 | New / 480 | Two blocks old / 129 | New / 480 |
| --- | ---: | ---: | ---: | ---: |
| Specialist | 0 | 247 | 0 | 260 |
| First position | 4 | 232 | 9 | 236 |
| One sampled position per answer | 29 | 247 | 20 | 252 |
| All generated positions | 56 | 243 | 62 | 245 |
| Joint labeled replay | 86 | 247 | 90 | 245 |

The edit still repairs only the final projection. The sampled-position control matches the regression row count of the first-position repair while requiring generation. Labeled replay is stronger in both placements. The [profile reference](../reference/profile.json) uses integer counts for tied preview ranks. This study changes arguments, model fitting and task labels together, so a difference across studies cannot be attributed to one factor.

## What is still open

A minimum over designated prefix rows is a guarantee only under the stipulated equations, margins and numerical tolerance. Neither deployment-scale generalization nor a better release rule than tuned replay has been established. Architecture, tokenizer, pretraining and scale vary together. The stress tests use controlled parameter updates. Replication with independently trained adapters, fresh task families and a prespecified acceptable rate of regressions is still needed.
