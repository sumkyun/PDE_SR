# Multimodal sampler pilot: text-only vs image feedback, 50 iterations

- Date: 2026-06-26 (Asia/Seoul)
- Problem: `ID_01`, `dim=2`, `num_equations=1`, `evolution_num=50`
- Model: `google/gemini-2.5-flash-lite` via the configured OpenRouter/OpenAI-compatible API
- Text-only run: `logs/ID_01/google_gemini-2.5-flash-lite/desc_de_20260626_182356`
- Image-feedback run: `logs/ID_01/google_gemini-2.5-flash-lite/desc_de_20260626_182844`
- Machine-readable comparison: `.omx/reports/multimodal_image_vs_text_50iter_comparison.json`

## Experiment contract

Two arms used the same problem/model/evaluator settings. The only intended difference was sampler visual input:

1. **Text-only baseline**: `--sampler_feedback_image_mode none`; no sampler images attached.
2. **Multimodal feedback arm**: first call attaches the train-only observed-u heatmap
   `data/benchmarks/multimodal_sampler_images/legacy_2d_train_heatmaps/ID_01_train_u_heatmap.png`.
   From iteration 2 onward each sampler call attaches the same observed-u image plus a generated
   `best_f_xt_heatmap` for the current best candidate.

Important boundary: `best_f_xt_heatmap` is **candidate-derived**, not ground truth. It renders the current best candidate f on the train `(t, x0)` grid. The current search space still outputs f as functions such as `f(x0, x1, params)`; for candidates that ignore `t/x1`, the heatmap can be constant along the time axis. This experiment therefore tests whether visual context helps this LLM-guided sampler, not whether the system has become a true arbitrary `f(x,t)` discoverer.

## Validation summary

| Check | Text-only | Image-feedback |
|---|---:|---:|
| Process exit | 0 | 0 |
| Iteration JSON count | 50 | 50 |
| Final report exists | yes | yes |
| Successful-iteration image attachments | 0 | 99 |
| Image provenance violations | 0 | 0 |
| Feedback PNG files | 0 | 49 |
| Feedback manifest records | n/a | 56 |

Image provenance details: image arm iteration 1 had exactly one `observed_u` image; iterations 2-50 had two images, `observed_u` + `best_f_xt_heatmap`. PNG signatures checked clean. The manifest has 56 rendered records but 49 unique PNG files because sampler retries can render/record repeated candidate-feedback attempts for the same iteration.

## Main metric results

| Metric | Text-only | Image-feedback | Image - Text |
|---|---:|---:|---:|
| x0_t best train MSE | 0.114620562441 | 0.114620562441 | 0 |
| x0_t best iteration | 15 | 4 | -11 |
| x1_t best train MSE | 0.0023479875173 | 0.0023479875173 | 0 |
| x1_t best iteration | 1 | 1 | 0 |
| NMSE OOD | 0.000140550663499 | 0.000140550663499 | 0 |
| NMSE final t | 0.000160145374549 | 0.000160145374549 | 0 |

Final discovered expression was identical in both arms:

```text
x0_t = 2.6940054856·sin(πx0) + 5.0021847280·cos(πx0) - 3.4044283818·sin(2πx0) - 0.7295937146·cos(3πx0) - 1.5311336615; x1_t = 1.3907530209
```

## Convergence/cost observations

| Observation | Text-only | Image-feedback | Interpretation |
|---|---:|---:|---|
| x0_t MSE after iteration 1 | 2.81391386395 | 0.695206388365 | Image arm started much closer; ratio 0.247× of text MSE. |
| Iteration where final x0_t best first appeared | 15 | 4 | Image arm reached the same final x0_t form 11 iterations earlier. |
| Successful-call input tokens | 37058 | 69466 | Image arm used +32408 input tokens. |
| Successful-call output tokens | 15605 | 15930 | Outputs were similar. |
| Iteration wall-time sum | 149.938103104s | 212.248709709s | Image arm took +62.310606605s. |
| Sampler wall-time sum | 84.832994371s | 134.581353616s | Most extra time came from sampler/API calls. |
| Sampler parse retry errors in logs | 1 | 7 | Image arm had more malformed JSON retry events, but recovered and completed. |

## What the LLM outputs when images are attached

The image model did **not** return a free-form natural-language-only image caption. The sampler asked for a structured schema, and the response was parsed as JSON containing candidate terms plus short rationales. For example:

Text-only iteration 1 proposed terms:

```json
{
  "ode_pairs": [
    {
      "f": [
        {
          "term": "np.sin(np.pi*x0)",
          "reasoning": "Oscillatory behavior can be observed in many physical phenomena, and a simple sine wave is a good starting point."
        },
        {
          "term": "np.cos(2*np.pi*x0)",
          "reasoning": "Introducing a second harmonic can capture more complex spatial variations in the forcing term."
        },
        {
          "term": "1",
          "reasoning": "A constant forcing term is a simple yet potentially significant component that should be considered."
        }
      ],
      "pair_reasoning": "This system proposes a combination of oscillatory and constant forcing terms to capture potential spatial variations and a baseline forcing. The terms are chosen to be simple and common in physical models."
    }
  ]
}
```

Image iteration 1 proposed terms included visual reasoning such as peak/trough observations and chose a different second basis term:

```json
{
  "ode_pairs": [
    {
      "f": [
        {
          "term": "np.sin(np.pi*x0)",
          "reasoning": "The solution appears to have a sinusoidal shape in space, with a peak around x0=0.3 and a trough around x0=0.8."
        },
        {
          "term": "np.cos(np.pi*x0)",
          "reasoning": "Introducing a cosine term can capture other spatial variations that a sine term alone might miss."
        },
        {
          "term": "1",
          "reasoning": "A constant forcing term can account for a baseline shift in the solution."
        }
      ],
      "pair_reasoning": "This system proposes a combination of sinusoidal and constant forcing terms to capture the observed spatial variations and potential baseline shift in the solution."
    }
  ]
}
```

The code then converted these terms into executable candidate functions, optimized coefficients by the existing evaluator, and stored the best candidate. Thus the visual input changes the **candidate proposal distribution**; coefficient values are still obtained by numerical fitting, not directly read out of the image by the LLM.

## Answer to “is image better?”

For this single `ID_01` 50-iteration pilot:

- **Final quality:** no measurable final improvement. Both arms ended with the same best code, same optimized parameters, same train MSEs, and same `nmse_ood`/`nmse_final_t`.
- **Search speed:** image feedback looked helpful for convergence. It reached the final `x0_t` best at iteration 4, while text-only reached it at iteration 15. The first image call also produced a much lower initial `x0_t` MSE.
- **Cost/stability:** image feedback cost more input tokens and runtime and triggered more sampler JSON parse retries.

So the honest research conclusion is: **images helped early candidate selection/convergence in this one run, but did not improve the final answer; this is promising but not yet statistically meaningful.** Next research step should run multiple benchmark IDs/seeds and separate effects of (a) observed-u image only, (b) best-f image feedback only, and (c) both together.

## Artifacts

- Planning context: `.omx/context/multimodal-image-vs-text-50iter-fxt-20260626T085318Z.md`
- Plan: `.omx/plans/multimodal-image-vs-text-50iter-fxt-20260626T085318Z.md`
- Test spec: `.omx/specs/test-spec-multimodal-image-vs-text-50iter-fxt-20260626T085318Z.md`
- Preflight: `.omx/reports/multimodal_image_vs_text_50iter_preflight.json`
- Text-only validation: `.omx/reports/text_only_50iter_validation.json`
- Image validation: `.omx/reports/multimodal_feedback_50iter_validation.json`
- Comparison JSON: `.omx/reports/multimodal_image_vs_text_50iter_comparison.json`
