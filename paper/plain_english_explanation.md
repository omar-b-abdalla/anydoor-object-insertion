# Plain-English Explanation

A companion document to the paper `paper/main.pdf`, written for readers who have a CS background but no background in diffusion models. The goal is to explain what we did and what we found in language that prioritizes clarity over technical density.

## 1. What we tried to do

The starting question is concrete: given a photo of an object and a photo of a scene, can we paste the object into the scene so that it looks like it actually belongs there? Same lighting, plausible shadows, the right scale, the right pose. And critically: can we do this *without* training the model on that specific object first?

This task is called **zero-shot object insertion**. "Zero-shot" means the model has never seen that exact object during training; it has to generalize from what it learned about objects in general. Applications include e-commerce product mockups, design tools, dataset augmentation for downstream computer-vision training, and virtual try-on. The reason it's hard is that pasting an object correctly requires the model to simultaneously preserve the object's identity (so it still looks like *that specific* sloth plushie, not a generic plushie) while adapting its appearance to the new scene (lighting, perspective, partial occlusion).

Our project did not aim to build a new model from scratch. We took the dominant existing model and asked: where does it break, and why?

## 2. What AnyDoor is and why we chose it

**AnyDoor** (Chen et al., CVPR 2024) is the model we studied. At a high level it has two parallel pathways that feed into a diffusion-based image generator:

- An **identity pathway** that looks at the reference object and asks "what is this thing?" It uses a frozen vision encoder called DINOv2 to produce a feature vector that summarizes the object's identity.
- A **shape pathway** that looks at the same reference and asks "what is its silhouette and edge structure?" It computes a "high-frequency map" — essentially edge detection via a Sobel filter — to capture geometric detail.

Both pathways are then handed to a Stable-Diffusion-based image generator that paints the object into the target scene over 50 denoising steps. The generator is what's called a ControlLDM — a controlled latent diffusion model.

We chose AnyDoor as our subject because it was the dominant published baseline in zero-shot object insertion as of the time we started, its code was released openly, and most subsequent papers benchmarked against it. We did not invent AnyDoor. We treated it as a system to diagnose, not to redesign.

### 2.5 The benchmark we built (StressDoor)

To find AnyDoor's failure modes, we needed *hard* test cases. Existing benchmarks like DreamBench++ measure average performance across diverse cases — useful for ranking models, but bad at exposing where any single model breaks. We wanted the opposite: a benchmark deliberately stacked with cases AnyDoor would struggle on.

We built **StressDoor**: 100 cases, organized along five difficulty axes — occlusion (objects partially hidden), viewpoint (object photographed from a non-canonical angle), geometric (objects with thin or unusual structure), lighting (mismatched lighting between reference and scene), and fine-detail (small or texture-heavy objects). Twenty cases per axis.

The construction protocol used a vision-language model (Claude Sonnet 4.6) to draft candidate cases by inspecting reference-scene image pairs and proposing which difficulty axis each pair stressed. Every candidate was then reviewed by hand before being kept. Total VLM API cost: $5.28. The benchmark is documented in Appendix E of the paper.

## 3. What we discovered (the four findings, plain)

**Finding 1 — A preprocessing step inside AnyDoor silently destroys the input on 22% of hard cases.** Inside AnyDoor's shape pathway, before any edge detection happens, the reference object's mask is passed through a "morphological erosion" — an operation that shrinks the mask by removing pixels from its boundary. Specifically: a 5×5 erosion is applied twice. For thin objects (bicycle spokes, chair legs, narrow handles, heavily occluded objects), this erosion erases the mask entirely. The downstream edge map is then identically zero. The diffusion generator receives a zero conditioning signal on the shape pathway.

We verified this by running AnyDoor with the original Sobel edge map and again with a completely different edge map (a multi-scale Haar wavelet decomposition). On 22 out of 100 cases the rendered output was *byte-identical* — the same pixels down to the MD5 hash. Those 22 cases cannot be fixed by any change to the edge-map function. The mask is already gone before either function runs. This puts a hard ceiling on what any spatial-domain shape-pathway intervention can ever achieve on this benchmark: 78% reach, full stop.

**Finding 2 — The standard evaluation metric doesn't match what humans see.** The dominant metric in this field, IHT, is built on top of DINO-Score: cosine similarity between DINOv2 features of the inserted region and the reference object. We hand-checked nine intervention pairs by viewing the rendered images side-by-side at native resolution. Of the nine, zero showed unambiguously clear visible improvement, two showed marginal-to-clear improvement, six were sub-perceptual despite metric lifts as large as +0.171, and one showed visible scene transformation that did not correspond to clean object insertion. Across the verified pairs, a pattern emerged: cases where the baseline IHT was below approximately 0.3 produced metric improvements that were essentially invisible to the eye.

Why this happens: DINOv2 was trained for view-invariant patch-level discrimination, not pixel-level identity verification. An intervention can nudge the generation into a region of DINOv2 feature space that aligns with the reference embedding (because of color, texture, partial structure) without producing a recognizable rendering of the actual object. The metric reads a partial match; the eye sees nothing.

**Finding 3 — Combining two improvements gives less than their sum, and often hurts.** We ran two stacking experiments. In the first, we combined the DINO+CLIP fusion intervention with a CFG schedule (a way of varying classifier-free guidance over the 50 denoising steps). The expected combined gain was +0.032 if the two were additive; the measured gain was +0.015 — a population-mean additivity ratio of 0.47. In the second, we combined our LoRA viewpoint adapter with the CFG schedule. The expected gain was +0.019; the measured gain was +0.016, ratio 0.86 at the population level — but the per-case breakdown is what matters: 26 cases showed synergy, 11 showed saturation, and **63 of 100 cases showed destructive interference** (the stack was worse than the better of the two interventions alone). The 0.86 mean is a Simpson's-paradox artifact (the average hides what's happening at the case level): a minority of cases showed large synergy that pulled the average up while most cases got worse.

**Finding 4 — Two targeted interventions produce real but small gains.** Within the 78% reach ceiling and the perceptibility constraints from Findings 1 and 2, we found two interventions that move the metric in the right direction. One is a feature-fusion strategy at the input to the identity pathway; the other is a small fine-tuning module on the late layers of DINOv2. Both are described in Section 5.

## 4. Why each finding matters

**Finding 1** matters because it's not a research result — it's a load-bearing infrastructure bug masquerading as one. Anyone benchmarking shape-pathway interventions on thin objects without checking the mask post-erosion is reporting noise. The 78% reach ceiling reframes what *any* future spatial-domain edge-map intervention can claim on this benchmark.

**Finding 2** matters because IHT (and DINO-Score) is the standard metric in this space and across related zero-shot generation tasks. If metric gains can routinely be invisible to humans, the field's published evaluation numbers carry an unstated perceptibility caveat. We are not the first to suggest that metric-driven evaluation has limits, but we found and documented a specific threshold (baseline IHT ≈ 0.3) below which the gap is acute on AnyDoor's pipeline.

**Finding 3** matters because the standard practice in this literature is to claim independent gains from independent interventions and then stack them in a final system. Our 63-of-100 destructive-interference figure says that practice can overstate stacked-system performance. It also suggests the right unit of analysis for stacking studies is per-case, not population-mean.

**Finding 4** matters because it bounds the constraints in Findings 1–3 with a positive direction. The constraints are real but not absolute. Targeted, mechanism-aware interventions can move the metric — they just don't compose freely or affect cases where the input is already destroyed.

## 5. What we built (the two interventions, simply)

**Pre-projection DINO + CLIP token fusion.** AnyDoor's identity pathway uses only DINOv2. We added a second vision encoder, OpenCLIP ViT-L/14, and concatenated its patch-level features with DINOv2's patch features *before* AnyDoor's projector — the small neural network that maps vision features into the diffusion model's conditioning space. We then mixed the two feature streams by a scalar weight (`w_dino`). The intuition: DINOv2 captures geometric and structural identity; CLIP captures semantic and color identity. A blended representation might give the projector a richer input.

The empirical surprise is the weight sensitivity. At `w_dino = 0.85` (mostly DINO, a little CLIP) the intervention produced +0.016 overall IHT gain. At the symmetric `w_dino = 0.5` (equal blend) it produced **−0.070** — a catastrophic regression. The projector was trained on DINO-only inputs; it cannot tolerate symmetric injection of CLIP features without collapsing identity discrimination. This is a result we did not predict, and it bounds the viable weight regime for this fusion strategy. We did not test intermediate weights (0.6, 0.7, 0.75, 0.9); that gap is acknowledged in Section 8.

**Rank-8 LoRA on DINOv2 terminal blocks.** A LoRA — low-rank adapter — is a tiny add-on neural network you bolt onto a frozen large model to teach it a new behavior cheaply. Instead of fine-tuning the entire 1.1-billion-parameter DINOv2 (which would erase its general-purpose representations), we trained ~195,000 rank-8 LoRA factors on the attention layers of blocks 36–39 — the final four of forty transformer blocks. The training data was 197 multi-view image pairs from 18 held-out DreamBench objects: pairs of photos of the same object from different angles. The objective was to make the [CLS] token (a single per-image summary vector) of one view land close to the [CLS] token of the other view in cosine distance.

Training took ~10 minutes on a single A100 GPU at batch size 8 and learning rate 1e-4. Standalone, the adapter delivered +0.003 overall IHT (essentially noise-floor) and +0.012 on the viewpoint axis specifically. Stacked with the CFG schedule, it delivered +0.027 on the viewpoint axis — the largest viewpoint lift we achieved.

The LoRA adapter has a known generalization gap: −82.5% loss on the training pool versus −40.7% on a held-out set of 12 unseen objects. Partial memorization is real and the held-out number is the honest measure.

## 6. What worked, what didn't (the empirical scoreboard)

| Intervention | Overall IHT delta | Verdict |
|---|---:|---|
| Wavelet HF-map (replaced Sobel) | −0.003 | Productive null — no improvement, but produced the 22-case byte-identical proof of mask collapse |
| CFG schedule (12 → 6 over 50 steps) | +0.016 | Worked; established as optimized baseline for stacking |
| Fusion at `w_dino = 0.85` | +0.016 | Worked at this specific weight only |
| Fusion at `w_dino = 0.5` | **−0.070** | Catastrophic; bounds the viable weight regime |
| LoRA standalone | +0.003 overall, **+0.012 viewpoint** | Marginal overall, real on the viewpoint axis |
| LoRA + CFG schedule (stacked) | +0.016 overall, **+0.027 viewpoint** | Best viewpoint result in the project |

All numbers are deltas relative to the unmodified `baseline_v1` AnyDoor, measured on the 100-case StressDoor benchmark, single-seed.

The CFG schedule and the fusion-at-0.85 produced identical headline numbers (+0.016) by different mechanisms. The fusion-at-0.5 regression is the largest negative result in our table and is a useful negative result: it says symmetric encoder fusion is not a safe default in this pipeline.

## 7. What's interesting about this work

The diagnostic framing is the contribution, not the interventions. The paper is structured around what the AnyDoor pipeline cannot do and why, with the interventions serving as positive-direction probes that operate within those limits.

The mask-collapse bound is the most durable finding. Once you accept that 22% of StressDoor cases have an empty post-erosion mask, you immediately accept that any method whose mechanism lives in the shape pathway has a 78% ceiling on this benchmark. That reframes evaluation expectations for an entire family of future methods.

The metric-perception gap is uncomfortable for the field's standard evaluation practice. We do not claim our 0.3-IHT threshold is tight — it's based on 9 hand-verified pairs out of approximately 800 (case, intervention) combinations in our matrix. But the existence of a perceptibility threshold below which DINO-driven metrics produce sub-perceptual lifts is, we believe, robust to that sample size, and we are not aware of prior work that quantifies it for the zero-shot insertion setting.

The non-additivity finding shifts the right unit of analysis for stacking studies. A 0.86 population-mean ratio looks like "near-additive" until you look at the per-case breakdown and find 63% destructive interference. That gap between mean and median behavior is large enough that we believe stacking claims in this literature would benefit from reporting case-level distributions, not just aggregate ratios.

None of these three observations would be possible without the tools we built: the StressDoor benchmark, the IHT metric pipeline, the byte-identical-render comparison, and the visual verification spot-check. The apparatus is not novel; the use of it to measure these specific bounds and gaps is what we contribute.

## 8. What we'd do next

The most consequential limitation is single-seed runs. Every population-mean number we report comes from one random seed. Cross-seed validation on the most-cited findings (the 22-case byte-identical bound, the 63-of-100 destructive-interference figure) is the highest-priority extension and would tighten our confidence intervals materially.

Cross-benchmark validation is the second priority. We tested only on StressDoor (n = 100). DreamBench++ (ICLR 2025), the Add-it Affordance benchmark, and DSH-Bench would each test whether our findings generalize. We expect the mask-collapse mechanism to generalize (it follows from the morphological operation alone); we are less sure the per-case interference rates do.

Human evaluation would directly test the metric-perception gap rather than relying on our 9-pair spot-check. A modern alternative would be VLM-as-judge — using a vision-language model as a structured human-preference proxy. Both are absent from this paper.

Sweeping `w_dino` between 0.5 and 0.85 would identify the actual transition point of the catastrophic-to-viable regime. We tested only the two endpoints. The intermediate values 0.6, 0.7, 0.75, and 0.9 are obvious sweep candidates that we did not run.

Finally, OmniPaint (ICCV 2025) is a direct AnyDoor comparator we did not benchmark. Reproducing its training pipeline was outside our compute budget. This is the missing baseline most likely to be raised by reviewers, and we acknowledge the gap.

This list is what is missing, not what is planned.
