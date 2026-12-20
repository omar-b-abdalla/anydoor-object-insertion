# Mask-Collapse Bottlenecks and Non-Additive Bypass Mechanisms in Zero-Shot Object Insertion

A diagnostic study of AnyDoor's zero-shot object-insertion pipeline on a 100-case stress benchmark, with two targeted interventions and a documented metric-perception gap.

## About

ICS 483 final project, Information and Computer Science Department, KFUPM, spring 2026. A team project by three students, supervised by a faculty member. This repository is Omar Abdalla's copy of the team's work.

## Abstract

Zero-shot object insertion places a reference object into a target scene without per-instance fine-tuning. AnyDoor is the dominant baseline; despite strong aggregate metrics, case-level failures on visually challenging stress conditions remain common. We document a preprocessing bottleneck in AnyDoor: a 5×5 binary erosion applied for two iterations during high-frequency map preprocessing zeros the reference mask on thin foregrounds. On a 100-case stress benchmark, 22 of 100 cases produce byte-identical renders under both the stock Sobel HF-map and a multi-scale Haar wavelet replacement, bounding any spatial-domain HF-map intervention at 78% of cases. Visual verification on nine intervention pairs reveals a metric-perception gap: IHT lifts of up to +0.171 below baseline IHT 0.3 produce no visible change. Two stacking experiments show population-mean additivity ratios of 0.47 and 0.86, with per-case destructive interference in 63 of 100 cases. We then propose two targeted interventions: a pre-projection DINO + CLIP token fusion (viable only at w_dino = 0.85, catastrophic at 0.5), and a rank-8 LoRA on the final four DINOv2 attention blocks for viewpoint-invariant identity, lifting viewpoint-axis IHT by +0.012 standalone and +0.027 stacked with a CFG schedule.

## Key Findings

1. **Mask-collapse bottleneck (78% reach ceiling).** AnyDoor's reference-pathway preprocessing applies a 5×5 binary erosion for two iterations to the reference mask before computing the Sobel HF-map. On thin foregrounds, the eroded mask becomes empty and the HF-map is identically zero — the U-Net receives null spatial conditioning regardless of which edge or frequency function replaces Sobel. We confirm this empirically: 22 of 100 cases on our benchmark produce byte-identical renders under both the stock Sobel HF-map and a multi-scale Haar wavelet replacement. This bounds any spatial-domain HF-map intervention at 78% reach.

2. **Metric-perception gap.** Visual verification on nine (case, intervention) pairs shows that DINO-driven IHT improvements on cases below baseline IHT ≈ 0.3 frequently do not correspond to visible changes in the rendered object. IHT lifts of up to +0.171 below this threshold can be sub-perceptual. Because DINO-Score's view-invariant objective is shared across zero-shot insertion pipelines, this perceptibility gap likely affects DINO-driven evaluation beyond AnyDoor.

3. **Pairwise non-additivity of bypass interventions.** Two stacking experiments measure population-mean additivity ratios of 0.47 and 0.86, with case-level destructive interference in 63 of 100 cases (LoRA + CFG stack). The mean-level 0.86 ratio is a Simpson's-paradox-style artifact — the synergy minority carries larger per-case magnitudes than the destructive majority, pulling the population mean upward.

4. **Two targeted interventions.**
   - **Pre-projection DINO + CLIP token fusion** (Section 7.2 of the paper): combines DINOv2 ViT-G/14 patch tokens with open_clip ViT-L/14 patch tokens at the pre-projection stage. Viable only at asymmetric w_dino = 0.85 (+0.016 overall IHT delta); the symmetric w_dino = 0.5 regresses the model by an order of magnitude.
   - **Rank-8 LoRA on DINOv2 terminal blocks** (Section 7.3): rank-8 LoRA factors on attn.qkv layers of blocks 36–39, trained on 197 multi-view pairs to a [CLS]-only cosine objective. Lifts viewpoint-axis IHT by +0.012 standalone and +0.027 stacked with a linear CFG schedule.

## Repository Structure

```
anydoor-plus/
├── paper/                    LaTeX source, compiled PDF, figures, tables
│   ├── main.tex              Manuscript source
│   ├── main.pdf              Compiled paper (15 pages incl. references and 6 appendices)
│   ├── neurips_2026.sty      NeurIPS 2025 style file (renamed; 2026 kit not yet released)
│   ├── figures/              Figures 2-4 (Figure 1 is TikZ-embedded)
│   └── tables/               Table sources (.tex) and machine-readable .csv
├── our_code/
│   ├── benchmark/            StressDoor benchmark runner + metrics (DINO, CLIP, LPIPS, harm, IHT)
│   ├── inference/            Patched AnyDoor inference (CFG schedule, fusion, LoRA hooks)
│   ├── training/             LoRA training scripts (197-pair multi-view, CLS cosine objective)
│   └── figures/              Figure/table build scripts (figure3 scatter, table1, table2)
├── outputs/                  Per-run results.csv from the 9 ablation runs (see Key Results)
├── checkpoints/
│   └── lora_viewpoint/       Trained LoRA adapter (~195k params, rank-8 on blocks 36-39)
├── data/
│   └── stressdoor/           StressDoor benchmark JSONL (100 cases × 5 axes × 20 cases/axis)
├── AnyDoor/                  Vendored upstream baseline (Apache 2.0; see LICENSE-AnyDoor)
├── configs/                  Model configs (anydoor.yaml, demo.yaml)
├── scripts/                  Training and conversion shell scripts
├── DECISIONS.md              Append-only research decision log (D0-D16)
├── LICENSE                   MIT
└── README.md                 This file
```

## Reproducibility

### Environment

- Python 3.8+
- PyTorch with CUDA support
- All reported runs used a single NVIDIA A100 GPU (40 GB). Smaller GPUs may work for individual inference calls but not for the full 100-case benchmark sweep.
- The full reproduction across the 9 ablation runs requires approximately 2 hours of A100 compute (≈10 minutes wall-clock per 100-case run), plus ~10 minutes for the LoRA adapter training.

```bash
git clone https://github.com/omar-b-abdalla/anydoor-object-insertion.git
cd anydoor-object-insertion

conda env create -f environment.yaml
conda activate anydoor

# Or with pip:
pip install -r requirements.txt
```

### Pretrained checkpoints

- **AnyDoor base weights**: download from [ModelScope](https://modelscope.cn/models/damo/AnyDoor/files) or [HuggingFace](https://huggingface.co/spaces/xichenhku/AnyDoor/tree/main).
- **DINOv2 ViT-G/14**: download from [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) and update the path in `configs/anydoor.yaml` (line 83).
- **Stable Diffusion v2.1 inpainting** (training only): [HuggingFace](https://huggingface.co/stabilityai/stable-diffusion-2-1/tree/main).
- **Our LoRA adapter**: included in `checkpoints/lora_viewpoint/` (197-pair multi-view, CLS cosine).

### Run the StressDoor benchmark

```bash
# Run a single ablation (e.g., baseline)
python -m our_code.benchmark.run --config configs/anydoor.yaml --run_name baseline_v1

# Compute metrics (DINO, CLIP, LPIPS, harm, IHT) for a completed run
python -m our_code.benchmark.metrics --run_dir outputs/baseline_v1
```

Per-run outputs land at `outputs/<run_name>/results.csv` with one row per case (100 rows) and columns `case_id, dino, clip, lpips, harm, iht`.

### Data availability

The StressDoor benchmark images (reference objects, scenes, and masks) total approximately 1 GB and are not bundled in this repository. The benchmark specification — case IDs, axis labels, target placement boxes, and difficulty rationales — is fully documented in `data/stressdoor/candidates/` (440 KB of JSONL). Image source attribution and curation methodology are documented in Appendix E of the paper. Researchers wanting to reproduce the full benchmark runs can construct the image bundle from the documented sources (DreamBench reference objects, COCO val2017 scenes) using the case-id mappings in the JSONL manifest.

### Compile the paper

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Three passes are required for cross-references (citations, figure/table refs, appendix refs).

## Project Documents

- **Term Paper PDF:** [Term Paper](paper/main.pdf) (15 pages: ~9.8-page body + references + 6 substantive appendices A-F)
- **Term Paper LaTeX source:** [`paper/main.tex`](paper/main.tex) (full `paper/` directory contains figures, tables, and style file)

## Key Results

Per-axis IHT delta versus the AnyDoor baseline. Positive values indicate improvement. Single-seed; population-mean uncertainty is approximately ±10% on the per-case 63% destructive-interference figure.

| Run | Source | Overall | Occlusion | Viewpoint | Geometric | Lighting | Fine-detail |
|---|---|---:|---:|---:|---:|---:|---:|
| AnyDoor baseline | `baseline_v1` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Wavelet diagnostic | `wavelet_v1` | −0.003 | +0.006 | −0.002 | −0.016 | −0.002 | +0.002 |
| CFG schedule | `p5_only_v1` | **+0.016** | −0.002 | +0.021 | +0.035 | +0.009 | +0.017 |
| DINO+CLIP fusion (w=0.85) | `p4_light_v1` | **+0.016** | +0.001 | +0.045 | +0.010 | +0.026 | −0.005 |
| CFG + iterative refinement | `ablation_p5p6` | +0.021 | +0.013 | +0.040 | +0.044 | −0.008 | +0.015 |
| Fusion + CFG | `p4_light_plus_p5_v1` | +0.015 | +0.011 | +0.047 | 0.000 | 0.000 | +0.014 |
| Fusion + CFG (w=0.5 ablation) | `p456_combined_v1` | **−0.070** | −0.118 | −0.024 | −0.046 | −0.048 | −0.115 |
| LoRA viewpoint | `p2_lora_viewpoint_v1` | +0.003 | −0.005 | **+0.012** | −0.004 | +0.011 | +0.002 |
| LoRA + CFG | `p5_p2_stack_v1` | +0.016 | −0.001 | **+0.027** | +0.015 | +0.019 | +0.022 |

The headline numbers cited in the paper:
- 22 of 100 byte-identical (mask-collapse cases): see `outputs/baseline_v1/mask_collapse_cases.json`
- −0.070 overall IHT regression at w_dino = 0.5: Fusion + CFG (w=0.5 ablation) (`p456_combined_v1`)
- +0.027 viewpoint-axis lift: LoRA + CFG (`p5_p2_stack_v1`)
- 26 / 11 / 63 synergy / saturation / destructive split: see Figure 3 in the paper, generated by `our_code/figures/build_figure3.py`

## The 9 Ablation Runs

1. **AnyDoor baseline** (`baseline_v1`) — Stock AnyDoor inference (frozen DINOv2 ViT-G/14, Sobel HF-map, ControlLDM on SD 2.1 inpaint, 50-step DDIM at constant CFG = 12). Reference for all deltas.

2. **Wavelet diagnostic** (`wavelet_v1`) — Stock pipeline with Sobel filter replaced by a multi-scale Haar wavelet (level 2, mean-aggregated across LH, HL, HH detail subbands). Diagnostic only — produces 22 byte-identical renders to baseline, confirming the mask-collapse mechanism.

3. **CFG schedule** (`p5_only_v1`) — Linear CFG schedule decaying from 12 to 6 over the 50 DDIM steps. Used as the optimized baseline for the fusion and LoRA evaluations.

4. **DINO+CLIP fusion at w=0.85** (`p4_light_v1`) — Pre-projection DINO + CLIP token fusion at w_dino = 0.85. Concatenates DINOv2 ViT-G/14 patch tokens with open_clip ViT-L/14 patch tokens before the projector.

5. **CFG + iterative refinement** (`ablation_p5p6`) — CFG schedule + iterative refinement ablation. Documents the iterative-refinement apparatus result.

6. **Fusion + CFG** (`p4_light_plus_p5_v1`) — Fusion (`p4_light_v1`) + CFG schedule (`p5_only_v1`) stacked. First non-additivity experiment: ratio r₁ ≈ 0.47.

7. **Fusion + CFG with w=0.5 ablation** (`p456_combined_v1`) — Includes the symmetric w_dino = 0.5 fusion variant. Documents the −0.070 catastrophic regression that bounds the fusion's viable weight regime.

8. **LoRA viewpoint** (`p2_lora_viewpoint_v1`) — Rank-8 LoRA adapter on DINOv2 attn.qkv layers of blocks 36–39, trained on 197 multi-view pairs to a [CLS]-only cosine objective. Standalone evaluation.

9. **LoRA + CFG** (`p5_p2_stack_v1`) — LoRA (`p2_lora_viewpoint_v1`) + CFG schedule stacked. Second non-additivity experiment: ratio r₂ ≈ 0.86, but per-case 26/11/63 synergy/saturation/destructive split. Lighting_002 is the visually verifiable representative case (Figure 4 in the paper).

## Limitations

The paper's diagnostic framing is the primary contribution. Limitations the paper acknowledges:

- **All runs are single-seed.** Population-mean numbers lack cross-seed variance. Multi-seed validation is the highest-priority extension.
- **One benchmark (StressDoor, n = 100).** Generalization to DreamBench++ and Add-it Affordance is not established.
- **Fully automated evaluation.** No human-preference study was conducted; the 2026 community standard of VLM-as-judge metrics is not implemented.
- **OmniPaint not benchmarked** as an alternative baseline (compute-budget constraint).
- **LoRA partial-memorization gap**: −82.5% training-pool loss vs −40.7% held-out.
- **Fusion weight not swept**: w_dino values 0.6, 0.7, 0.75, 0.9 were not tested between the catastrophic 0.5 and the viable 0.85.

## Acknowledgments

We thank our supervisor for direction throughout the project. We thank the AnyDoor authors (Chen, Huang, Liu, Shen, Zhao, Zhao; CVPR 2024) for releasing the baseline pipeline open-source — our entire diagnostic study builds on their published code. We also thank the DreamBench++ authors (Peng et al., ICLR 2025) whose benchmark design informed the curation methodology behind StressDoor. We thank the KFUPM ICS Department for providing the academic context (ICS 483 course) in which this project was conducted. The vendored upstream `AnyDoor/` directory remains under its original Apache 2.0 license (see `LICENSE-AnyDoor`); our additions and modifications are released under the MIT license below.

## License

MIT — see [LICENSE](LICENSE).

The vendored upstream AnyDoor implementation in `AnyDoor/` retains its original Apache 2.0 license; see [LICENSE-AnyDoor](LICENSE-AnyDoor) for terms.

## Citation

If you use this code or benchmark, please cite the original AnyDoor paper:

```bibtex
@inproceedings{chen2024anydoor,
  title     = {AnyDoor: Zero-shot Object-level Image Customization},
  author    = {Chen, Xi and Huang, Lianghua and Liu, Yu and Shen, Yujun and Zhao, Deli and Zhao, Hengshuang},
  booktitle = {CVPR},
  year      = {2024}
}
```

Our diagnostic findings and interventions are documented in `paper/main.pdf`.

## Troubleshooting

**`ModuleNotFoundError: No module named 'our_code'`**
Run scripts with the `-m` flag from the repo root, not by direct path:
```bash
# correct
python -m our_code.benchmark.runner --config configs/anydoor.yaml

# incorrect — will fail on relative imports
python our_code/benchmark/runner.py
```

**`ModuleNotFoundError: No module named 'datasets'`**
This usually means the `sys.path` shim in `baseline_single_pair.py` did not fire, which happens when you import the module from a working directory other than the repo root. Always run from the project root.

**`RuntimeError: PytorchStreamReader failed` or corrupted checkpoint**
The AnyDoor base checkpoint must be downloaded separately (see Pretrained checkpoints above). A zero-byte or truncated file at the checkpoint path causes this error. Re-download from ModelScope or HuggingFace and verify the file size (~3.5 GB).

**CUDA out of memory during benchmark sweep**
The full 100-case sweep keeps model weights in GPU memory across cases. If you hit OOM, try reducing batch parallelism or running on a GPU with at least 24 GB VRAM. Single-pair inference with `baseline_single_pair.py` typically needs around 10–12 GB.

**22 cases produce identical output regardless of the HF-map setting**
This is expected — it is Finding 1 (mask-collapse). These cases have thin foreground objects whose reference masks erode to empty under AnyDoor's 5×5 binary erosion preprocessing. See Section 4 of the paper and `outputs/baseline_v1/mask_collapse_cases.json` for the full list of affected case IDs.
