# HARMONY

Research code for the manuscript supplied as **HARMONY (7).pdf** (44 pages).

## Paper mainline

The deployed score is `e + h(v)`. The shared residual MLP has two 64-unit Tanh hidden layers, a six-slot interface with only the visual coordinate active, and a zero-initialized last layer. Stored/effective parameter counts are 4673/4353. The deployment wrapper uses the raw network output, **not** the bounded forward method of the legacy base class.

| Dataset | mAP | Tail AP |
|---|---:|---:|
| VOC-LT | 87.8369 | 94.1090 |
| COCO-LT | 65.0194 | 66.3991 |

Three visual seeds: 42, 2027, 3407. Interpreter/head splits: 913/229 VOC and 1527/382 COCO. Exact IDs and interpreter route settings are in `configs/`. Interpreter deployment refitting is distinct from head calibration.

## CLIP controls and complementary extension

| Dataset | CLIP global512 supervised probe mAP / Tail | Mixed Evidence mAP / Tail | Mixed Final mAP / Tail |
|---|---|---|---|
| VOC | 85.5278 / 90.4463 | 84.4755 / 95.3993 | 88.7101 / 95.8533 |
| COCO | 64.7919 / 63.7061 | 60.7333 / 70.6368 | 67.6679 / 73.0605 |

The mixed extension combines 25% diffusion and 75% calibrated CLIP probabilities, then uses source-only class-scale readout and the documented training-only visual proxy stress. It is **not** the pure-diffusion paper main table. CLIP global probes, multiview CLIP scores and mixed evidence are different baselines. They are not fully view/cost matched. All comparisons are retrospective; paired image intervals do not account for model-search uncertainty.

## Layout and reproducibility status

- `src/`: archived interpreter, diffusion extraction, datasets and training implementation.
- `scripts/`: portable cached-score head reproduction entrypoint and exact shared-head implementation.
- `configs/`: paper protocol snapshots, including original fit IDs and recipe metadata.
- `results/`: reported numeric results and paired confidence intervals.
- `reference/`: original experiment drivers for provenance. These retain historical server paths and require the original caches/helpers; they are **not advertised as portable turnkey commands**.
- `docs/`: paper alignment and known reproduction gaps.

Install PyTorch appropriate to your CUDA environment, then `pip install -r requirements.txt`. CLIP experiments additionally require the official OpenAI CLIP package and pretrained weights. Dataset images, Stable Diffusion/CLIP/visual weights, raw evidence banks and predictions are not bundled. Respect upstream dataset/model licenses.

Cached head fit: `python scripts/reproduce_cached_head.py --calibration CALIBRATION.pt --evaluation EVALUATION.pt --output runs/replay --seed 42`. See `docs/reproduction.md` for the schema and boundaries.

This private research release has not yet been independently reproduced end-to-end on a fresh machine. Repository visibility must be changed to public before unrestricted paper readers can access the URL. No open-source license is asserted for author code pending the author's license choice; upstream notices remain applicable.

CLIP cached-feature probe: `python scripts/fit_clip_probe.py --data clip_features.npz --output runs/clip_probe`. The NPZ schema is in the command help. Use normalized frozen global512 CLIP features with the archived fit/held/test split; this port is not yet certified numerically identical to the historical driver.

## NUS-WIDE-SCENE

The historical NUS experiment now includes exact training/test IDs and three-fold source fitting partitions, visual and three-bank evidence configurations, archived drivers, per-class/per-head-seed results and conditional paired statistics. Final mAP/Few AP are **61.1077/56.0566**. Its three head seeds share one upstream visual/evidence pipeline. NUS uses source-OOF selection and residual multiplier 2, not the VOC/COCO fixed fitting counts or unit multiplier.

See [NUS reproduction and comparison boundaries](docs/nus_reproduction.md). Run `python scripts/reproduce_nus_statistics.py` for CPU-only verification. External images, pretrained models and evidence caches are required for full extraction and are not bundled.
