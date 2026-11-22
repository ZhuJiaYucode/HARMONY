# Reproduction boundaries

Input `.pt` dictionaries: `visual`, `evidence`, `reliability`, `labels` float tensors [N,C], `image_ids` unique ordered strings, and `class_split` with head/medium/tail integer indices. Only load trusted PyTorch files. Calibration and evaluation image IDs must be disjoint, with identical category ordering. Optional `class_names` must agree when present. Inputs must come from the appropriate frozen paper interpreter and visual weights; the runner cannot recreate missing raw evidence from cached scores.

Head normalization uses calibration image-class pairs, population standard deviation, floor 1e-6. The H/M flag restricts both head labels and normalization to H/M columns, but does not by itself make a previously all-class-trained interpreter H/M-only. Strict transfer also requires the source-only interpreter fit defined in the original strict driver.

Training: Adam 120 steps, lr .003, weight decay .0001; 1024 positive-negative pairs/class, residual L2 .001, preservation 0, gradient clipping 5. No test selection. Final score uses raw logits, no across-class softmax. Three seeds should be run individually; AP means are not ensemble prediction AP.

Known gaps: COCO archived configuration specifies spatial pooling temperature .35, overriding default1.0, but its historical cache-signature mismatch remains unresolved. Do not claim artifact-level temperature verification. Original reference scripts contain server-specific paths and may need additional historical helpers/caches. Full end-to-end fresh-environment verification remains outstanding.

The auxiliary residual is LayerNorm -> SiLU -> Linear(d,1), distinct from the final64-64 head. Learned timestep reliability is sigmoid, temporal weights use softmax(time_logits+log(clamp(r_t,1e-6))). Aggregate r=sum(weights*r_t) is used by auxiliary fusion; r_t still affects deployed evidence weights. Details are in src/models/semantic_spatial_harmony.py.
