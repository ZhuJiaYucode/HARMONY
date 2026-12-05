# NUS-WIDE-SCENE experiment

## Images and exact source partitions

The historical experiment uses 17,463 training images and 17,463 disjoint test images with 33 categories. Head/Medium/Tail groups contain 10/13/10 categories, sorted by descending original training frequency, with ties resolved by original category index. See `configs/nus/protocol.json` for exact groups, `source_partitions.json` for training IDs and fold assignments, and `evaluation_ids.json` for test IDs. Every training image is held out once: three folds of 5,821 held images, each fitted on 11,642 images. The permutation uses PyTorch seed 20261125, with permuted position modulo 3 defining the fold. The later 13,970/3,493 diagnostic split is not the historical main-result fitting protocol.

## Visual predictor and pretraining

The visual predictor is an ImageNet-pretrained ResNet-50 with 256-dimensional projection and label-wise attention. It uses 224-pixel inputs and ASL with positive/negative focusing parameters 0/4 and clipping 0.05. Training uses 36 epochs, batch 16, learning rate 3e-5, weight decay 1e-4, AMP and uniform sampling; the fixed final epoch is retained. This is the archived general ASL implementation, not a certification of equivalence to every official ASL implementation. Full-source visual seed is 42; visual OOF fold seeds are 42+1009*fold. The visual config's val/test paths point to training data for training-side operations; those paths are not independent validation sets. Test scores come from a separate frozen test cache.

Frozen Stable Diffusion 1.5, including its text encoder, supplies global scalar, spatial and guided auxiliary evidence. Published MORE scores are literature references: this release does not certify matched backbone, external pretraining, image IDs, class assignments, views or compute. The additional diffusion pretraining is a resource difference and must be disclosed. Exact MORE pretraining-corpus equivalence has not been established, so cross-paper score differences cannot isolate the correction rule.

## Interpreter and corrector fitting

Visual OOF predictions cover each training image once. Two interpreter routes fit on two folds and predict the held fold, using source OOF visual logits. Their probabilities are mixed 0.3/0.7 (legacy/candidate 2).

The fixed source-selection grid is posterior epochs{10,15,25,40}, visual-noise scale{0,0.25,0.5,1}, and residual multiplier{0.5,1,2}. Head selection fits two folds and scores the third using 0.5*mAP+0.5*FewAP. Selected values are 15 epochs, noise 0.25 and multiplier 2. The saved source score is this composite, not separately measured mAP or FewAP. Deployment interpreters refit on all 17,463 source images, and each final corrector fits all source OOF interpreter predictions. The shared raw 64/64 Tanh head uses Adam 120 updates, lr 0.003, weight decay 0.0001, preservation penalty 0.001,1024 sampled pairs per class and gradient clipping 5. NUS final deployment is `e + 2*h(v)`; do not substitute the multiplier or source fitting counts of another experiment.

The OOF selection is not fully nested: interpreter-fold training labels and shared upstream guides do not become independent of all subsequent head-selection folds. Full-source supervised guide information is retained. Test images were not used for candidate selection, but these historical results have already been viewed and must not be described as a newly untouched test.

## Per-head-seed results

|Head seed|Visual mAP|Visual Few AP|Final mAP|Final Few AP|
|---|---:|---:|---:|---:|
|42|54.740787149|46.973012690|61.101951559|56.067179771|
|2027|54.740787149|46.973012690|61.114794990|56.074029779|
|3407|54.740787149|46.973012690|61.106236727|56.028666026|

Final means are 61.107661092/56.056625192. These are three head fits sharing one visual seed 42, evidence banks and deployment interpreters, not three independent complete training runs. Full per-class AP and original prediction SHAs are in `results/nus/results.json`.

Run `python scripts/reproduce_nus_statistics.py` (NumPy/SciPy, CPU only) to independently reproduce both NUS t tests, Holm corrections and partition checks. Tests are two-sided with df 2, conditional on the shared upstream pipeline. Two-test and joint-six-test Holm families are distinct. Tiny p values over head seeds do not establish full-training or image-sampling uncertainty.

## Reproduction boundary and files

Config snapshots replace original storage roots with `${NUS_DATA_ROOT}`, `${PROJECT_ROOT}`, `${SD 15_ROOT}` and, for inherited VG fields, `${HISTORICAL_VG_DATA_ROOT}`. These placeholders are not automatically expanded by the project loader. Materialize paths before running historical code. Generic inherited config blocks are retained for provenance; actual extraction settings are in `configs_scalar_*`, `configs_spatial_*` and `configs_auxiliary_*`.

`reference/nus/` contains the historical worker and both head dependencies (line endings/trailing blank lines normalized for Git). Its original docstring mentions a prior VG adaptation; its actual run root is NUS. The driver requires historical caches/registered recipes and the original helper layout, and is not a portable end-to-end launcher. No image data, weights, raw prediction tensors, evidence banks or credentials are bundled. Exact partitions contain identifiers only, not images or labels. Source hashes are in `results/nus/release_provenance.json`. Fresh-machine end-to-end numerical reproduction is not yet certified.
