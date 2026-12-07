# Maintainer audit and release checklist

## Source organization

The active source is `improved_train.py` importing `ImprovedSpatialSTiMoNet` from `improved_models.py`. The older `train.py`, `multi_vgae_models.py` and `layers.py` are excluded from the cleaned repository; they are not imported by the active implementation. Preserve them separately if they were used for baselines/ablation. The original uploaded files are unchanged. The old `args.py` hard-coded Windows paths and is replaced by JSON configuration. Active helper modules were retained, with package-relative imports and obsolete commented-out implementations removed. The original training entry was replaced with a configurable training pipeline. Old clustering utilities remain optional; the new embedding export uses the best validation-AUC checkpoint rather than the historical best spatial silhouette selection.

## Scientific blockers found in the supplied implementation

1. `GCNConv.forward` returned `self.linear(x) + self.bias`, ignoring `edge_index`. Thus the alleged graph encoders did not perform neighbour aggregation. A corrected row-mean aggregation implementation is enabled in audited mode. Legacy mode retains the old linear-only operation. This is a substantive model change, not cosmetic refactoring.
2. Although `mask_test_edges` was called, `adj_spa` and the reconstruction loss used full `A_spa`, including validation/test positive edges. Legacy negative sampling also had problems with asymmetric adjacency and overlapping splits. Audited mode symmetrizes the proxy edge universe, creates disjoint positive/negative validation and test splits, uses training adjacency for the spatial encoder, and masks held-out pairs in graph reconstruction. It retains spatial coordinates and other modalities, so this remains a transductive proxy benchmark with potential shared spatial information.
3. The binary threshold was tuned using test edges. Audited mode uses validation edges for threshold selection; its summary threshold accuracy is validation accuracy, not test accuracy.
4. The active training code used raw RWR features for `x` and ICA for graph construction. This is retained. Newly generated feature graphs use seeded ICA and cosine similarity; the source image helper returns Pearson similarity rather than cosine similarity. Cached graph construction and source coordinate conventions need verification against the actual experiments.
5. The source loss additionally contains a domain classification term with index-block or random pseudo-labels and an optional spatial smoothness term, as well as two consistency losses. They are retained, not silently removed. The manuscript's four-term description does not fully specify the active objective. Review the role of these terms before release.
6. Hard-coded exports inside `forward` and RWR functions were removed. Outputs are now generated once from the selected checkpoint, and real spot IDs are propagated. Original embedding selection and cache semantics therefore differ; the compatibility mode is not a bit-for-bit reproduction.
7. The original source used dense matrices and image processing with TensorFlow; raw pathway preprocessing uses R/GSVA through rpy2. Dependency versions are not known. Raw preprocessing compatibility changes include indexed input parsing, explicit TF alignment, current/legacy GSVA API branches, isolated cache writes and Pillow resampling constant update. These paths are not validated against study data.

## Validation performed

- Python syntax compilation and relative-import smoke test for the training entry.
- Synthetic CPU test: graph-neighbour sensitivity, held-out pair masking, two training epochs, indexed symmetric output with zero diagonal, checkpoint creation.
- No GPU test, full-size real dataset training, R/GSVA run, TensorFlow/ResNet50 run, ablation reproduction, independent biological validation or numerical comparison to the manuscript results.

## Before publication

- Confirm which exact source generated all reported results. If the uploaded implementation was used, rerun benchmarks, ablations and biological cases after correcting the graph aggregation and evaluation leakage, and update the manuscript. Do not claim the existing results validate the corrected model.
- Verify spot order in every original positional cache; do not relabel by row number without provenance.
- Decide whether domain pseudo-labels and spatial smoothness match the intended method; update code and Methods together.
- Provide dataset download/preparation instructions, small public example, exact dependency lock, CUDA/R information, actual figure scripts, and a documented license. Confirm permissions for biological knowledge resources and weights.
- Confirm that all manuscript numbers can be reproduced from a tagged commit and archived inputs. Large files should be hosted separately with checksums and persistent access links.
