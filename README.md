# STiMoNet

**Knowledge-enhanced multimodal graph learning for spatial cell–cell communication inference**

STiMoNet integrates spatial transcriptomic expression, ligand–receptor interactions, transcriptional regulation, pathway activity, tissue morphology and spatial organization to infer potential spot-level interactions. Its architecture combines knowledge-enhanced features, complementary graph views, shared–specific variational encoders, hierarchical residual multi-head attention and joint feature/graph reconstruction.

> Release status: research code, reorganized from the supplied implementation. The default `audited` training mode contains scientific corrections described in [the audit](docs/CODE_AUDIT.md). It must not be represented as the exact version that generated the manuscript figures until those experiments have been rerun. `legacy` is an approximate historical compatibility mode, not a valid held-out benchmark. Original source files are supplied separately to the maintainer.
<p align="center">
  <img src="overview.svg" width="85%" alt="STiMoNet Overview">
</p>

## Installation

Python 3.10 is a suggested environment, not an experimentally verified version lock. Install PyTorch appropriate for your CPU or CUDA platform using the [PyTorch guide](https://pytorch.org/get-started/locally/).

```bash
conda create -n stimonet python=3.10 -y
conda activate stimonet
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
python -m tests.smoke_test
```

The core training route uses precomputed RWR features and image similarity and does not require R or TensorFlow. To prepare them from raw inputs, install R, Bioconductor GSVA and stringr in a compatible environment, followed by `python -m pip install -r requirements-preprocessing.txt`. The original image code uses TensorFlow/Keras ResNet50 (ImageNet weights), not torchvision. R and TensorFlow compatibility must be verified on the target system. R example:

```r
if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager")
BiocManager::install("GSVA")
install.packages("stringr")
```

## Repository structure

```text
stimonet/       model, training, graph preprocessing and optional feature preparation
configs/        example JSON configuration
tests/          synthetic CPU smoke test
docs/           source audit and reproducibility notes
data/           external data instructions only
```

## Input data

All paths are configurable and may point outside the repository. CSV/TSV tables must carry unique real spot identifiers in the first column. Coordinate values must be registered to the appropriate tissue image. Do not infer spot identity from matching row counts.

| Input | Format |
| --- | --- |
| Raw expression | indexed spot × gene numeric table |
| RWR features | indexed spot × feature numeric table (original `gene_expression.csv` may need verified spot IDs restored) |
| Coordinates | indexed table with numeric `x`, `y` columns |
| Image similarity | square indexed matrix, row and column IDs matching RWR features |
| Feature graph (optional) | square indexed graph; otherwise computed by ICA and cosine similarity |
| Spatial graph (optional) | square indexed graph; otherwise computed by Euclidean kNN |
| LR prior | tab-separated file with `lr_pair` column, ligand_receptor notation |
| TF prior | indexed TF × target gene weight matrix |
| Pathways | TSV with `pathway_ID`, `geneset` (semicolon-separated genes), `gene_number` |

For older positional graph caches, `allow_positional_cache` can be enabled only after independently verifying the exact original spot order. It accepts zero-based sequential row/column labels; it does not infer missing IDs. RWR feature and coordinate identifiers still need to be supplied explicitly. See [data instructions](data/README.md).

## Optional preprocessing from raw inputs

The following commands are implemented entry points. Replace example paths with actual local paths. They are not yet tested on the study datasets. The RWR helper creates isolated intermediate files and retains the source restart probability (0.6), maximum 200 iterations and convergence tolerance (1e-6).

```bash
python -m stimonet.prepare --expression /data/sample/expression.csv --lr /data/knowledge/human_lr_pair.txt --tf /data/knowledge/human_tf_gene_matrix.csv --pathways /data/knowledge/pathway_information.txt --species human --output /data/sample/rwr_indexed.csv
python -m stimonet.prepare_image --coordinates /data/sample/coordinates_pixels.csv --image /data/sample/tissue_hires_image.png --platform 10X --output /data/sample/image_matrix_indexed.csv
```

Image preparation follows the source patch conventions (10X centered 50-pixel crops, HDST upper-left 64-pixel crops) and exports Pearson correlation similarity. Use coordinates in the actual image pixel system; scale full-resolution Visium coordinates to the selected image first. HDST crop convention should be checked against the original experiment. Dense RWR and graph matrices may require substantial RAM.

## Training

Copy `configs/example.json` to `configs/local.json` and edit input paths, output directory and device. The default hidden/latent dimensions (1024/512), 100 epochs, learning rate 0.0001 and four attention heads follow the active uploaded training code rather than its inconsistent printed summary. Run:

```bash
python -m stimonet.train --config configs/local.json
```

The default audited mode uses graph-neighbour aggregation, undirected edge splitting, held-out reconstruction masking and a validation-selected binary threshold. The evaluation is transductive reconstruction of a spatial adjacency proxy, not ground-truth communication validation. Other graph views and spatial coordinates remain available for all spots; this does not demonstrate independent biological interaction accuracy. See the audit for changes requiring new results.

Outputs include:

- `adj_reconstructed_prob_lr0.0001.csv` and `adj_reconstructed_lr0.0001.csv`: indexed symmetric communication score and binary matrices.
- `final_cell_embeddings.csv` and per-view embeddings: exported from the best validation-AUC model.
- `best_model.pt`, `val_metrics_summary.csv`, `training_summary.csv`, `edge_split.npz`, `run_config.json`: model and run records.

The exported interaction score is sigmoid-transformed cosine similarity of latent embeddings, following the original evaluation helper. It is not a calibrated probability of biological communication. The graph reconstruction loss uses latent inner-product logits. The model is symmetric and does not establish sender–receiver directionality.

## Downstream analyses and study data

The accompanying manuscript examines skin wound healing, Alzheimer’s disease and HDST breast cancer. Full figure-generation, ablation, benchmark and supplementary-table scripts were not included in the supplied source bundle; add the actual scripts and configurations before publication. Do not substitute unverified scripts for those used to create the manuscript figures. Public data sources described in the manuscript include 10x Genomics, the HDST CN21_E2 and CN13_D2 regions, ssREAD and the human wound-healing GEO dataset. Verify the exact accession/sample mappings and prior-resource licenses before release.

## Reproducibility

Record exact versions in the environment that successfully reproduces the experiments:

```bash
python -m pip freeze > requirements-lock.txt
conda env export --no-builds > environment.yml
```

Remove machine-local paths and private credentials before committing. The included smoke test is synthetic and does not establish reproducibility of paper results or GPU support. The dense implementation scales approximately quadratically in the number of spots for several operations.

## Citation and license

Citation, DOI, author-approved contact information, code license and release tag should be added by the authors before public release. No license is assigned here without author approval.
