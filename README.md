# Bidirectional cross-dataset evaluation of lightweight otoscopic image classification using attention-enhanced knowledge distillation

This repository supports the study by Md. Mahfuz Hossain, A.B.M. Kabir Hossain, Partha Pratim Debnath, Md. Arafat Hossain and Mursheda Nusrat Della, Department of Information and Communication Engineering, BAUET.

The work compares ResNet101 and four MobileNetV3-Small configurations (baseline, ACA, KD, ACA+KD) on two screened transfer directions using four harmonized diagnostic categories. No clinical deployment claim is made.

## Contents

- `cross_dataset_otoscopic.ipynb`: recorded research code with execution outputs removed; all 128 original cell sources and their order retained.
- `verify_outputs.py`: independently recomputes accuracy, balanced accuracy, macro-F1, confusion counts and paired McNemar tests (including Holm correction) from the archived CSVs, without training.
- `publication_figures.py`: redraws compact plots from the recorded summary and count CSVs and relayouts the original matched Grad-CAM exports, without regenerating the activation maps.
- `requirements-analysis.txt`: dependencies for the audit and publication-figure scripts.

## Data

Download the original data separately from their public repositories:

- Kaggle Otoscopic Image Dataset, Version 1: https://www.kaggle.com/datasets/ucimachinelearning/otoscopic-image-dataset (CC0).
- Ear Imagery Database: https://doi.org/10.6084/m9.figshare.11886630 (CC0). Also cite Viscaino et al., PLOS ONE 15(3), e0229226 (2020), https://doi.org/10.1371/journal.pone.0229226.

The Kaggle account label is used as dataset shorthand, not proof of verified clinical provenance. Only chronic otitis media, earwax plug/cerumen impaction, myringosclerosis and normal are harmonized. Acute otitis media is excluded. Do not treat publicly released images as evidence of independent clinical cohorts.

## Reproducing the study on Kaggle

The archived notebook is an execution record with exploratory and final stages, rather than a one-click training pipeline. The original environment was Python 3.13.15, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and a Tesla T4 GPU. Attach the datasets to a Kaggle notebook and preserve the original folder structure: the notebook expects `/kaggle/input/datasets/mahfuzhossain/otoscopic-v3/raw`, with `UCI` and `Figshare_Ear_Imagery` subdirectories. Update the absolute input paths to your own assembled dataset location if necessary. The output directory is `/kaggle/working/otoscopy_experiment`.

The earlier UCI image-level split is superseded by the final pHash group-aware split before model training. Use the retained final manifests and evaluate the same screened target images, not the preliminary split or original unscreened collections. Trained weights are not redistributed in this repository. Notebook training cells require GPU resources and ImageNet initialization; the original checkpoints were hashed, and their hashes appear in the archived audit records. The recorded test results do not estimate variability across independent training runs.

## Independent output audit

Install the analysis dependencies:

```shell
python -m pip install -r requirements-analysis.txt
python verify_outputs.py /path/to/paper_outputs
```

The audit uses the original condition and perturbation predictions, metrics, confusion counts, and paired comparisons and verifies them against archived records. This is a numerical consistency check, not a fresh inference or a proof of data independence. The recorded AUROC estimates are retained in the experiment tables, but the original per-class probability CSVs are unavailable in this release; the script cannot independently recompute AUROC. The archived original-condition label predictions and confidence values are not a substitute for four-class probability vectors.

For publication plots:

```shell
python publication_figures.py --outputs /path/to/paper_outputs --dest figures
```

This also expects the two original matched Grad-CAM PDF and PNG files plus their audit CSV in `paper_outputs/figures_final/`. If using only numerical artifacts, use the notebook and its saved final map exports for those inputs.

## Supporting materials

The corresponding Zenodo record will contain the result tables, available manifests, audit records and supporting outputs. The Zenodo DOI will be added after the deposit is created. The originally distributed otoscopic image datasets and model weights are excluded. See the archive documentation for exact contents and limitations.

## Interpretation

Potential cross-source image dependence remains, and the screened test sets are not claimed to be definitively leakage-free. Results describe the two retained transfer sets. The border-mask analysis is exploratory; Grad-CAM is qualitative. No inference latency on a mobile device has been measured.

## Correspondence

A.B.M. Kabir Hossain (kabir111192@gmail.com).

License for research code to be selected by the authors before public release; the original image repositories have their own stated CC0 terms.

The supporting archive also contains the 20 SHA-256-matched manifest, split and overlap-audit files supplied by the authors. The final train/validation image paths and group IDs are disjoint within each dataset. The external manifests agree with the archived original-condition prediction paths and labels; this does not establish independence of the source collections.
