# Equivariant Imaging with Side Information for Self-Supervised FLAIR Reconstruction

**Yuling Zhong, Ming Chen, Xun Cao, Dongdong Chen**

This repository provides the official PyTorch implementation of **Equivariant Imaging with Side Information (EIS)** for self-supervised FLAIR reconstruction.

## Overview

We introduce Equivariant Imaging with Side Information (EIS), a self-supervised framework for reconstructing FLAIR images from undersampled measurements using fully sampled T1-weighted images as guidance. To train without fully sampled FLAIR targets, we apply the same spatial transformation to the FLAIR estimate and its paired T1 reference. We then remeasure the transformed estimate and use the same network to recover it with the aid of the transformed reference.

![EIS training with paired spatial transformations and two passes through the same MGNet](figures/eis.png)

*Fig. 1. T1-guided equivariant FLAIR reconstruction during training.*

We further propose a Match-and-Guide Network (MGNet) that matches local FLAIR and T1 features under the same sampling mask and retrieves corresponding features from the fully sampled T1 image to guide reconstruction.

![Three-stage MGNet with local cross-modal attention, a reference-guided graph update and gated refinement](figures/mgnet.png)

*Fig. 2. Architecture of the proposed Match-and-Guide Network (MGNet).*

## Dataset

The M4Raw dataset can be downloaded from [Hugging Face](https://huggingface.co/datasets/mylyu/M4Raw_brain/tree/v1.6.0).

The preprocessing scripts and subject splits are provided in [data](data/).

- [prepare.py](data/prepare.py) — ESPIRiT coil combination and magnitude image preparation.
- [dataset.py](data/dataset.py) — Paired T1 and FLAIR data loading.
- [splits.csv](data/splits.csv) — Training, validation and test splits.

## Models

The implementation of EIS is provided in [models](models/).

- [mgnet.py](models/mgnet.py) — Match-and-Guide Network.
- [eis_loss.py](models/eis_loss.py) — Measurement consistency and equivariance losses.
- [mri.py](models/mri.py) — Single-coil MRI operators, sampling masks and data consistency.

## Demo

The following examples show FLAIR reconstructions for the four M4Raw slices in Fig. 3 of our paper.

![Four examples comparing FLAIR reconstructions under simulated 5× single-coil undersampling, with magnified regions and absolute error maps](figures/reconstructions.png)

The weights of our trained MGNet model are available [here](mgnet_eis.pt). Please refer to [demo.py](demo.py) for inference.

## Acknowledgements

We thank the authors of [M4Raw](https://github.com/mylyu/M4Raw) and [DeepInverse](https://github.com/deepinv/deepinv) for sharing their dataset and code. The figures show reconstructions derived from [M4Raw](https://doi.org/10.1038/s41597-023-02181-4) by Lyu et al. ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
