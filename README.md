# Deep Modality Blending Network

This is a reimplementation of the code presented in [DMBN](https://github.com/hypothe/Deep-Modality-Blending-Networks)

# Dataset

The dataset here utilized is a refactored version of the [original one](https://github.com/myunusseker/Deep-Modality-Blending-Networks/tree/main/data/data2020).
It is not stored in this repository in order to avoid data replication.

The dataset can be downloaded and refactored using the following command linw:

```bash
dmbn-torch$ bash dataset_refactor.sh -d
```

# Conda Env

```bash
dmbn-torch$ conda env create -f environment.yml
dmbn-torch$ source activate DMBN-env
```

# Future Steps

- Add multiplicative weights for representation merging (modify `MM_Add`)
- Embed time to same dimension as hidden multimodal representation and add it
- Handle missing observations in one modality
- Add transformations to image dataset
