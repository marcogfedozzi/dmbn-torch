# Deep Modality Blending Network

This is a reimplementation of the code presented in [DMBN](https://github.com/hypothe/Deep-Modality-Blending-Networks)

# Dataset

The dataset here utilized is a refactored version of the [original one](https://github.com/myunusseker/Deep-Modality-Blending-Networks/tree/main/data/data2020).
It is not stored in this repository in order to avoid data replication.

The dataset can be downloaded and refactored using the following command link:

```bash
dmbn-torch$ bash dataset_refactor.sh -d
```

# Conda Env

A Conda environment is provided with all the libraries needed to run the model. If you don't have Conda installed yet you can follow the directions provided by the [official guide](https://conda.io/projects/conda/en/latest/user-guide/install/linux.html) (choose between either `Anaconda` and `Miniconda` distribution).

To create and activate the provided environment refer to the following steps:

```bash
dmbn-torch$ conda env create -f environment.yml
dmbn-torch$ source activate DMBN-env
```

> OPTIONAL: if you intend to modify the net and/or want to check its structure you have to install `pygraphviz` following these steps

```bash
dmbn-torch$ sudo apt-get install graphviz graphviz-dev
dmbn-torch$ pip install pygraphviz
```


# Future Steps

- Add multiplicative weights for representation merging (modify `MM_Add`)
- Embed time to same dimension as hidden multimodal representation and add it
- Handle missing observations in one modality
- Add transformations to image dataset
