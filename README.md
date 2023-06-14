# Deep Modality Blending Network

This is a reimplementation of the code presented in [DMBN](https://github.com/hypothe/Deep-Modality-Blending-Networks)



# Conda Envs

## Main Env

A Conda environment is provided with all the libraries needed to run the model. If you don't have Conda installed yet you can follow the directions provided by the [official guide](https://conda.io/projects/conda/en/latest/user-guide/install/linux.html) (choose between either `Anaconda` and `Miniconda` distribution).

To create and activate the provided environment refer to the following steps:

```bash
dmbn-torch$ conda env create -f envs/environment.yml
dmbn-torch$ source activate dmbn-env
```

> OPTIONAL: if you intend to modify the net and/or want to check its structure you have to install `pygraphviz` following these steps

```bash
dmbn-torch$ sudo apt-get install graphviz graphviz-dev
dmbn-torch$ pip install pygraphviz
```

## BAIR Env

In the `envs` folder you can notice the presence of a second environment file, `bair_environment.yml`. This contains `tensorflow-cpu` (and its dependencies) needed to decompress the images presented in the . If you plan to use this dataset, follow these steps:
- deactivate the `dmbn-env` conda envinronment
```bash
(dmbn-env)/.../dmbn-torch$ conda deactivate
```
- create and activate the `bair-env` one
```bash
dmbn-torch$ conda env create -f envs/bair_environment.yml
dmbn-torch$ source activate bair-env
```
> NOTE: this `env` is meant to be used only with the BAIR-refactoring script (see [BAIR Robot Pushing Dataset](#bair-robot-pushing-dataset)) and deactivated in favor of the `dmbn-env` one to use any other training or validating script.

# Datasets

## DMBN Dataset 🤖

The dataset here utilized is a refactored version of the [original one](https://github.com/myunusseker/Deep-Modality-Blending-Networks/tree/main/data/data2020).
It is not stored in this repository in order to avoid data replication.

The dataset can be downloaded and refactored using the following command link:

```bash
dmbn-torch$ bash utils/dmbn_dataset_refactor.sh -d
```

## BAIR Robot Pushing Dataset 🤖

A second, larger, dataset can be used to test the functionalities of the model. It is a refactored verions of the [BAIR Robot Pushing Dataset](https://drive.google.com/file/d/1vbDUdo3REMb_2K-olvdZiuJdEe0-fcpp/view). Since the dataset is saved in a TensorFlow-specific format, the refactoring is done with a python script, and needs to have `tensorflow` installed on the system (see [BAIR Env](#bair-env) section for info about the provided environment). This procedure simply consists in unpacking the `tfrecords` and storing the images as png files. Not fancy, but effective.

Due to the large size of the original dataset (~30GB) it will not be installed automatically by the provided script, and you have to download it manually. It can be extracted everywhere on the system (that your use has access to) and its location provided to the python refactoring script on the command line.

The script can be run with:
```bash
(bair-env)/.../dmbn-torch$ python utils/dmbn_dataset_refactor.py -n <path-to-BAIR-dataset>
```

# Singularity

A [Singularity](https://singularity-userdoc.readthedocs.io/en/latest/index.html) [recipe](dmbn-torch.def) is provided to build a self-contained environment that can be used to run the training, instead of the conda one.

> ⚠️ **WARN**: when isntalling and using `singularity` make sure to **not** be within an active `conda` environment, as the two do not play well together!

## Build

```bash
.../dmbn-torch$ singularity build --nv --fakeroot dmbn-train.sif dmbn-train.def
```

> **NOTE**: the `--nv` flag exposes the hosts' NVIDIA driver to the container, instead of downloading new ones inside the image. The `--fakeroot` flag allows to run the build commands as root within the container, necessary to install packages.

> ⚠️ **WARN**: the image size contains only the libraries needed for the model's training, but is nevertheless quite heavy at around ~5GB

## Run

```bash
.../dmbn-torch$ singularity run --nv -c --bind ./:$HOME dmbn-torch.sif <config-parameters>
```

Where the `<config-parameters>` represent the list - in `hydra` format `key=value` - of parameters to pass to the training script, *e.g.*:

```bash
.../dmbn-torch$ singularity run --nv -c --bind ./:$HOME dmbn-torch.sif model=dmbn model.name=test train=debug dataset/params=dmbn
```

> **NOTE**: the `--nv` flag, as above, exposes the host's NVIDIA drivers to allow training on the GPU. The `-c` flag is instead used to isolate the container filesystem from the host one, beside the `dmbn-torch` directory that is instead bounded with `--bind`, as there is no need to share other directories.

---

# Notes

### ffmpeg pytorchvision issue

You might encounter the following error message  
`ffmpeg: error while loading shared libraries: libopenh264.so.5: cannot open shared object file: No such file or directory`

Some functionalities of `ffmpeg` are missing in the version shipped with `pytorchvision` (mostly due to licenses) and therefore make it impossible to save animation/video (used here in [sequence_generation.ipynb](notebook/sequence_generation.ipynb)). If this happens you can follow the workaround presented in this [gist](https://gist.github.com/Wilann/a187a3aebc19914605bc6a7bd90b7986).

### Pytorch2.0 GLIBCXX_3.4.29 issue

Try the following

```bash
sudo add-apt-repository ppa:ubuntu-toolchain-r/test # Ignore if not ubuntu
sudo apt-get update
sudo apt-get install gcc-4.9
sudo apt-get upgrade libstdc++6
```

See [here](https://stackoverflow.com/questions/65349875/where-can-i-find-glibcxx-3-4-29).