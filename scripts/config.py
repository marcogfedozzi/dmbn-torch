__all__=["InstanceConfig", "Augmentation", "hydra_instantiate"]

############################################
# WARN: do not use this file, as this copy is only needed for compatibility with
# loading older model checkpoints. Use the one in dmbn_root/dmbn/config.py instead.
############################################

from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List, Any
import torch.nn as nn
import hydra
from hydra.utils import get_class
from hydra.core.config_store import ConfigStore
from omegaconf import  DictConfig, MISSING
from dmbn import LitDMBN, LitAE
from omegaconf import OmegaConf

from functools import partial

OmegaConf.register_new_resolver(name="model", resolver= lambda cls: get_class(cls))
OmegaConf.register_new_resolver(name="activation", resolver= lambda cls: _emb_activations(cls))

_emb_activations = {
	'soft':     nn.Tanh,
	'tanh':     nn.Tanh,
	'cropped':  nn.ReLU6,
	'relu6':    nn.ReLU6,
	'hard':     nn.ReLU,
	'relu':     nn.ReLU
}

########################

@dataclass
class _ACT_():
    # WARN: notice the slight abuse of notation, as `activation` will contain
    # a nn.Module, that is not accepted by OmegaConf being not a primary type.
    # The workaround is to insert the value afterwards, in principle going against
    # OmegaConf rules and best practices.
    activation_fn: str = "relu"
    activation: Any = None #field(init=False)
    
    #def __post_init__(self):
    #    self.activation = _emb_activations[self.activation_fn]

########################

@dataclass
class NPF:
    name: str  = "CNP"
    nhead: int = 8
    num_encoder_layers: int = 1
    num_decoder_layers: int = 1

@dataclass
class Embedding(_ACT_):
  normed: bool = False
  _target_: str = 'config.Embedding'

@dataclass
class Time(_ACT_):
  time_encoding: str = "context" # ('channel', 'context', 'context-reproject', 'none')
  time_support: str = "continuous" # ('continuous', 'discrete', 'ffn')
  normed: bool = False
  invert_join: bool = False
  ffn_scale: float = 1.0
  _target_: str = 'config.Time'

@dataclass
class MultimodalWeightSampler():
    type:           str         = "constant" # (constant, random, random-incremental)
    alpha:          Any         = 1.0 # float or List[float]
    final_alpha:    Any         = 1.0 # float or List[float]
    warmup:         int | None  = 1000
    scale:          str | None  = 'log' # (log, linear)
    _target_:       str         = 'config.MultimodalWeightSampler'

@dataclass
class Augmentation:
    target_include_observation: bool = True
    image_transform:    str = "default" # (default, normed, augmix, random)
    ppc_transform:      str = "default" # (default, normed, noise)
    input_transform:    str = "default" # (default, stop)
    obs_tgt_splitter:   str = "random"  # (no_split, random, random-subsequence)
    obs_tgt_splitter_kwargs: Dict[str, Any] = field(default_factory=lambda: {})
    time_augmentation:  str = "default" # (default, discrete, random_contraction)
    time_inserter:      str = "channel" # ('channel', 'context', 'context-reproject', 'none')
    time_representation: str = "absolute" # ('absolute', 'relative', 'dilated', 'random_shift')
    _target_:           str = 'config.Augmentation'
    
@dataclass
class DatasetParams:
    name: 		str
    datapath: 	str
    savepath:   str
    frame_size: tuple
    ppc_size: 	tuple # ppc: proprioception, "joints", "eef", etc
    frame_mean: tuple # this data is collected only on the training set
    frame_std: 	tuple
    ppc_mean:   tuple
    ppc_std: 	tuple
    ppc_pattern_name:   str # pattern for the name of the csv file containing ppc data
    generate_variance:  Optional[bool]  = None
    modality_names:     Tuple[str, str] = field(default_factory=lambda: ())
    _target_:   str = 'config.DatasetParams'


@dataclass
class VariationalSubnet:
    beta:     float | None      = None # 1e-4
    capacity:   int | None      = None # 8
    warmup:     int             = 0
    wait:       int             = 0 # the number of epochs to wait before starting teh training (var net is essentialy frozen until `wait` epochs are reached`)
    deep:       bool            = False
    valid_samples: int          = 100
    informed_prior: bool        = False
    share_net_post_prior: bool  = False
    regularize_posterior: bool  = False
    _target_:   str        = 'config.VariationalSubnet'

Variational = VariationalSubnet # tapullo to load old checkpoints


@dataclass
class ImageSubnet:
    name:       str | None      = 'frame-submodel'      # e.g. resnet50, vit_b_16, swin_b, inception_v3, etc
    weights:    str | None      = None
    unfreeze_from: str | None   = None # name of the first layer to unfreeze, if None freeze all, if 'all' unfreeze all
    warmup:     int             = 1000
    kwargs:     Dict[str, Any]  = field(default_factory=lambda: {})
    _target_:   str             = 'config.ImageSubnet'

@dataclass
class PPCSubnet:
    name:       str | None      = 'joint-submodel'      # e.g. resnet50, vit_b_16, swin_b, inception_v3, etc
    type:       str | None      = 'fcn' # (fcn, transformer)    
    layer_params:     Dict[str, Any]  = field(default_factory=lambda: {})
    num_layers:       int       = 1
    _target_:   str             = 'config.PPCSubnet'

########################

@dataclass
class Dataset:
   params:              DatasetParams   = MISSING # field(default_factory=DatasetParams)
   name:                str             = "DMBN"
   augmentation:        Augmentation    = field(default_factory=Augmentation)

@dataclass
class Model:
    type:                   Any         = MISSING #field(default_factory=lambda : LitDMBN) # (LitDMBN, LitAE)
    name:                   str         = "dmbn"
    npf_kwargs:             NPF         = field(default_factory=NPF)
    time_kwargs:            Time        = field(default_factory=Time)
    embedding_kwargs:       Embedding   = field(default_factory=Embedding)
    variational_subnet:     VariationalSubnet = field(default_factory=VariationalSubnet)
    image_subnet:           ImageSubnet = field(default_factory=ImageSubnet)
    ppc_subnet:             PPCSubnet   = field(default_factory=PPCSubnet)
    mmw_sampler:            MultimodalWeightSampler = field(default_factory=MultimodalWeightSampler)
    embedding_size:         int         = 128
    merged_size:            int         = 1024
    split_head:             bool        = True
    modality_names:         Tuple[str, str] = field(default_factory=lambda: ())
    pretrained_AE_name:     Optional[str]   = None
    pretrained_AE_path:     Optional[str]   = '.'


@dataclass
class Training:
    _target_: str = 'config.Training'
    min_epochs: int = 0
    epochs: int = 10000
    wait: int = 0
    warmup: int = 0
    checkpoints: Dict[str, Optional[int]] = field(default_factory=lambda: {})
    lr_cycle: int | None = None
    load: bool = False
    batch: int = 4
    compile: bool = False
    lr_slow_start: int = 0
    no_save: bool = False
    verbose: int = 2
    loss:    Optional[str] = None
    loss_beta: float = 0.5
    test: bool = True
    clip_grad: float = 0.5
    benchmark: bool = False

    def __post_init__(self):
        if self.lr_cycle is None:
            self.lr_cycle = self.warmup
        
        self.verbose = max(40-10*self.verbose, 10)

@dataclass
class InstanceConfig:
    _target_:   str         = 'config.InstanceConfig'
    train:      Training    = field(default_factory=Training)
    model:      Model       = field(default_factory=Model)
    dataset:    Dataset     = field(default_factory=Dataset)

    def __post_init__(self):
        # If has variational path do not generate variance
        self.dataset.params.generate_variance = self.model.variational_subnet.beta is None
        self.model.split_head = self.dataset.params.generate_variance
        
        if self.train.loss == None:
            self.train.loss = "gnllloss-beta" if self.model.split_head else "mse"

        assert not(self.model.time_kwargs.time_encoding == "channel" and self.model.image_subnet.weights is not None), \
            "Using a pretrained image encoder with channel time encoding is not supported yet."

def _update_activation_(cfg_obj: DictConfig):
    def _recurse_(d):
        for v in d.values():
            if isinstance(v, dict) or isinstance(v, DictConfig):
                if "activation_fn" in v.keys():
                    v["activation"] = _emb_activations[v["activation_fn"]]
                else:
                    _recurse_(v)
    
    _recurse_(cfg_obj.model)

cs = ConfigStore.instance()
cs.store(name="dmbn_config", node=InstanceConfig)

def hydra_instantiate(cfg: InstanceConfig):
    """
    This workaround forcefully inserts the activation functions classes
    into the DictConfig, even though their type wouldn't be accepted by
    OmegaConf on initialization. We lose a bit of control in favor of ease of use.
    """

    obj = hydra.utils.instantiate(cfg)
    _update_activation_(obj)

    return obj



@hydra.main(config_path="../configs", config_name="config", version_base='1.2')
def main(_cfg: InstanceConfig):

    obj = hydra_instantiate(_cfg)
    print(obj)


if __name__=="__main__":
    main()