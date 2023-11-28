__all__=["InstanceConfig", "Augmentation", "hydra_instantiate", "ClassificationConfig"]

############################################
# WARN: do not use this file, as this copy is only needed for compatibility with
# loading older model checkpoints. Use the one in dmbn_root/dmbn/config.py instead.
############################################

from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, Any
import torch.nn as nn
from hydra.utils import get_class
from omegaconf import  MISSING
import dmbn.typing.joints as DTJ
import dmbn.typing.frames as DTF
from omegaconf import OmegaConf

try:
    OmegaConf.register_new_resolver(name="model",           resolver= lambda cls: get_class(cls))
    OmegaConf.register_new_resolver(name="activation",      resolver= lambda cls: _emb_activations[cls])
    OmegaConf.register_new_resolver(name="ppc_encoding",    resolver= lambda cls: _ppc_encoding[cls])
    OmegaConf.register_new_resolver(name="frame_encoding",    resolver= lambda cls: _frame_encoding[cls])
except ValueError:
    # silently ignore if already registered
    pass

_emb_activations = {
	'soft':     nn.Tanh,
	'tanh':     nn.Tanh,
	'cropped':  nn.ReLU6,
	'relu6':    nn.ReLU6,
	'hard':     nn.ReLU,
	'relu':     nn.ReLU
}

_ppc_encoding = {
    'default':              DTJ.StochasticAngleJoints,
    'deterministic':        DTJ.DeterministicAngleJoints,
    'stochastic':           DTJ.StochasticAngleJoints,
    'sin-cos':              DTJ.DeterministicSinCosJoints,
    'sincos':               DTJ.DeterministicSinCosJoints,
    'sc':                   DTJ.DeterministicSinCosJoints,
    'gaussian-sin-cos':     DTJ.StochasticGaussianSinCosJoints,
    'stochastic-sin-cos':   DTJ.StochasticGaussianSinCosJoints,
    'gsc':                  DTJ.StochasticGaussianSinCosJoints,
    'vonmises-sin-cos':     DTJ.StochasticVonMisesSinCosJoints,
    'vsc':                  DTJ.StochasticVonMisesSinCosJoints,
}

_frame_encoding = {
	'default':              DTF.StochasticFrames,
	'deterministic':        DTF.DeterministicFrames,
    'stochastic':           DTF.StochasticFrames
}

########################

@dataclass
class _ACT_():
    # WARN: notice the slight abuse of notation, as `activation` will contain
    # a nn.Module, that is not accepted by OmegaConf being not a primary type.
    # The workaround is to insert the value afterwards, in principle going against
    # OmegaConf rules and best practices.
    #activation_fn: str = "relu"

    activation: Any = nn.ReLU #field(init=False)
    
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
class Embedding():
    normed: bool = False
    activation: Any = MISSING

    _target_: str = 'config.Embedding'

@dataclass
class Time():
    time_encoding: str = "context" # ('channel', 'context', 'context-reproject', 'none')
    time_support: str = "continuous" # ('continuous', 'discrete', 'ffn')
    normed: bool = False
    invert_join: bool = False
    ffn_scale: float = 1.0
    activation: Any = MISSING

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
    ppc_encoding:   Any = MISSING # (default, deterministic, sin-cos)
    frame_encoding: Any = MISSING # (default, deterministic, stochastic)
    generate_variance:  Optional[bool]  = None
    modality_names:     Tuple[str, str] = field(default_factory=lambda: ())
    data_fraction: float = 1.0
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
    is_post:    bool            = True # whether the net samples are appended before or after the xNP
    _target_:   str             = 'config.VariationalSubnet'

Variational = VariationalSubnet # tapullo to load old checkpoints


@dataclass
class ImageSubnet:
    name:       str | None      = 'frame-submodel'      # e.g. resnet50, vit_b_16, swin_b, inception_v3, etc
    weights:    str | None      = None
    unfreeze_from: str | None   = None # name of the first layer to unfreeze, if None freeze all, if 'all' unfreeze all
    warmup:     int             = 1000
    kwargs:     Dict[str, Any]  = field(default_factory=lambda: {})
    encoding:   Any             = MISSING # (default, deterministic, stochastic)
    _target_:   str             = 'config.ImageSubnet'

@dataclass
class PPCSubnet:
    name:       str | None      = 'joint-submodel'      # e.g. resnet50, vit_b_16, swin_b, inception_v3, etc
    type:       str | None      = 'fcn' # (fcn, transformer)    
    encoding:   Any             = MISSING # (default, deterministic, stochastic, sin-cos)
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
    pretrained_AE_freeze:   bool            = True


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
    loaded_version: str = 'last'
    batch: int = 4
    compile: bool = False
    lr_slow_start: int = 0
    no_save: bool = False
    verbose: int = 2
    loss:    Optional[str] = None
    loss_beta: float = 0.5
    loss_latent: float = 0.0 # weight of the loss in the latent space
    test: bool = True
    clip_grad: float = 0.5
    benchmark: bool = False
    deterministic_seed: bool = True

    def __post_init__(self):
        if self.lr_cycle is None:
            self.lr_cycle = self.warmup//2
        
        self.verbose = max(40-10*self.verbose, 10)

@dataclass
class InstanceConfig:
    _target_:   str         = 'config.InstanceConfig'
    train:      Training    = field(default_factory=Training)
    model:      Model       = field(default_factory=Model)
    dataset:    Dataset     = field(default_factory=Dataset)

    def __post_init__(self):
        # If has variational path do not generate variance

        assert issubclass(self.model.ppc_subnet.encoding, DTJ.IStochasticJoints) == issubclass(self.model.image_subnet.encoding, DTF.IStochasticFrames), \
        f"Both modalities need to be either stochastic or deterministic, not mixed. PPC: {self.model.ppc_subnet.encoding}, Image: {self.model.image_subnet.encoding}"

        assert not (issubclass(self.model.ppc_subnet.encoding, DTJ.IStochasticJoints) and (self.train.loss_beta is None)), \
        f"If the ppc encoding is stochastic, the beta weight in the loss must be specified. PPC: {self.model.ppc_subnet.encoding}, beta: {self.train.loss_beta}"

        self.dataset.params.generate_variance = issubclass(self.model.ppc_subnet.encoding, DTJ.IStochasticJoints)

        self.model.split_head = self.dataset.params.generate_variance
        
        if self.train.loss == None:
            self.train.loss = "gnllloss-beta" if self.model.split_head else "mse"

        self.dataset.params.ppc_encoding = self.model.ppc_subnet.encoding
        self.dataset.params.frame_encoding = self.model.image_subnet.encoding

        assert not(self.model.time_kwargs.time_encoding == "channel" and self.model.image_subnet.weights is not None), \
            "Using a pretrained image encoder with channel time encoding is not supported yet."

        # TODO: check that the loss type corresponds to the joint type

@dataclass
class ClassificationConfig(InstanceConfig):
    predict_last_obs: bool = False