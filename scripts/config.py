__all__=[""]

from dataclasses import dataclass, InitVar, field
from enum import Enum, auto
from typing import Dict, Callable
import torch.nn as nn
import hydra
from hydra.core.config_store import ConfigStore
import inspect
from omegaconf import OmegaConf, DictConfig
from typing import Any

from dmbn.utils import save_checkpoint, print_stats, valid_checkpoint, plot_frames_save_joints

class CHECKPOINTS(Enum):
    SAVE    = auto()
    PRINT   = auto()
    PLOT    = auto()
    VALID   = auto()

CP_DICT = {
    CHECKPOINTS.SAVE:   [save_checkpoint,],
    CHECKPOINTS.PRINT:  [print_stats,],
    CHECKPOINTS.PLOT:   [plot_frames_save_joints],
    CHECKPOINTS.VALID:  [valid_checkpoint,]
}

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
  _target_: str = '__main__.Embedding'
  normed: bool = False

@dataclass
class Time(_ACT_):
  _target_: str = '__main__.Time'
  time_encoding: str = "context"
  time_support: str = "continuous"
  normed: bool = False
  invert_join: bool = False

########################

@dataclass
class Dataset:
   name:                str = "DMBN"
   augmentation:        str = "DEFAULT"
   time_representation: str = "channel"

@dataclass
class Model:
    name:               str         = "dmbn"
    npf_kwargs:         NPF         = field(default_factory=NPF)
    time_kwargs:        Time        = field(default_factory=Time)
    embedding_kwargs:   Embedding   = field(default_factory=Embedding)
    merged_size: int = 1024
    split_head: bool = True

@dataclass
class Training:
    _target_: str = '__main__.Training'
    epochs: int = 10000
    warmup: int = 0
    checkpoints: Dict[str, int] = field(default_factory=lambda: {})
    lr_cycle: int | None = None
    load: bool = False
    batch: int = 4
    compile: bool = False
    lr_slow_start: int | None = None
    no_save: bool = False
    verbose: int = 2

    def __post_init__(self):
        if self.lr_cycle is None:
            self.lr_cycle = self.warmup
        
        self.verbose = max(40-10*self.verbose, 10)

@dataclass
class InstanceConfig:
    train:      Training    = field(default_factory=Training)
    model:      Model       = field(default_factory=Model)
    dataset:    Dataset     = field(default_factory=Dataset)

cs = ConfigStore.instance()
cs.store(name="pippo_config", node=InstanceConfig)

def _update_activation_(cfg_obj: DictConfig):
    def _recurse_(d):
        for v in d.values():
            if isinstance(v, dict) or isinstance(v, DictConfig):
                if "activation_fn" in v.keys():
                    v["activation"] = _emb_activations[v["activation_fn"]]
                else:
                    _recurse_(v)
    
    _recurse_(cfg_obj.model)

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