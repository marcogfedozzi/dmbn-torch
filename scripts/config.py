from dataclasses import dataclass, InitVar, field
from enum import Enum, auto
from typing import Dict, Callable
import torch.nn as nn
import hydra
from hydra.core.config_store import ConfigStore
import inspect
from omegaconf import OmegaConf, DictConfig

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
    activation: str = "relu"
    activation_fn: nn.Module = field(init=False)
    def __post_init__(self):
        self.activation_fn = _emb_activations[self.activation]

########################

@dataclass
class NPF:
    name: str
    nhead: int = 8
    num_encoder_layers: int = 1
    num_decoder_layers: int = 1

@dataclass
class Embedding(_ACT_):
  normed: bool = False

@dataclass
class Time(_ACT_):
  time_encoding: str = "context"
  time_support: str = "continuous"
  normed: bool = False
  invert_join: bool = False

########################

@dataclass
class Dataset:
   name: str
   augmentation: str
   time_representation: str = "channel"

@dataclass
class Model:
    name: str
    npf_kwargs: NPF
    time_kwargs: Time
    embedding_kwargs: Embedding
    merged_size: int = 1024
    split_head: bool = True

@dataclass
class Training:
    epochs: int = 10000
    warmup: int = 0
    checkpoints: Dict[str, int] = field(default_factory=lambda: {})
    lr_cycle: int = None
    load: bool = False
    batch: int = 4
    compile: bool = False
    lr_slow_start: int = None
    no_save: bool = False
    verbose: int = 2

    def __post_init__(self):
        if self.lr_cycle is None:
            self.lr_cycle = self.warmup
        
        self.verbose = max(40-10*self.verbose, 10)

@dataclass
class InstanceConfig:
    train: Training
    model: Model
    dataset: Dataset

cs = ConfigStore.instance()
cs.store(name="pippo_config", node=InstanceConfig)

@hydra.main(config_path="tmp_ignr", config_name="config_ignr", version_base='1.1')
def main(_cfg: InstanceConfig):

    obj = hydra.utils.instantiate(_cfg)
    print(obj)

if __name__=="__main__":
    main()