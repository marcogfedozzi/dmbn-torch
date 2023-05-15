__all__ = ["CheckpointManager", "get_training_params", "get_model_params"]

import yaml
from enum import Enum, auto
from typing import TypedDict, Literal
import inspect
import torch.nn as nn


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

EMB_SOFTNESS = Literal['soft', 'cropped', 'hard']
_emb_activations = {
	'soft':     nn.Tanh,
	'tanh':     nn.Tanh,
	'cropped':  nn.ReLU6,
	'relu6':    nn.ReLU6,
	'hard':     nn.ReLU,
	'relu':     nn.ReLU
}

class TrainingParams(yaml.YAMLObject):
    yaml_tag = u'!TrainingParams'

    def __init__(self, epochs, warmup, checkpoints, lr_cycle):
        self.epochs = epochs
        self.warmup = warmup
        self.checkpoints = checkpoints
        self.lr_cycle = lr_cycle

    def set_cycle(self):
        try:
            self.lr_cycle
        except AttributeError:
            self.lr_cycle = self.warmup

    def get_checkpoints(self):
        """
        CP are assumed to be in the shape
        
        - cp_name1: epoch_num1
        - cp_name2: epoch_num2
        ...
        
        and will bre reformatted as

        - epoch_num1: [cp_name1, cp_namek]
        ...      
        """
        d = {}
        for cp_name, epoch_num in self.checkpoints.items():
            epoch_num = int(epoch_num)
            try: cp_key = CHECKPOINTS[cp_name.upper()]
            except KeyError:
                print(f"WARN: unrecognized checkpoint key {cp_name}, will be ignored")
                continue
            try:
                d[epoch_num].append(cp_key)
            except KeyError:
                d[epoch_num] = [cp_key,]
        return d
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}: ({self.epochs} {self.warmup} {self.checkpoints})"

    def __call__(self):
        return vars(self)


class ModelParams(yaml.YAMLObject):
    yaml_tag = u'!ModelParams'

    def __init__(self, name, merged_size, split_head, npf_kwargs, time_kwargs, embedding_kwargs):
        self.name = name
        self.merged_size = merged_size
        self.split_head = split_head
        self.npf_kwargs = npf_kwargs
        self.time_kwargs = time_kwargs
        self.embedding_kwargs = embedding_kwargs
    
    def set_args(self):

        for d_name in ('npf_kwargs', 'embedding_kwargs', 'time_kwargs'):
            try:
                self.__getattribute__(d_name)
            except AttributeError:
                self.__setattr__(d_name, {})
                continue
            
            try:
                d = self.__getattribute__(d_name)
                d['activation'] = _emb_activations[d['activation']]
            except KeyError:
                continue
    
    def __call__(self):
        return vars(self)
            
class DatasetParams(yaml.YAMLObject):
    yaml_tag = u'!DatasetParams'

    def __init__(self, name, augmentation):
        self.name = name
        self.augmentation = augmentation
    
    def __call__(self):
        return vars(self)

class CheckpointManager():
    def __init__(self, checkpoints, start_epoch = 0, to_save = True):
        self.to_save = to_save
        self.checkpoint_epochs = checkpoints
        self.checkpoints = self._load_checkpoint_foos_(checkpoints)
        self.epoch = start_epoch
        self.status = {}
        self.kwargs = {}
    
    def set_context(self, **kwargs):
        self.kwargs.update(kwargs)

    def step(self, **kwargs):
        """
        Run every function that should be active at the current checkpoint.
        """

        self.epoch = kwargs['epoch']

        # get functions to activate at current epoch
        foo_list = self._get_active_keys_()
        kwargs.update(self.kwargs)

        for foo in foo_list:
            self.status.update(self._clean_kwargs_func_call_(foo, kwargs))
        
        return self.status
    
    def _clean_kwargs_func_call_(self, foo, kwargs):
        """Only select the kwargs needed to the function"""
        sig = inspect.signature(foo)
        f_keys = [param.name for param in filter(lambda v: v.kind == v.POSITIONAL_OR_KEYWORD, sig.parameters.values())]
        f_kwargs = {k: v for k, v in filter(lambda kv: kv[0] in f_keys, kwargs.items())}
        out = foo(**f_kwargs)
        return {} if out is None else out

    def _get_active_keys_(self):
        return [v for k, vl in filter(lambda kv: self.epoch%kv[0] == 0, self.checkpoints.items()) for v in vl]

    def _load_checkpoint_foos_(self, checkpoints):
        d = {}
        for epoch_num, foo_names in checkpoints.items():
            if not epoch_num in d:
                d[epoch_num] = []
            d[epoch_num] += [f for foo_name in 
                                filter(lambda fn : not(fn==CHECKPOINTS.SAVE and not self.to_save), foo_names) 
                                for f in CP_DICT[foo_name]
                            ]
        return d
    
    def get_checkpoint_epoch(self, checkpoint_name):
        """
        checkpoint_name must be either a string or a member of the CHECKPOINTS enum
        """

        if isinstance(checkpoint_name, str):
            try: checkpoint_name = CHECKPOINTS[checkpoint_name.upper()]
            except KeyError: raise KeyError(f"Unrecognized checkpoint entry {checkpoint_name}")
        elif not isinstance(checkpoint_name, CHECKPOINTS):
            raise AttributeError("Expected the key to be either a string or a CHECKPOINT enum entry")
        for epoch, checkp_list in self.checkpoint_epochs.items():
            if checkpoint_name in checkp_list: return epoch
        
        return None

    
def get_training_params(datapath, to_save=True):
    with open(datapath, 'r') as f:
        tp = yaml.load(f, yaml.Loader)
    tp.set_cycle()
    cp = CheckpointManager(tp.get_checkpoints(), to_save=to_save)

    return tp.epochs, tp.warmup, tp.lr_cycle, cp


def get_model_params(datapath):
    with open(datapath, 'r') as f:
        tp = yaml.load(f, yaml.Loader)
    
    tp.set_args()
    
    return tp.name, tp.merged_size, tp.split_head, tp.npf_kwargs, tp.time_kwargs, tp.embedding_kwargs

def get_dataset_params(datapath):
    with open(datapath, 'r') as f:
        tp = yaml.load(f, yaml.Loader)
    return tp.name, tp.augmentation

def main():
    dp = "configs/test_ignr.yml"

    with open(dp, 'r') as f:
        tp = yaml.load(f, yaml.Loader)

    cp = CheckpointManager(tp.get_checkpoints())
    print(cp.checkpoints)

if __name__=="__main__":
    main()