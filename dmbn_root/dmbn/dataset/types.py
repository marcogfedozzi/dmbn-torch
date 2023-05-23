__all__ = ["MultiTransform", "DatasetParamsDict", "TrainingParamsDict", "DatasetEnum", "TrainingEnum", "TimeSplitDict", "ImageTEnum", "PPCTEnum", "InputTEnum", "ObsTgtSplitterEnum", "TimeInserterEnum", "TimeAugTEnum"]

from typing import TypedDict
from enum import Enum, auto
from torch.nn import Module as M


class MultiTransform(TypedDict):
	all: 			M
	observation: 	M
	target: 		M

class DatasetEnum(Enum):
    DMBN =  auto()
    BAIR =  auto()
  
class TrainingEnum(Enum):
    DEFAULT     = 	auto()
    DEFAULT_ST  = 	auto()
    FULLDS      =	auto()
    TEST        =	auto()


class ImageTEnum(Enum):
    Default = 	auto()
    Normed  =   auto()
    AugMix  =	auto()
    Random  =	auto()

class PPCTEnum(Enum):
    Default = 	auto()
    Normed  =	auto()
    Noise   =	auto()

class InputTEnum(Enum):
    Default = auto()
    Stop    = auto()

class ObsTgtSplitterEnum(Enum):
    NoSplit =	auto()
    Random  =	auto()
    
class TimeInserterEnum(Enum):
    AsChannel   = auto()
    Split       = auto()

class TimeAugTEnum(Enum):
    Default             = auto()
    Discrete            = auto()
    RandomContraction   = auto()

class TrainingParamsDict(TypedDict):
    target_include_observation: bool
    obs_sample_lim:     tuple
    tgt_sample_lim:     tuple
    batch_size:         int
    image_transform:    ImageTEnum
    ppc_transform:      PPCTEnum
    input_transform:    InputTEnum
    obs_tgt_splitter:   ObsTgtSplitterEnum
    time_augmentation:  TimeAugTEnum
    time_inserter:		TimeInserterEnum


class DatasetParamsDict(TypedDict):
    name: 		str
    datapath: 	str
    frame_size: tuple
    ppc_size: 	tuple # ppc: proprioception, "joints", "eef", etc
    frame_mean: tuple # this data is collected only on the training set
    frame_std: 	tuple
    ppc_mean:   tuple
    ppc_std: 	tuple
    ppc_pattern_name: str # pattern for the name of the csv file containing ppc data


TimeSplitDict = {
    "channel":  TimeInserterEnum.AsChannel,
    "split":    TimeInserterEnum.Split,
}