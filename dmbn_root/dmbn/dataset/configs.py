__all__ = ["DatasetParams"]

from dmbn.dataset.types import (
    DatasetEnum,TrainingEnum, TimeSplitDict,
    DatasetParamsDict,TrainingParamsDict,
    ImageTEnum,PPCTEnum,InputTEnum,
    ObsTgtSplitterEnum,TimeInserterEnum,TimeAugTEnum)

import logging

DMBN_params = DatasetParamsDict(
    name="DMBN",
    datapath="data/data_dmbn",
    frame_size=(3,128,128),
    ppc_size=(7,),
    frame_mean=(0.1618, 0.1679, 0.1645),
    frame_std=(0.2066, 0.2188, 0.2173),
    ppc_mean=(-1.8209e-02, -4.0335e-01, -1.6729e+00, -1.0628e+00, -1.7854e+00,
    8.8437e-04, -1.0152e-02),
    ppc_std=(0.3618, 0.4529, 0.5881, 0.3267, 1.7403, 0.0219, 0.0267),
    ppc_pattern_name="joint_{0}.txt"
)

BAIR_params = DatasetParamsDict(
    name="BAIR-robot-push",
    datapath="data/data_bair",
    frame_size=(3,128,128),
    ppc_size=(3,),
    frame_mean=(0.5585, 0.5536, 0.5097),
    frame_std=(0.3030, 0.3096, 0.3128),
    ppc_mean=(0.6368, -0.0334,  0.2232),
    ppc_std=(0.1237, 0.1359, 0.0373),
    ppc_pattern_name="eef_{0}.csv"
)

DefaultTraining_params = TrainingParamsDict(
    target_include_observation=True,
    obs_sample_lim=(1,5),
    tgt_sample_lim=(1,5),
    batch_size=4,
    image_transform=ImageTEnum.Random,
    ppc_transform=PPCTEnum.Noise,
    input_transform=InputTEnum.Stop,
    obs_tgt_splitter=ObsTgtSplitterEnum.Random,
    time_augmentation=TimeAugTEnum.RandomContraction,
    time_inserter=TimeInserterEnum.AsChannel
)

FullDSTraining_params = TrainingParamsDict(
    target_include_observation=True,
    obs_sample_lim=(-1,-1),
    tgt_sample_lim=(-1,-1),
    batch_size=1,
    image_transform=ImageTEnum.Default,
    ppc_transform=PPCTEnum.Default,
    input_transform=InputTEnum.Default,
    obs_tgt_splitter=ObsTgtSplitterEnum.NoSplit,
    time_augmentation=TimeAugTEnum.Default,
    time_inserter=TimeInserterEnum.AsChannel
)

TestTraining_params = TrainingParamsDict(
    target_include_observation=True,
    obs_sample_lim=(1,1),
    tgt_sample_lim=(1,1),
    batch_size=2,
    image_transform=ImageTEnum.Default,
    ppc_transform=PPCTEnum.Default,
    input_transform=InputTEnum.Default,
    obs_tgt_splitter=ObsTgtSplitterEnum.Random,
    time_augmentation=TimeAugTEnum.Default,
    time_inserter=TimeInserterEnum.AsChannel
)

class DatasetParams():
    def __init__(self, logger: logging.Logger = None):
        self.dsp = {
            DatasetEnum.DMBN: DMBN_params,
            DatasetEnum.BAIR: BAIR_params
            }
        self.trp = {
            TrainingEnum.DEFAULT:       DefaultTraining_params,
            TrainingEnum.FULLDS:        FullDSTraining_params,
            TrainingEnum.TEST:          TestTraining_params
        }

        self.logger = logger
    
    def __call__(self, dataset_type, training_type, timesplit_type, **kwargs):
        print(dataset_type, training_type, timesplit_type)

        dst = self._parse_type_(dataset_type, DatasetEnum, self.dsp, **kwargs)
        if dst is None:
            raise ValueError(f"Unrecognized dataset type/name {dataset_type}")
        
        assert timesplit_type in TimeSplitDict.keys(), f"time representation {timesplit_type} unknown, must be one of {list(TimeSplitDict.keys())}"
        
        dst["time_inserter"] = TimeSplitDict.get(timesplit_type, None)
        
        trt = self._parse_type_(training_type, TrainingEnum, self.trp, **kwargs)
        if trt is None:
            raise ValueError(f"Unrecognized training type/name {training_type}")

        return dst, trt
    
    def _parse_type_(self, query, enum_type, dict_p, **kwargs):
        """Get the DictParams associated to the query, which can be either an enum or a string"""
        print(query)
        if isinstance(query, enum_type): return dict_p.get(query, None)
        elif isinstance(query, str):

            for entry in enum_type:
                if entry.name.upper() == query.upper(): 
                    d = dict_p.get(entry, None)
                    

                    for k in d.keys():
                        if k in kwargs and kwargs[k] is not None:
                            d[k] = kwargs[k]

                    if self.logger is not None:  self.logger.debug(f"[{enum_type.__name__}] params: {d}")
                    
                    return d
        return None