__all__ = ["get_dataset_params"]

from typing import TypedDict


class DatasetParams(TypedDict):
    name: 		str
    datapath: 	str
    frame_size: tuple
    ppc_size: 	tuple # ppc: proprioception, "joints", "eef", etc
    frame_mean: tuple # this data is collected only on the training set
    frame_std: 	tuple
    ppc_mean:   tuple
    ppc_std: 	tuple
    ppc_pattern_name: str # pattern for the name of the csv file containing ppc data
    target_include_observation: bool
    obs_sample_lim: tuple
    tgt_sample_lim: tuple

def get_dataset_params(dataset_name="DMBN"):
    pass