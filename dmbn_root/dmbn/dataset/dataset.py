__all__ = ["DMBNDataset"]

def __dir__():
    return __all__

import torch
from torchvision.datasets.folder import is_image_file
from torch.utils.data import Dataset

from typing import Any, List, Tuple, Dict

import pandas as pd

import os

from skimage.io import imread_collection
from math import ceil
from abc import ABC, abstractclassmethod

# NOTE: frames and joints time sequence have different cardinality (one less joint value thant images)
#   Is the first, the last, or another frame's values those missing?
#   Take care that the starting frame is not exactly identical across different
#   sequences!
#   For now let's discard the last one, as they (inadvertitely?) did in the original paper.

# SEE https://pytorch.org/vision/stable/datasets.html for possible datasets for pretraining


# TODO: Normalization and TimeAddition should not be added to Target Frames/Joints

class DMBNDataset(Dataset):

    def __init__(self,
                dataset_params:         Dict,
                frame_transform,
                sequence_transform,
                ppc_sequence_transform,
                input_transform,
                observation_target_splitter,
                delta_time_generator,
                time_inserter
                ) -> None:
        super().__init__()

        self.root = dataset_params["datapath"]

        self.frame_transform                = frame_transform
        self.sequence_transform             = sequence_transform
        self.ppc_sequence_transform         = ppc_sequence_transform
        self.input_transform                = input_transform
        self.observation_target_splitter    = observation_target_splitter
        self.delta_time_generator           = delta_time_generator
        self.time_inserter                  = time_inserter

        
        self.ppc_encoding = dataset_params["ppc_encoding"]
        self.ppc_encoder = PPCE_Fabric_(self.ppc_encoding)()
        
        self.output_frame_size  = list(dataset_params["frame_size"])
        self.output_ppc_size    = self.ppc_encoder.get_size(list(dataset_params["ppc_size"]))
        if dataset_params.generate_variance:
            self.output_frame_size[0]   *= 2 # double channels for mean+var
            self.output_ppc_size[0]     *= 2

        # ELSE: the network is not supposed to generate the variance, only the mean signal


        self.frame_size = self.time_inserter.get_transformed_size(dataset_params["frame_size"]) # RGB + Time
        self.ppc_size = self.time_inserter.get_transformed_size(self.ppc_encoder.get_size(dataset_params["ppc_size"])) # 
        
        self.csv_name_pattern = dataset_params["ppc_pattern_name"]


        data_fraction = dataset_params["data_fraction"]
        assert data_fraction > 0 and data_fraction <=1.0, f"Invalid fraction of whole dataset specified (must be in 0:1, got {data_fraction})"

        # Images
        self.paths, self.classes = self._get_paths_(self.root)
        self.paths = self.paths[:ceil(len(self.paths)*data_fraction)]
        self.tot_samples = len(self.paths)

        self.current_epoch = 0

        # dataset of images [N,T,C,W,H]
        # N: num sequences in the dataset
        # T: time length of a sequence
        # W: image width
        # H: image height
        # C: image channels (with time as the fourth one, for now)

        # TODO: check how normalization was done (if it was done) on other NPFs, as we don't have a well-defined
        # training set, given that each sequence contains both training and test samples
    

    
    def set_current_epoch(self, epoch):
        self.current_epoch = epoch


    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the full sequence for a batch of videos. The sampling to select conditioning and
        output variables for DMBN has to be implemented downstream or as a transform.

        Note to self: while here an image is represented as Channel first, the actual physical
        implementation utilized by pytorch depends on the physical architecture and optimization.
        """

        # TODO retrieve joint log too

        seq_path = self.paths[idx]
        lbl_name = seq_path.split('/')[-2]
        seq_name = seq_path.split('/')[-1]
        label = self.classes[lbl_name] # assume fixed path structure. Label is numeric

        # WARN: the last image in the sequence is ignored, as per the original paper, in order to align
        # joint and frame sequences
        frames = imread_collection(
            list(f.path for f in sorted(
                filter(lambda f : is_image_file(f.name), os.scandir(seq_path)),
                key=self._get_frame_number_from_path_)
            )
        )

        frames = torch.stack([self.frame_transform["all"](f) for f in frames])

        joints = torch.tensor(pd.read_csv(os.path.join(seq_path, self.csv_name_pattern.replace('{0}', seq_name)), sep=" ", header=None).values)

        assert joints.shape[0] == frames.shape[0], f"[SEQ: {seq_name}] Joints and Frames should have the same number of items, got {frames.shape[0]} {joints.shape[0]}"
        sequence_len = joints.shape[0]
        
        frames = self.sequence_transform["all"](frames)
        
        joints = self.ppc_sequence_transform["all"](joints)

        frames, joints = self.input_transform["all"]([frames, joints])
        
        time_seq = self.delta_time_generator(frames)

        observation, target, idx_o, idx_t = self.observation_target_splitter([frames, joints], self.current_epoch)

        observation = self.input_transform["observation"](observation)
        target      = self.input_transform["target"](target)
            
        # Observation transform
        
        for i in range(observation[0].shape[0]):
            observation[0][i] = self.frame_transform["observation"](observation[0][i])

        observation[0] = self.sequence_transform["observation"](observation[0])
        
        observation[1] = self.ppc_sequence_transform["observation"](observation[1])
        
        # Target transform
        
        for i in range(target[0].shape[0]):
            target[0][i] = self.frame_transform["target"](target[0][i])

        target[0] = self.sequence_transform["target"](target[0])
        
        target[1] = self.ppc_sequence_transform["target"](target[1])

        # PPC Encoding
        observation[1]  = self.ppc_encoder(observation[1])
        target[1]       = self.ppc_encoder(target[1])
        
        # Time Insertion

        observation_times, target_times = [None, None], [None, None]

        # reset the time inserter for each sequence, 
        # used to keep random states consistent for obs and tgt
        self.time_inserter.reset(time_seq, (idx_o, idx_t)) 

        for i_set, i_times, idxs in zip((observation, target), (observation_times, target_times), (idx_o, idx_t)):
            for i in range(len(i_set)):
                i_set[i], i_times[i] = self.time_inserter(i_set[i], time_seq, idxs, sequence_len)

        # NOTE: pad _after_ transformation to not modify the distribution of video features

        return observation, target, observation_times, target_times, label
    
    def __len__(self) -> float:
        return self.tot_samples

    def _get_paths_(self, root) -> Tuple[List[str], Dict[str, int]]:
        """
        Return a list of all the relative paths to the directories containing the frame sequences
        Assume structure:
        root:
        |_ class_0:
            |_ frame0.png
            |_ frame1.png
        |_ class_0:
            |_ frame0.png
        ...
        """

        paths = []
        clss = {}

        for i, cls_ in enumerate(filter(lambda d : d.is_dir, os.scandir(root))):
            clss[cls_.name] = i
            for seq_ in filter(lambda f : f.is_file, os.scandir(cls_.path)):
                paths.append(seq_.path)

        return paths, clss

    def _get_seq_len_(self, path):
        """
        Return the number of frames among the folders specified in `paths` array.
        `path` has to be relative from the self.root
        """

        return len(list(filter(is_image_file, os.listdir(path))))

    def _get_frame_number_from_path_(self, frame_path):
        return int(frame_path.name.split(".")[0])
    
    def get_input_sizes(self):
        return self.frame_size, self.ppc_size
    
    def get_output_sizes(self):
        return self.output_frame_size, self.output_ppc_size

####################

class PPCE_Fabric_():
    ENCODINGS = ('default', 'sin-cos')
    def __init__(self, encoding):
        assert encoding in self.ENCODINGS, f"Unknown encoding, expected one of {self.ENCODINGS}"
        self.encoding = encoding

    def __call__(self) -> 'PPCE_Fabric_.PPCEI':
        if self.encoding == 'default':
            return self.PPCE_Default()
        elif self.encoding == 'sin-cos':
            return self.PPCE_SinCos()

    class PPCEI(ABC):
        @abstractclassmethod
        def __call__(self, x): pass
        @abstractclassmethod
        def get_size(self, size): pass
        @abstractclassmethod
        def decode(self, x): pass

    class PPCE_Default(PPCEI):
        def __call__(self, x):
            return x
        def get_size(self, size):
            return size
        def decode(self, x):
            return x

    # NOTE: when generating the variance at the output, the sin-cos
    # transform might behave weirdly (as the net output is first exp'd)
    # this happens because we consider the uncertainty as Normal, 
    # whereas it should actually be a von Mises distribution.
    class PPCE_SinCos(PPCEI):
        def __call__(self, x):
            sc = torch.zeros(x.shape[0], 2*x.shape[1])
            sc[:,::2] = torch.sin(x)
            sc[:,1::2] = torch.cos(x)
            return sc # [t, 2*n_joints]
        def get_size(self, size):
            size[-1] = 2*size[-1]
            return size
        def decode(self, x):
            return torch.atan2(x[:,::2], x[:,1::2])

####################

#def get_dataloaders(
#        dataset_params: Dict, dataset_augmentation: Dict, batch_size=4,
#        mod_names=None, num_workers=1, data_rel='.'
#        ):
#    """
#    Return train, validation, and test dataloaders
#    """
#
#    def _add_prefix_suffix_to_path_(dataset_params: Dict, prefix, suffix):
#        ds = copy(dataset_params)
#        ds["datapath"] = os.path.join(prefix,ds["datapath"], suffix)
#        return ds
#
#    train_db = DMBNDataset(
#        _add_prefix_suffix_to_path_(dataset_params, data_rel, "train"), dataset_augmentation
#        )
#    valid_db = DMBNDataset(
#        _add_prefix_suffix_to_path_(dataset_params, data_rel, "valid"), dataset_augmentation
#        )
#    test_db = DMBNDataset(
#        _add_prefix_suffix_to_path_(dataset_params, data_rel, "test"), dataset_augmentation
#        )
#
#    train_dl        = DataLoader(train_db,  shuffle=True,   batch_size=batch_size, collate_fn=PerBatchTimePadding(mod_names), pin_memory=True, num_workers=num_workers)
#    valid_dl        = DataLoader(valid_db,  shuffle=False,  batch_size=1, collate_fn=PerBatchTimePadding(mod_names))
#    test_dl         = DataLoader(test_db,   shuffle=False,  batch_size=1, collate_fn=PerBatchTimePadding(mod_names))
#    input_sizes     = train_db.get_input_sizes()
#    output_sizes    = train_db.get_output_size()
#
#    return train_dl, valid_dl, test_dl, input_sizes, output_sizes