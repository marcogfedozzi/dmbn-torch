__all__ = ["DMBNDataset", "get_dataloaders", "obs_tgt_dict_to", "unique_times"]

def __dir__():
    return __all__

import torch
from torchvision import transforms
from torchvision.datasets.folder import is_image_file
from torch.utils.data import Dataset, DataLoader
from dmbn.dataset.transforms_collections import TransformGetter
from dmbn.dataset.collators import PerBatchTimePadding
from dmbn.dataset.configs import DatasetParams
from dmbn.dataset.types import DatasetParamsDict, TrainingParamsDict
from copy import copy

from typing import List, Tuple, Dict, Union

import numpy as np

import pandas as pd

import os

from skimage.io import imread_collection

# NOTE: frames and joints time sequence have different cardinality (one less joint value thant images)
#   Is the first, the last, or another frame's values those missing?
#   Take care that the starting frame is not exactly identical across different
#   sequences!
#   For now let's discard the last one, as they (inadvertitely?) did in the original paper.

# SEE https://pytorch.org/vision/stable/datasets.html for possible datasets for pretraining


# TODO: Normalization and TimeAddition should not be added to Target Frames/Joints

class DMBNDataset(Dataset):

    def __init__(self,
                dataset_params: DatasetParamsDict,
                training_params: TrainingParamsDict
                ) -> None:
        super().__init__()

        self.root = dataset_params["datapath"]
        self.frame_transform, self.sequence_transform, self.ppc_sequence_transform, self.observation_target_splitter, self.time_inserter = TransformGetter(dataset_params, training_params)()
        
        self.output_frame_size  = list(dataset_params["frame_size"])
        self.output_ppc_size    = list(dataset_params["ppc_size"])
        self.output_frame_size[0]   *= 2 # double channels for mean+var
        self.output_ppc_size[0]     *= 2

        self.frame_size = self.time_inserter.get_transformed_size(dataset_params["frame_size"]) # RGB + Time
        self.ppc_size = self.time_inserter.get_transformed_size(dataset_params["ppc_size"]) # RGB + Time
        
        self.csv_name_pattern = dataset_params["ppc_pattern_name"]

        # Images
        
        self.paths, self.classes = self._get_paths_(self.root)
        self.tot_samples = len(self.paths)

        # dataset of images [N,T,C,W,H]
        # N: num sequences in the dataset
        # T: time length of a sequence
        # W: image width
        # H: image height
        # C: image channels (with time as the fourth one, for now)

        # TODO: check how normalization was done (if it was done) on other NPFs, as we don't have a well-defined
        # training set, given that each sequence contains both training and test samples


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

        observation, target, idx_o, idx_t = self.observation_target_splitter([frames, joints])
            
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
        
        # Time Insertion

        observation_times, target_times = [None, None], [None, None]

        for i_set, i_times, idxs in zip((observation, target), (observation_times, target_times), (idx_o, idx_t)):
            for i in range(len(i_set)):
                i_set[i], i_times[i] = self.time_inserter(i_set[i], idxs, sequence_len)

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
    
    def get_output_size(self):
        return self.output_frame_size, self.output_ppc_size
    
    #@classmethod
    #def get_time_instants(cls, t: Dict[str, torch.Tensor], mod="frame"):
    #    """
    #    Return the time instants of the observation or target. Default modality is `frame`,
    #    and in general the other one(s) shoulfd have the same value, unless pruposefully
    #    tampered with.
    #    """
    #
    #    return t[mod][:,:,-1].view((t[mod].shape[0], t[mod].shape[1], -1))[:,:,0]

####################

def get_dataloaders(
        dataset_params: DatasetParamsDict, training_params: TrainingParamsDict,
        mod_names=None, num_workers=1, data_rel='.'
        ):
    """
    Return train, validation, and test dataloaders
    """

    def _add_prefix_suffix_to_path_(dataset_params: DatasetParamsDict, prefix, suffix):
        ds = copy(dataset_params)
        ds["datapath"] = os.path.join(prefix,ds["datapath"], suffix)
        return ds

    train_db = DMBNDataset(
        _add_prefix_suffix_to_path_(dataset_params, data_rel, "train"), training_params
        )
    valid_db = DMBNDataset(
        _add_prefix_suffix_to_path_(dataset_params, data_rel, "valid"), training_params
        )
    test_db = DMBNDataset(
        _add_prefix_suffix_to_path_(dataset_params, data_rel, "test"), training_params
        )

    train_dl        = DataLoader(train_db, shuffle=True, batch_size=training_params["batch_size"], collate_fn=PerBatchTimePadding(mod_names), pin_memory=True, num_workers=num_workers)
    valid_dl        = DataLoader(valid_db, shuffle=False, batch_size=1, collate_fn=PerBatchTimePadding(mod_names))
    test_dl         = DataLoader(test_db, shuffle=False, batch_size=1, collate_fn=PerBatchTimePadding(mod_names))
    input_sizes     = train_db.get_input_sizes()
    output_sizes    = train_db.get_output_size()

    return train_dl, valid_dl, test_dl, input_sizes, output_sizes

def main():
    torch.manual_seed(0) # reproducibility

    dp = DatasetParams()

    train_dl, _, _, _ = get_dataloaders(*dp("BAIR", "DEFAULT"))

    # _compute_distributions_(train_dl)

    _plot_images_(train_dl)
    input("Press any key to close...")


def _compute_distributions_(dl):
    all_lens = torch.Tensor().requires_grad_(False)
    all_imgs = torch.Tensor().requires_grad_(False)
    all_jnts = torch.Tensor().requires_grad_(False)

    # for train_frames, train_joints, train_labels, train_lens in dl:
    for (observation_frames, observation_joints), (target_frames, target_joints), _, _, train_labels, observation_lens, target_lens in dl:
        all_imgs = torch.cat([
            all_imgs, 
            *[seq_[:len_].permute(0,2,3,1).detach() for seq_, len_ in zip(observation_frames, target_lens)]
        ], dim=0)
        all_jnts = torch.cat([
            all_jnts,
            *[seq_[:len_].detach() for seq_, len_ in zip(observation_joints, target_lens)]

        ], dim=0)

        all_lens = torch.cat([
            all_lens, 
            torch.as_tensor(target_lens).detach()
        ], dim=0)

    flt_img = torch.flatten(all_imgs, start_dim=0, end_dim=2)
    print("### Frames ###")
    print(f"Max:    {torch.max  (flt_img, dim=0)}")
    print(f"Min:    {torch.min  (flt_img, dim=0)}")
    print(f"Mean:   {torch.mean (flt_img, dim=0)}")
    print(f"Std:    {torch.std  (flt_img, dim=0)}")

    print("### Joints ###")
    print(f"Max:    {torch.max  (all_jnts, dim=0)}")
    print(f"Min:    {torch.min  (all_jnts, dim=0)}")
    print(f"Mean:   {torch.mean (all_jnts, dim=0)}")
    print(f"Std:    {torch.std  (all_jnts, dim=0)}")

def _plot_images_(dl):
    # Imports only used for unit-testing
    
    import matplotlib.pyplot as plt
    (observation_frames, observation_joints), (target_frames, target_joints), \
    obs_times, tgt_times, \
    train_labels, observation_lens, target_lens = next(iter(dl))

    print(f"[DEBUG] {obs_times=} {tgt_times=}")

    obs_times, tgt_times = unique_times(obs_times, tgt_times, device="cpu")

    print(f"[DEBUG] {obs_times=} {tgt_times=}")
    
    print(f"obs shapes {observation_frames.shape} {observation_joints.shape} target shapes {target_frames.shape} {target_joints.shape}")

    IMG_TRAIN_MEAN = torch.tensor((0.1618, 0.1679, 0.1645))
    IMG_TRAIN_STD = torch.tensor((0.2066, 0.2188, 0.2173))

    JOINT_TRAIN_MEAN  = torch.tensor((-1.8209e-02, -4.0335e-01, -1.6729e+00, -1.0628e+00, -1.7854e+00,
         8.8437e-04, -1.0152e-02))
    JOINT_TRAIN_STD   = torch.tensor((0.3618, 0.4529, 0.5881, 0.3267, 1.7403, 0.0219, 0.0267))

    denorm = lambda mu, sig : (-mu/sig, 1/sig)

    # anti_transform = transforms.Compose([
    #     transforms.Normalize(*denorm(IMG_TRAIN_MEAN, IMG_TRAIN_STD)),
    #     transforms.Lambda(lambda t : t.clamp(0,1)) # clean up data to avoid pyplot warning
    # ])
    # anti_transform_joints = Normalize1D(*denorm(JOINT_TRAIN_MEAN, JOINT_TRAIN_STD))

    # Plotting

    def plot_samples(sample_frames, sample_joints, sample_times, sample_lens, sample_labels, figtitle, to_denorm=False):
        n_rows = min(sample_frames.shape[0], 5)
        n_cols =  sample_frames.shape[1] # maximum set cardinality after sampling reduction
        fig, axes = plt.subplots(n_rows, n_cols)

        fig.suptitle(figtitle)

        axes = np.asarray(axes).reshape((n_rows, n_cols))

        print(f"batched feature shapes {sample_frames.size()}")
        print(f"batched labels shapes {sample_labels.size()}")
        print(f"batched lens {sample_lens}")

        # TODO: plot all samples in subsequent rows, with time as title

        for ax_row, seq, seq_jnt, seq_times, t_len, t_lbl in zip(axes, sample_frames, sample_joints, sample_times, sample_lens, sample_labels):
            
            for ax_col, frame, joints, time in zip(ax_row, seq, seq_jnt, seq_times):
                # if to_denorm:
                #     img = anti_transform(frame[:-1]).detach()
                #     jnt = anti_transform_joints(joints[:-1]).detach()
                # else:
                img = frame[:-1].detach()
                jnt = joints[:-1].detach()

                ax_col.imshow(img.permute(1,2,0))
                ax_col.set_title(f"[{t_lbl}] - t: {time:.2f}", fontsize=7)
                ax_col.set_xticks([])
                ax_col.set_yticks([])
                    
    print("Plot Observations")
    plot_samples(observation_frames, observation_joints, obs_times, observation_lens, train_labels, "Observation Sets", to_denorm=False)
    print(f"Observed joints {observation_joints}")
    print("########################")
    print("Plot Target")
    plot_samples(target_frames, target_joints, tgt_times, target_lens, train_labels, "Target Sets", to_denorm=False)
    print(f"Target joints {target_joints}")
    print("########################")

    plt.show()

def obs_tgt_dict_to(observation: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor], device: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    # return {k: v.to(device) for k, v in observation.items()}, {k: v.to(device) for k, v in target.items()}
    for k in observation:
        observation[k]  = observation[k].to(device)
        target[k]       = target[k].to(device)
    return observation, target

def unique_times(observation_times: Union[Dict[str, torch.Tensor], List[torch.Tensor]], target_times: Union[Dict[str, torch.Tensor], List[torch.Tensor]], device: str, mode="same") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return only the times in common across the modalities
    
    """

    if mode != "same": raise NotImplementedError("At the moment the observation and query times are only considered equal and" + 
                                                 "one of the modality-specific time sequence is returned.")
    
    # See: https://discuss.pytorch.org/t/intersection-between-to-vectors-tensors/50364/10
    out = []
    for seq in (observation_times, target_times):
        # a_cat_b, counts = torch.cat(list(seq.values() if isinstance(seq, dict) else seq), dim=-1).unique(sorted=False, return_counts=True, dim=-1)
        # print(a_cat_b)
        # out.append(a_cat_b[torch.where(counts.gt(1))].to(device))
        
        out.append(list(seq.values())[0].to(device) if isinstance(seq, dict) else seq[0].to(device))
    
    return out

if __name__ == "__main__":
    main()

#######################################
# TODO:
# add sampler of frames (image, pose) given a whole sequence
# Q:    is it better to add this as a Transform or a whole separate process?
# A:    probably a transform keeps this simple and modular, making the main body 
#       follow the classic structure
#######################################