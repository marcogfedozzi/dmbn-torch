__all__ = ["DMBNDataset", "DMBNDatasetOriginalTransforms", "get_original_dataloaders"]

def __dir__():
    return __all__

import torch
from torchvision import transforms
from torchvision.datasets.folder import is_image_file
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from typing import List, Tuple, Dict

import numpy as np

import pandas as pd

import os

from skimage.io import imread_collection

from math import floor, ceil

IMG_TRAIN_MEAN  = (0.1618, 0.1679, 0.1645)
IMG_TRAIN_STD   = (0.2066, 0.2188, 0.2173)

JOINT_TRAIN_MEAN  = (-1.8209e-02, -4.0335e-01, -1.6729e+00, -1.0628e+00, -1.7854e+00,
    8.8437e-04, -1.0152e-02)
JOINT_TRAIN_STD   = (0.3618, 0.4529, 0.5881, 0.3267, 1.7403, 0.0219, 0.0267)

# NOTE: frames and joints time sequence have different cardinality (one less joint value thant images)
#   Is the first, the last, or another frame's values those missing?
#   Take care that the starting frame is not exactly identical across different
#   sequences!
#   For now let's discard the last one, as they (inadvertitely?) did in the original paper.

# SEE https://pytorch.org/vision/stable/datasets.html for possible datasets for pretraining


# TODO: Normalization and TimeAddition should not be added to Target Frames/Joints

class DMBNDataset(Dataset):

    def __init__(self, 
                max_seq_len=100,
                rel_data_path="../data/data2020", 
                sequence_transform=None, 
                frame_transform=None,
                joint_sequence_transform=None,
                observation_target_splitter=None,
                time_inserter=None,
                frame_w=128, 
                frame_h=128,
                target_includes_obs: bool = False
                ) -> None:
        super().__init__()

        self.MAX_SEQ_LEN_ = max_seq_len
        self.root = rel_data_path
        self.FRAME_W = frame_w
        self.FRAME_H = frame_h
        self.FRAME_C = 4 # RGB + Time
        self.sequence_transform = sequence_transform
        self.frame_transform = frame_transform
        self.joint_sequence_transform = joint_sequence_transform
        self.observation_target_splitter = observation_target_splitter
        self.time_inserter = time_inserter
        self.target_includes_obs = target_includes_obs or (observation_target_splitter is None)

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

        if self.frame_transform.get("all", None):
            frames = torch.stack([self.frame_transform["all"](f) for f in frames])

        joints = torch.tensor(pd.read_csv(os.path.join(seq_path, f"joint_{seq_name}.txt"), sep=" ", header=None).values)

        assert joints.shape[0] == frames.shape[0], f"[SEQ: {seq_name}] Joints and Frames should have the same number of items, got {frames.shape[0]} {joints.shape[0]}"
        sequence_len = joints.shape[0]
        
        if self.sequence_transform.get("all", None):
            frames = self.sequence_transform["all"](frames)
        
        if self.joint_sequence_transform.get("all", None):
            joints = self.joint_sequence_transform["all"](joints)

        idx_o, idx_t = [], []
        if self.observation_target_splitter:
            observation, target, idx_o, idx_t = self.observation_target_splitter((frames, joints))
            if self.target_includes_obs:
                idx_o_to_add = torch.as_tensor(list(set(idx_o.numpy()) - set(idx_t.numpy())), dtype=torch.long)
                idx_t        = torch.cat((idx_t, idx_o_to_add), dim=0)
                for i, mod in enumerate((frames, joints)):
                    target[i] = torch.cat((target[i], mod[idx_o_to_add].detach().clone()), dim=0)            

        else:
            observation = [frames, joints]
            target = [frames.detach().clone(), joints.detach().clone()]

        # Observation transform
        
        if self.frame_transform.get("observation", None):
            for i in range(observation[0].shape[0]):
                observation[0][i] = self.frame_transform["observation"](observation[0][i])

        if self.sequence_transform.get("observation", None):
            observation[0] = self.sequence_transform["observation"](observation[0])
        
        if self.joint_sequence_transform.get("observation", None):
            observation[1] = self.joint_sequence_transform["observation"](observation[1])
        
        # Observation transform
        
        if self.frame_transform.get("target", None):
            for i in range(target[0].shape[0]):
                target[0][i] = self.frame_transform["target"](target[0][i])

        if self.sequence_transform.get("target", None):
            target[0] = self.sequence_transform["target"](target[0])
        
        if self.joint_sequence_transform.get("target", None):
            target[1] = self.joint_sequence_transform["target"](target[1])
        
        # Time Insertion

        if self.time_inserter:
            for i_set, idxs in zip((observation, target), (idx_o, idx_t)):
                for i in range(len(i_set)):
                    i_set[i] = self.time_inserter(i_set[i], idxs, sequence_len)

        # NOTE: pad _after_ transformation to not modify the distribution of video features

        return observation, target, label
    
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
    
    @classmethod
    def get_time_instants(cls, t: Dict[str, torch.Tensor], mod="frame"):
        """
        Return the time instants of the observation or target. Default modality is `frame`,
        and in general the other one(s) shoulfd have the same value, unless pruposefully
        tampered with.
        """

        return t[mod][:,:,-1].view((t[mod].shape[0], t[mod].shape[1], -1))[:,:,0] 

####################

## Collators ##

class PerBatchTimePadding():
    '''
    Returns a batch from a list of image sequences, possibly with different lengths (per-batch time-padding).
    '''

    def __init__(self, dict_labels=None, device="cpu"):
        self.d_l_ = dict_labels
        self.prep_ = self._prepare_dict_ if dict_labels else self._prepare_lists_
        self.device = device

    def __call__(self, batch):
        o_f = [item[0][0]   for item in batch]  # observed frames
        o_j = [item[0][1]   for item in batch]  # observed joints
        t_f = [item[1][0]   for item in batch]  # target frames
        t_j = [item[1][1]   for item in batch]  # target joints
        y   = [item[-1]     for item in batch]  # label

        o_lens = torch.as_tensor(list(len(x) for x in o_f)) # original length of each observation sequence before time-padding
        t_lens = torch.as_tensor(list(len(x) for x in t_f)) # original length of each target sequence before time-padding

        o_f = pad_sequence(o_f, batch_first=True).to(self.device)
        o_j = pad_sequence(o_j, batch_first=True).to(self.device)
        t_f = pad_sequence(t_f, batch_first=True).to(self.device)
        t_j = pad_sequence(t_j, batch_first=True).to(self.device)

        y = torch.as_tensor(y, dtype=torch.float32)
        return self.prep_((o_f, o_j), (t_f, t_j), y, o_lens, t_lens)

    def _prepare_lists_(self, o_, t_, y, o_lens, t_lens):
        return o_, t_, y, o_lens, t_lens
    
    def _prepare_dict_(self, o_, t_, y, o_lens, t_lens):
        return {k: v for k, v in zip(self.d_l_, o_)}, {k: v for k, v in zip(self.d_l_, t_)}, y, o_lens, t_lens

## Transforms ##

class Normalize1D():
    def __init__(self, mean_, std_):
        self.mean = torch.as_tensor(mean_)
        self.std = torch.as_tensor(std_)

        assert self.mean.shape[0] == self.std.shape[0], "Mean and Std must have the same size"

    def __call__(self, sample):
        sample = torch.as_tensor(sample)
        
        assert sample.shape[-1] == self.mean.shape[0], f"Expected the last dimension of the sample to be {self.mean.shape[0]}, got {sample.shape}"

        return sample.sub(self.mean).divide(self.std)

class GaussNoise1D():
    def __init__(self, mean_, std_):
        self.mean = torch.as_tensor(mean_)
        self.std = torch.as_tensor(std_)

        assert self.mean.shape[0] == self.std.shape[0], "Mean and Std must have the same size"

    def __call__(self, sample):
        return torch.as_tensor(sample).add(torch.randn_like(sample).mul(self.std).add(self.mean))


class TimeAsChannelTransform():
    def __call__(self, frame_sequence, indexes=None, max_len=-1):
        """
        Return a copy of the original sequence of frames, where a time index is added as a 4th channel 
        """

        frame_sequence = torch.as_tensor(frame_sequence)

        if max_len <= 0:
            max_len = frame_sequence.shape[0]

        if indexes is not None and len(indexes) > 0:
            normalized_time_steps = torch.as_tensor(indexes).div(max_len)
            assert normalized_time_steps.shape[0] == frame_sequence.shape[0], "Only the selected frames should be passed to this transform"
        else:
            normalized_time_steps = torch.linspace(0,1,max_len)


        # frame_sequence shape: [T,C,W,H]
        
        # NOTE: is this one-line cat, unsqueezing, and expansion really necessary?
        # No, but doing things in one line apparently makes it clear you know what you are doing.

        frame_sequence = torch.cat(
            (
                frame_sequence,
                #normalized_time_steps[:,None,None,None].expand(-1, 1, *list(frame_sequence.shape[2:]))
                normalized_time_steps.view(-1, *(1,)*(frame_sequence.dim()-1)).expand(-1, 1, *list(frame_sequence.shape[2:]))
            ),
            dim=1
        )

        return frame_sequence

# class DTypeTransform():
#     def __init__(self, dtype, device="cpu"):
#         self.dtype = dtype
#         self.device = device
#     def __call__(self, data):
#         return torch.as_tensor(data, dtype=self.dtype, device=self.device)

class RandomSetSample():
    def __init__(
            self, **kwargs
            ):
        """
        Args: 
        min_samples: minumum number of samples to pick
        max_samples: maximum number of samples to pick
        perc_min_samples: minumum percentage of samples to pick 
            (if specified, the absolute values will take precedence)
        perc_max_samples: maximum percentage of samples to pick 
            (if specified, the absolute values will take precedence)
        """

        self.sample_limits = {}
        for minmax in ("min", "max"):
            try:
                val_ = kwargs[f"{minmax}_samples"]
                is_perc_ = False
            except KeyError:
                try:
                    val_ = kwargs[f"perc_{minmax}_samples"]
                    is_perc_ = True
                except KeyError:
                    raise KeyError("You should declare at least an absolute or percentage value for both min and max limits")

            self.sample_limits[minmax] = self.NumSamplesDefiner(val_, is_perc_, minmax=="min")

    def __call__(self, sequence: List[torch.Tensor]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Get the full sequence of images and joints, from that select a random number
        of samples to be the observation set and another one to be the target set.
        """
        seq_len = sequence[0].shape[0]

        # Unnecessary check: assume you know what you are doing
        # for i in range(1,len(sequence)):
        #     assert sequence[i].shape[0] == seq_len, "all modalities should have the same sequence length"
        
        num_observations_ = torch.randint(self.sample_limits["min"](seq_len), self.sample_limits["max"](seq_len)+1, (1,))

        idxs_ = torch.randperm(seq_len)[:num_observations_]
    
        # For each tensor in the list return a view to only selected indexes

        return list(mod_seq[idxs_].detach().clone() for mod_seq in sequence), idxs_

    class NumSamplesDefiner():
        """
        An utility class to return the min(max) absolute(percentage) cardinality given a total.
        """

        def __init__(self, val: float, is_perc: bool, is_min: bool):
            self.is_perc = is_perc
            self.val = val if not is_perc else min(val, 1.0)
            self.round_ = ceil if is_min else floor

        def __call__(self, tot: int) -> int:
            return min(self.val, tot) if not self.is_perc else self.round_(self.val*tot)

class UncorrelatedObsTgtSampler():
    """
    Can be used for both observations and targets in parallel, as the two sets need not have
    an empty intersection.
    """

    def __init__(self, **kwargs):
        obs_kwargs, tgt_kwargs = {}, {}
        for key, value in kwargs.items():
            if "observation" in key or "obs" in key:
                obs_kwargs[self._clean_key_(key)] = value
            elif "target" in key or "tgt" in key:
                tgt_kwargs[self._clean_key_(key)] = value
        
        self.observation_sampler    = RandomSetSample(**obs_kwargs)
        self.target_sampler         = RandomSetSample(**tgt_kwargs)
    
    def __call__(self, sequence: List[torch.Tensor]) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
        observation, idxs_o = self.observation_sampler(sequence)
        target     , idxs_t = self.target_sampler(sequence)

        return observation, target, idxs_o, idxs_t
    
    def _clean_key_(self, key):
        return "_".join(key.split("_")[1:])

####################

class DMBNDatasetOriginalTransforms():
    def __init__(self, **kwargs):
    
        

        ########

        if "frame_transform" not in kwargs:
            self.frame_transform = {}
            self.frame_transform['all'] = transforms.Compose([
                transforms.ToTensor(),
                transforms.ConvertImageDtype(torch.float32)
            ])
            self.frame_transform['observation'] = transforms.Normalize(IMG_TRAIN_MEAN, IMG_TRAIN_STD)
            self.frame_transform['target'] = None
        else:
            self.frame_transform = kwargs["frame_transform"]

        ########

        if "sequence_transform" not in kwargs:
            self.sequence_transform = {}
            self.sequence_transform["all"] = None
            # transforms.Compose([
            #     #TimeAsChannelTransform(),
            #     #transforms.ConvertImageDtype(torch.float32)
            # ])
        else:
            self.sequence_transform = kwargs["sequence_transform"]

        ########
        
        if "joint_sequence_transform" not in kwargs:
            self.joint_sequence_transform = {}
            self.joint_sequence_transform["all"] = transforms.Compose([
                #TimeAsChannelTransform(),
                transforms.ConvertImageDtype(torch.float32)
            ])
            self.joint_sequence_transform["observation"] = Normalize1D(JOINT_TRAIN_MEAN, JOINT_TRAIN_STD)
        else:
            self.joint_sequence_transform = kwargs["joint_sequence_transform"]

        ########
        
        if "observation_target_splitter" not in kwargs:
            self.observation_target_splitter = UncorrelatedObsTgtSampler(
                obs_min_samples=1, obs_max_samples=5,
                tgt_min_samples=1, tgt_max_samples=1,
            )
        else:
            self.observation_target_splitter = kwargs["observation_target_splitter"]
        
        self.target_includes_obs = True

        self.time_inserter = kwargs.get("time_inserter", TimeAsChannelTransform())
        


def get_original_dataloaders(
        mod_names=None, device="cpu", 
        batch_size=1, num_workers=1, 
        datapath="data/data_dmbn", 
        obs_max_samples=5, tgt_max_samples=1, 
        image_transforms="",
        add_noise_to_joints=False):
    """
    Return train, validation, and test dataloaders
    """
    ots = UncorrelatedObsTgtSampler(
                obs_min_samples=1, obs_max_samples=obs_max_samples,
                tgt_min_samples=1, tgt_max_samples=tgt_max_samples,
            )
    
    kwargs = {"observation_target_splitter": ots}

    if image_transforms not in ("", "augmix", "random"): raise ValueError("image_transform should be one of ('', 'augmix', 'random')")

    elif image_transforms == "augmix":
        # NOTE: augmix requirse images to be in uint8, need to convert them
        # no more normalization of frames, as the distribution is shifted due
        # to data augmentation, and batchnorm can be used in the net to
        # normalize each batch
        kwargs["frame_transform"] = {"all": transforms.Compose([
                                            transforms.ToTensor(),
                                            transforms.ConvertImageDtype(torch.float32),
                                        ]),
                                    #"observation": transforms.ColorJitter(0.1, 0.1, 0.1, 0.0)
                                    }
        kwargs["sequence_transform"] = {"observation": transforms.Compose([
                                            transforms.ConvertImageDtype(torch.uint8),
                                            transforms.AugMix(severity=3),
                                            transforms.ConvertImageDtype(torch.float32),
                                            transforms.ColorJitter(0.2, 0.2, 0.2, 0.5)
                                        ])
                                    }
    elif image_transforms == "random":
        
        kwargs["frame_transform"] = {"all": transforms.Compose([
                                            transforms.ToTensor(),
                                            transforms.ConvertImageDtype(torch.float32)
                                        ]),
                                    "observation": transforms.ColorJitter(0.1, 0.1, 0.1, 0.0) # different light condition across frames
                                    }
        kwargs["sequence_transform"] = {"observation": transforms.RandomChoice(
                                    [
                                        transforms.GaussianBlur(3),
                                        transforms.RandomPerspective(p=1.0),
                                        transforms.Compose([
                                            transforms.ConvertImageDtype(torch.uint8),
                                            transforms.AugMix(severity=3),
                                            transforms.ConvertImageDtype(torch.float32),
                                        ]),
                                        transforms.RandomAffine(degrees=20,translate=(0.1,0.1),scale=(0.8,1.2)),
                                        transforms.ColorJitter(0.2, 0.2, 0.2, 0.5),
                                        transforms.GaussianBlur(5),
                                        transforms.Grayscale(3),
                                    ], p=[0.2,0.2,0.15,0.15,0.1,0.1,0.1])
                                    }
    
    if add_noise_to_joints:
        mean_ = torch.zeros((7,))
        std_ = torch.as_tensor(JOINT_TRAIN_STD).div(20.0)
        kwargs["joint_sequence_transform"] = {"all": transforms.ConvertImageDtype(torch.float32),
                                              "observation": GaussNoise1D(mean_, std_)}
    
    dataset_params = vars(DMBNDatasetOriginalTransforms(**kwargs))

    train_db = DMBNDataset(
        rel_data_path=os.path.join(datapath, "train"),
        **dataset_params
        )
    valid_db = DMBNDataset(
        rel_data_path=os.path.join(datapath, "valid"),
        **dataset_params
        )
    test_db = DMBNDataset(
        rel_data_path=os.path.join(datapath, "test"),
        **dataset_params
        )

    train_dl    = DataLoader(train_db, shuffle=True, batch_size=batch_size, collate_fn=PerBatchTimePadding(mod_names), pin_memory=True, num_workers=num_workers)
    valid_dl    = DataLoader(valid_db, shuffle=False, batch_size=1, collate_fn=PerBatchTimePadding(mod_names))
    test_dl     = DataLoader(test_db, shuffle=False, batch_size=1, collate_fn=PerBatchTimePadding(mod_names))

    return train_dl, valid_dl, test_dl

def main():
    #torch.manual_seed(0) # reproducibility

    train_dl, _, _ = get_original_dataloaders(image_transforms="random", add_noise_to_joints=True)

    #_compute_distributions_(train_dl)

    _plot_images_(train_dl)


def _compute_distributions_(dl):
    all_lens = torch.Tensor().requires_grad_(False)
    all_imgs = torch.Tensor().requires_grad_(False)
    all_jnts = torch.Tensor().requires_grad_(False)

    for train_frames, train_joints, train_labels, train_lens in dl:
        all_imgs = torch.cat([
            all_imgs, 
            *[seq_[:len_].permute(0,2,3,1).detach() for seq_, len_ in zip(train_frames, train_lens)]
        ], dim=0)
        all_jnts = torch.cat([
            all_jnts,
            *[seq_[:len_].detach() for seq_, len_ in zip(train_joints, train_lens)]

        ], dim=0)

        all_lens = torch.cat([
            all_lens, 
            torch.as_tensor(train_lens).detach()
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


    # Results:
    # Frames
    # Mean:   tensor([0.1618, 0.1679, 0.1645])
    # Std:    tensor([0.2066, 0.2188, 0.2173])
    # Joints



def _plot_images_(dl):
    # Imports only used for unit-testing
    
    import matplotlib.pyplot as plt
    (observation_frames, observation_joints), (target_frames, target_joints), train_labels, observation_lens, target_lens = next(iter(dl))
    
    print(f"obs shapes {observation_frames.shape} {observation_joints.shape} target shapes {target_frames.shape} {target_joints.shape}")

    IMG_TRAIN_MEAN = torch.tensor((0.1618, 0.1679, 0.1645))
    IMG_TRAIN_STD = torch.tensor((0.2066, 0.2188, 0.2173))

    JOINT_TRAIN_MEAN  = torch.tensor((-1.8209e-02, -4.0335e-01, -1.6729e+00, -1.0628e+00, -1.7854e+00,
         8.8437e-04, -1.0152e-02))
    JOINT_TRAIN_STD   = torch.tensor((0.3618, 0.4529, 0.5881, 0.3267, 1.7403, 0.0219, 0.0267))

    denorm = lambda mu, sig : (-mu/sig, 1/sig)

    anti_transform = transforms.Compose([
        transforms.Normalize(*denorm(IMG_TRAIN_MEAN, IMG_TRAIN_STD)),
        transforms.Lambda(lambda t : t.clamp(0,1)) # clean up data to avoid pyplot warning
    ])
    anti_transform_joints = Normalize1D(*denorm(JOINT_TRAIN_MEAN, JOINT_TRAIN_STD))

    # Plotting

    def plot_samples(sample_frames, sample_joints, sample_lens, sample_labels, figtitle, to_denorm=False):
        n_rows = min(sample_frames.shape[0], 5)
        n_cols =  sample_frames.shape[1] # maximum set cardinality after sampling reduction
        fig, axes = plt.subplots(n_rows, n_cols)

        fig.suptitle(figtitle)

        axes = np.asarray(axes).reshape((n_rows, n_cols))

        tmp = torch.Tensor()
        print(f"batched feature shapes {sample_frames.size()}")
        print(f"batched labels shapes {sample_labels.size()}")
        print(f"batched lens {sample_lens}")

        # TODO: plot all samples in subsequent rows, with time as title

        for ax_row, seq, seq_jnt, t_len, t_lbl in zip(axes, sample_frames, sample_joints, sample_lens, sample_labels):
            
            for ax_col, frame, joints in zip(ax_row, seq, seq_jnt):
                if to_denorm:
                    img = anti_transform(frame[:-1]).detach()
                    jnt = anti_transform_joints(joints[:-1]).detach()
                else:
                    img = frame[:-1].detach()
                    jnt = joints[:-1].detach()
                     
                time = frame[-1,0,0]

                ax_col.imshow(img.permute(1,2,0))
                ax_col.set_title(f"[{t_lbl}] - t: {time:.2f}", fontsize=7)
                ax_col.set_xticks([])
                ax_col.set_yticks([])
                    
    print("Plot Observations")
    plot_samples(observation_frames, observation_joints, observation_lens, train_labels, "Observation Sets", to_denorm=False)
    print(f"Observed joints {observation_joints}")
    print("########################")
    print("Plot Target")
    plot_samples(target_frames, target_joints, target_lens, train_labels, "Target Sets", to_denorm=False)
    print(f"Target joints {target_joints}")
    print("########################")

    plt.show()

def obs_tgt_dict_to(observation: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor], device) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    # return {k: v.to(device) for k, v in observation.items()}, {k: v.to(device) for k, v in target.items()}
    for k in observation:
        observation[k]  = observation[k].to(device)
        target[k]       = target[k].to(device)
    return observation, target


if __name__ == "__main__":
    main()

#######################################
# TODO:
# add sampler of frames (image, pose) given a whole sequence
# Q:    is it better to add this as a Transform or a whole separate process?
# A:    probably a transform keeps this simple and modular, making the main body 
#       follow the classic structure
#######################################