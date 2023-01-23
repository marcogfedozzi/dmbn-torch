import torch
import torchvision
from torchvision import transforms
from torchvision.datasets.folder import is_image_file
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from typing import List, Tuple, Dict

import numpy as np
from numpy.typing import NDArray

import pandas as pd

import os

from skimage.io import imread_collection


torch.manual_seed(42) # reproducibility

# NOTE: frames and joints time sequence have different cardinality (one less joint value thant images)
#   Is the first, the last, or another frame's values those missing?
#   Take care that the starting frame is not exactly identical across different
#   sequences!
#   For now let's discard the last one, as they (inadvertitely?) did in the original paper.

# SEE https://pytorch.org/vision/stable/datasets.html for possible datasets for pretraining

class DMBNDataset(Dataset):


    def __init__(self, 
                max_seq_len=100,
                rel_data_path="../data/data2020", 
                sequence_transform=None, 
                frame_transform=None,
                joint_transform=None,
                frame_w=128, 
                frame_h=128
                ) -> None:
        super().__init__()

        self.MAX_SEQ_LEN_ = max_seq_len
        self.root = rel_data_path
        self.FRAME_W = frame_w
        self.FRAME_H = frame_h
        self.FRAME_C = 4 # RGB + Time
        self.sequence_transform = sequence_transform
        self.frame_transform = frame_transform
        self.joint_sequence_transform = joint_transform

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

        if self.frame_transform:
            frames = torch.stack([self.frame_transform(f) for f in frames])

        if self.sequence_transform:
            frames = self.sequence_transform(frames)

        # NOTE: pad _after_ transformation to not modify the distribution of video features

        joints = torch.tensor(pd.read_csv(os.path.join(seq_path, f"joint_{seq_name}.txt"), sep=" ", header=None).values)

        assert joints.shape[0] == frames.shape[0], f"[SEQ: {seq_name}] Joints and Frames should have the same number of items, got {frames.shape[0]} {joints.shape[0]}"

        if self.joint_sequence_transform:
            joints = self.joint_sequence_transform(joints)
        
        return frames, joints, label
    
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

####################

## Collators ##

class PerBatchTimePadding():
    '''
    Returns a batch from a list of image sequences, possibly with different lengths (per-batch time-padding).
    '''

    def __call__(self, batch):
        xl1_    = [item[0] for item in batch] # frames
        xl2_    = [item[1] for item in batch] # joints
        yl_     = [item[-1] for item in batch]

        lens_ = list(len(x) for x in xl1_) # original length of each sequence before time-padding

        xl1_ = pad_sequence(xl1_, batch_first=True)
        xl2_ = pad_sequence(xl2_, batch_first=True)

        yl_ = torch.tensor(yl_, dtype=torch.float32)
        return xl1_, xl2_, yl_, lens_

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


class TimeAsChannelTransform():
    
    def __call__(self, frame_sequence):
        """
        Return a copy of the original sequence of frames, where a time index is added as a 4th channel 
        """

        frame_sequence = torch.as_tensor(frame_sequence)
        num_frames = frame_sequence.shape[0]
        normalized_time_steps = torch.as_tensor(np.linspace(0,1,num_frames))

        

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

####################



def main():

    BATCH_SIZE = 4

    IMG_TRAIN_MEAN  = (0.1618, 0.1679, 0.1645)
    IMG_TRAIN_STD   = (0.2066, 0.2188, 0.2173)

    JOINT_TRAIN_MEAN  = (-1.8209e-02, -4.0335e-01, -1.6729e+00, -1.0628e+00, -1.7854e+00,
         8.8437e-04, -1.0152e-02)
    JOINT_TRAIN_STD   = (0.3618, 0.4529, 0.5881, 0.3267, 1.7403, 0.0219, 0.0267)

    frame_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMG_TRAIN_MEAN, IMG_TRAIN_STD),
        transforms.ConvertImageDtype(torch.float32)
    ])

    sequence_transform = TimeAsChannelTransform()

    joint_sequence_transform = transforms.Compose([
        Normalize1D(JOINT_TRAIN_MEAN, JOINT_TRAIN_STD),
        TimeAsChannelTransform()
    ])

    # sequence_transform = transforms.Compose([]) # TODO: add time as channel here

    train_db = DMBNDataset(rel_data_path="data/train", frame_transform=frame_transform, sequence_transform=sequence_transform, joint_transform=joint_sequence_transform)
    #test_db = DMBNDataset(rel_data_path="data/test", frame_transform=frame_transform)

    train_dl    = DataLoader(train_db, shuffle=True, batch_size=BATCH_SIZE, collate_fn=PerBatchTimePadding())
    #test_dl     = DataLoader(test_db, shuffle=True, batch_size=BATCH_SIZE, collate_fn=PerBatchTimePadding())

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

    print(all_lens.shape)
    print(all_imgs.shape)
    print(all_jnts.shape)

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
    train_frames, train_joints, train_labels, train_lens = next(iter(dl))
    print(f"batched feature shapes {train_frames.size()}")
    print(f"batched labels shapes {train_labels.size()}")
    print(f"batched lens {train_lens}")
    
    IMG_TRAIN_MEAN = torch.tensor((0.1618, 0.1679, 0.1645))
    IMG_TRAIN_STD = torch.tensor((0.2066, 0.2188, 0.2173))

    JOINT_TRAIN_MEAN  = torch.tensor((-1.8209e-02, -4.0335e-01, -1.6729e+00, -1.0628e+00, -1.7854e+00,
         8.8437e-04, -1.0152e-02))
    JOINT_TRAIN_STD   = torch.tensor((0.3618, 0.4529, 0.5881, 0.3267, 1.7403, 0.0219, 0.0267))

    anti_transform = transforms.Normalize(-IMG_TRAIN_MEAN/IMG_TRAIN_STD, 1/IMG_TRAIN_STD)
    anti_transform_joints = Normalize1D(-JOINT_TRAIN_MEAN/JOINT_TRAIN_STD, 1/JOINT_TRAIN_STD)

    # Plotting

    n_rows =  2 # ceil(sqrt(BATCH_SIZE))
    n_cols = min(train_frames.shape[0], 5)# ceil(BATCH_SIZE/n_rows)
    fig, axes = plt.subplots(n_rows, n_cols)

    tmp = torch.Tensor()


    for ax1, ax2, seq, seq_jnt, t_len, lbl in zip(axes[0], axes[1], train_frames, train_joints, train_lens, train_labels):
        print(f"jnt shape {seq_jnt.shape}")
        
        img1 = anti_transform(seq[0,:-1]).detach()
        jnt1 = anti_transform_joints(seq_jnt[0, :-1]).detach()
        img2 = anti_transform(seq[t_len-1,:-1]).detach()

        jnt2 = anti_transform_joints(seq_jnt[t_len-1, :-1]).detach()

        tmp = torch.cat([tmp, img1.permute(1,2,0).unsqueeze(dim=0)], dim=0)
        
        ax1.imshow(img1.permute(1,2,0))
        ax1.set_title(f"{lbl}-{jnt1.numpy()}", fontsize=7)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax2.imshow(img2.permute(1,2,0))
        ax2.set_title(f"{lbl}-{jnt2.numpy()}", fontsize=7)
        ax2.set_xticks([])
        ax2.set_yticks([])

        flt_img = torch.flatten(img1, start_dim=1, end_dim=2)
        print("#######")
        print(f"Max:    {torch.max(flt_img, dim=1)}")
        print(f"Min:    {torch.min(flt_img, dim=1)}")
        print(f"Mean:   {torch.mean(flt_img, dim=1)}")
        print(f"Std:    {torch.std(flt_img, dim=1)}")
        print("#######")

    plt.show()


if __name__ == "__main__":
    main()