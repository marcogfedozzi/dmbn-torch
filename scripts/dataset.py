import torch
import torchvision
from torchvision import transforms
from torchvision.datasets.folder import is_image_file
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from typing import List, Tuple, Dict

import numpy as np
from numpy.typing import NDArray
import os

from skimage.io import imread_collection


torch.manual_seed(42) # reproducibility



IMAGE_EXTENSIONS_ = ("png", "jpg", "jpeg")


# SEE https://pytorch.org/vision/stable/datasets.html for possible datasets for pretraining

class DMBNDataset(Dataset):


    def __init__(self, 
                max_seq_len=100,
                rel_data_path="../data/data2020", 
                sequence_transform=None, 
                frame_transform=None, 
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

        # Images
        
        self.paths, self.classes = self._get_paths_(self.root)
        self.tot_samples = len(self.paths)

        # dataset of images [N,T,C,W,H]
        # N: num sequences in the dataset
        # T: time length of a sequence
        # W: image width
        # H: image height
        # C: image channels (with time as the fourth one, for now)
        # self.x = torch.zeros((self.y.shape[0], self.MAX_LEN_SEQ_, self.IMAGE_H, self.IMAGE_W, self.IMAGE_C))

        # TODO: check how normalization was done (if it was done) on other NPFs, as we don't have a well-defined
        # training set, given that each sequence contains both training and test samples

        # TODO: load the joint sequences

        # TODO: generate a random permutation, do not draw randomly when getitieming


    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the full sequence for a batch of videos. The sampling to select conditioning and
        output variables for DMBN has to be implemented downstream or as a transform.

        Note to self: while here an image is represented as Channel first, the actual physical
        implementation utilized by pytorch depends on the physical architecture and optimization.
        """

        # TODO: check if it works, then retrieve joint log too

        #idx = torch.as_tensor(idx)
        seq_path = self.paths[idx]
        label = self.classes[seq_path.split('/')[-2]] # assume fixed path structure. Label is numeric
        seq_length = self._get_seq_len_(seq_path)

        # frames = torch.zeros(seq_length, self.FRAME_C, self.FRAME_H, self.FRAME_W)

        frames = imread_collection(list(f.path for f in filter(lambda f : is_image_file(f.name), os.scandir(seq_path))))

        if self.frame_transform:
            frames = torch.stack([self.frame_transform(f) for f in frames])

        if self.sequence_transform:
            frames = self.sequence_transform(frames)

        # PADDING #
        # Padding is necessary **only** when batching
        # NOTE: pad _after_ transformation to not modify the distribution of video features
        # frames = torch.stack([torch.zeros_like(frames[0]) for _ in range(seq_length, self.MAX_SEQ_LEN_)])

        return frames, label
    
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

####################

class PerBatchTimePadding():
    '''
    Returns a batch from a list of image sequences, possibly with different lengths (per-batch time-padding).
    '''

    def __call__(self, batch):
        xl_ = [item[0] for item in batch]
        yl_ = [item[1] for item in batch]

        lens_ = list(len(x) for x in xl_) # original length of each sequence before time-padding

        xl_ = pad_sequence(xl_, batch_first=True)

        yl_ = torch.tensor(yl_, dtype=torch.float32)
        return xl_, yl_, lens_


def main():
    # TODO: padding as a Collator
    # TODO: data normalization for training and test (using train params)

    frame_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.ConvertImageDtype(torch.float32)
    ])

    sequence_transform = transforms.Compose([

    ])

    train_db = DMBNDataset(rel_data_path="data/train", frame_transform=frame_transform)

    train_dl = DataLoader(train_db, )

    print(len(train_db))
    print(train_db[0])

if __name__ == "__main__":
    main()