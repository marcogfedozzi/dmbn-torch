import torch
import torchvision
from torch.utils.data import Dataset, DataLoader

from typing import Tuple

import numpy as np
import os

torch.manual_seed(42) # reproducibility

# SEE https://pytorch.org/vision/stable/datasets.html for possible datasets for pretraining

class DMBNDataset(Dataset):
    def __init__(self, rel_data_path="../data/data2020") -> None:
        super().__init__()

        self.filepath = rel_data_path
        
        # Images
        action_list = os.listdir(self.filepath)
        num_samples = {action: len(os.listdir(os.path.join(self.filepath, action))) for action in action_list}

        self.tot_samples = 0

        self.y = torch.Tensor()
        for i, n in enumerate(num_samples.values()):
            self.tot_samples += n
            self.y = torch.concat((self.y, i*torch.ones((n))), dim=0)
        
        # TODO: load and store images (initially all of them, then think about load-as-needed)
        # think about how to store them given the varying len of videos: 
        #   padding + storing actual size .vs. using a list of tensors (ugly)
        # (initially DO NOT add any transformation beside per-image normalization to replicate their results)
        # TODO: check how normalization was done (if it was done) on other NPFs, as we don't have a well-defined
        # training set, given that each sequence contains both training and test samples

        # TODO: load the joint sequences

        # TODO: generate a random permutation, do not draw randomly when getitieming


    def __getitem__(self, index) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros_like(self.y[index]), self.y[index]
    
    def __len__(self) -> float:
        return self.tot_samples


def main():
    db = DMBNDataset()

    print(db[:][1], db[:][1].type())
    print(len(db))

if __name__ == "__main__":
    main()