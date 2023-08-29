__all__ = ["LitDMBNDataModule"]

import torch
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
from copy import copy
import os

from dmbn.dataset.collators import PerBatchTimePadding
from dmbn.dataset.dataset import DMBNDataset
from dmbn.dataset.transforms_collections import TransformGetter


from typing import Any, Dict

class LitDMBNDataModule(pl.LightningDataModule):
    def __init__(self, 
                dataset_params:         Dict,
                dataset_augmentation:   Dict,
                data_rel='.',
                batch_size=4,
                num_workers=8) -> None:
        super().__init__()

        self.dataset_params = dataset_params
        self.dataset_augmentation = dataset_augmentation
        self.data_rel = data_rel
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.output_frame_size  = list(dataset_params.frame_size)
        self.output_ppc_size    = list(dataset_params.ppc_size)

        self.current_epoch = 0
        self.TG = TransformGetter(self.dataset_params, self.dataset_augmentation)

        self.ds = {}

        if dataset_params.generate_variance:
            self.output_frame_size[0]   *= 2 # double channels for mean+var
            self.output_ppc_size[0]     *= 2
        # ELSE: the network is not supposed to generate the variance, only the mean signal


    def set_current_epoch(self, epoch):
        for d in self.ds.values():
            d.set_current_epoch(epoch)

    def _add_prefix_suffix_to_path_(self, dataset_params: Dict, prefix, suffix):
        ds = copy(dataset_params)
        ds["datapath"] = os.path.join(ds["datapath"], suffix) if os.path.isabs(ds["datapath"]) else os.path.join(prefix,ds["datapath"], suffix)
        return ds
    

    def setup(self, stage: str):
        self.transforms_ = self.TG(stage)

        self.frame_size = self.transforms_["time_inserter"].get_transformed_size(self.dataset_params.frame_size) # RGB + Time
        self.ppc_size = self.transforms_["time_inserter"].get_transformed_size(self.dataset_params.ppc_size) # RGB + Time

        if stage == 'fit':
            self.ds['train'] = DMBNDataset(
                dataset_params=
                    self._add_prefix_suffix_to_path_(self.dataset_params, self.data_rel, "train"),
                **self.transforms_ # get all transforms based on params
            )
            self.ds['val'] = DMBNDataset(
                dataset_params=
                    self._add_prefix_suffix_to_path_(self.dataset_params, self.data_rel, "valid"),
                **self.transforms_
            )
        elif stage == "test":
            self.ds['test'] = DMBNDataset(
                dataset_params=
                    self._add_prefix_suffix_to_path_(self.dataset_params, self.data_rel, "test"),
                **self.transforms_
            )
    
    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(
            self.ds['train'], 
            shuffle=True,
            batch_size=self.batch_size,
            pin_memory=True,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=PerBatchTimePadding(self.dataset_params.modality_names),
        )
    
    def val_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(
            self.ds['val'], 
            shuffle=False,
            batch_size=self.batch_size,
            pin_memory=True,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=PerBatchTimePadding(self.dataset_params.modality_names),
        )
    
    def test_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(
            self.ds['test'], 
            shuffle=False,
            batch_size=self.batch_size,
            pin_memory=True,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=PerBatchTimePadding(self.dataset_params.modality_names),
        )
    
    def transfer_batch_to_device(self, batch: Dict[str, torch.Tensor], device, dataloader_idx: int) -> Any:
        """Move all values of the dict batch to the correct device"""

        for k in batch['observation']:
            batch['observation'][k] = batch['observation'][k].to(device)
            batch['target'][k]      = batch['target'][k].to(device)

        for k in ('obs_times','tgt_times','obs_lens','tgt_lens','label'):
            batch[k]  = batch[k].to(device)

        return batch
    

    def get_input_sizes(self):
        return self.frame_size, self.ppc_size
    
    def get_output_sizes(self):
        return self.output_frame_size, self.output_ppc_size
