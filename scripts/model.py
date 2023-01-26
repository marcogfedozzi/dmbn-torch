import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from typing import Dict

# Model structure:
from utils.dmbn_modules import DMBNOriginalFrameModel, DMBNOriginalJointModel, DMBNOriginalHiddenModel

from typing import List

class DMBN(nn.Module):
    def __init__(self, frame_size, joint_size, embedding_size=128, merged_size=1024):

        # Submodels
       
        self.submodels = {} # Encoder and Decoder of each modality (embedding is common and carried out here)
        self.submodels["frame"] = DMBNOriginalFrameModel("frame-submodel", frame_size, embedding_size, merged_size)
        self.submodels["joint"] = DMBNOriginalJointModel("joint-submodel", joint_size, embedding_size, merged_size)
        
        self.hidden             = DMBNOriginalHiddenModel("hidden-submodel", hidden_size=embedding_size, output_size=merged_size)

    def forward(self, mm_input: Dict[torch.tensor]):
        """
        Expects to have as many input tensors as the networks here present,
        placed in a dict with the same modality name as key. Available names:
        - frame
        - joint
        """

        # TODO: think about a handling unimodal information (should simply skip the MM merging part)
        hidden_modalities = []
        for mod, obs in mm_input.items():
            hidden_modalities.append(self.submodels[mod].encode(obs))
        
        hidden_mm_repr = self.hidden(hidden_modalities)

        output_modalities = {}
        for mod, model in self.submodels.items():
            output_modalities[mod] = model.decode(hidden_mm_repr)

        return output_modalities