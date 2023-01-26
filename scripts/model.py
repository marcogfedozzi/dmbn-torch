import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np


# Model structure:
from utils.net_components import TimeDistributed, DMBNOriginalFrameModel, DMBNOriginalJointModel

from typing import List

class DMBN(nn.Module):
    def __init__(self, frame_size, joint_size, embedding_size=128, merged_size=1024):

        # Submodels
       
        self.submodels = {} # Encoder and Decoder of each modality (embedding is common and carried out here)
        self.submodels["frame"] = DMBNOriginalFrameModel("frame-submodel", frame_size, embedding_size, merged_size)
        self.submodels["joint"] = DMBNOriginalJointModel("joint-submodel", joint_size, embedding_size, merged_size)
        