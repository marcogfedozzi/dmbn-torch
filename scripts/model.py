import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np


# Model structure:
from utils.net_components import TimeDistributed, FrameSetEncoder, JointSetEncoder

from typing import List

class DMBN(nn.Module):
    def __init__(self, frame_size, joint_size, embedding_size=128):
        self.encoders = {}

        # Encoding
       

        fcn_features = (joint_size, 32, 64, 64, 128, 128, 256)

        self.encoders["frame"] = 
        )
        self.encoders["joint"] = JointSetEncoder(
            "joint-encoder",
            joint_size, embedding_size,
            fcn_features
        )
        