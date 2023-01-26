import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import abc

from functools import partial

from net_components import (
    SetRepresenter,
    SingleModalityNet,
    FrameDecoder, FrameEncoder,
    JointDecoder, JointEncoder
)

from npf_modules import NPF
from net_components import MMAdder, MultimodalJoiner, TargetTimeConcatenator, HiddenMerger


class DMBNOriginalFrameModel(SingleModalityNet):
    def __init__(self, name, frame_size, embedding_size, merged_size):
        super().__init__(name, self, name, frame_size, embedding_size, merged_size)

         # NOTE: assumed channel-first repr of image, standard in pytorch
        enc_conv_channels = (self.input_size[0], 32, 64, 64, 128, 128, 256)
        enc_conv_kernel_size = (3,3)
        enc_pool_kernel_size = (2,2)
        

        dec_usample_conv_channels   = (256, 128, 128, 64, 64, 32)
        dec_conv_channels           = (16, 8)
        dec_conv_kernel_size = (3,3)
        dec_upsample_scale = 2
        dec_upsample_mode = "nearest"

        self.encoder = SetRepresenter(
            FrameEncoder(
                "frame-encoder",
                self.input_size, self.embedding_size,
                enc_conv_channels, enc_conv_kernel_size, enc_pool_kernel_size
            ),
            npf = NPF,
            batch_first=True
        )
        self.decoder = FrameDecoder(
            "frame-decoder",
            self.merged_size, self.output_size,
            dec_usample_conv_channels, dec_conv_kernel_size,
            dec_upsample_scale, dec_upsample_mode,
            dec_conv_channels
        )

class DMBNOriginalJointModel(SingleModalityNet):
    def __init__(self, name, joint_size, embedding_size, merged_size):
        super().__init__(name, self, name, joint_size, embedding_size, merged_size)

        enc_fcn_features = (self.input_size[0], 32, 64, 64, 128, 128, 256)
        dec_fcn_features = (512, 216, 128, 32)

        self.encoder = SetRepresenter(
            module=JointEncoder(
                "joint-encoder",
                self.input_size, self.embedding_size,
                enc_fcn_features
            ),
            npf = NPF,
            batch_first=True
        )     
        self.decoder = JointDecoder(
            "joint-decoder",
            self.merged_size, self.output_size,
            dec_fcn_features
        )

DMBNOriginalHiddenModel = partial(HiddenMerger,
                                    mm_joiner=MMAdder(),
                                    time_encoder=nn.Identity(),
                                    )
