import torch.nn as nn

from functools import partial

from .net_components import (
    SetRepresenter,
    SingleModalityFabricator,
    FrameDecoder, FrameEncoder,
    JointDecoder, JointEncoder,
    MMAdder, HiddenMerger, IdentityTimeEncoder
)

from .npf_modules import CNP


class DMBNOriginalFrameFabricator(SingleModalityFabricator):
    def __init__(self, name, frame_size, embedding_size, merged_size):
        super().__init__(name, frame_size, embedding_size, merged_size)

         # NOTE: assumed channel-first repr of image, standard in pytorch
        enc_conv_channels = (self.input_size[0], 32, 64, 64, 128, 128, 256)
        enc_conv_kernel_size = (3,3)
        enc_pool_kernel_size = (2,2)
        
        self.encoder = SetRepresenter(
            FrameEncoder(
                f"{name}-encoder",
                self.input_size, self.embedding_size,
                enc_conv_channels, enc_conv_kernel_size, enc_pool_kernel_size
            ),
            npf_type = CNP,
            batch_first=True,
        )

        dec_usample_conv_channels   = (256, 128, 128, 64, 64, 32)
        dec_conv_channels           = (16, 8)
        dec_conv_kernel_size = (3,3)
        dec_upsample_scale = 2
        dec_upsample_mode = "nearest"
    
        unflattened_merged_shape = (self.merged_size//4, 2, 2) # split the merged repr to a 2D repr with size 2x2 and N channels

        self.decoder = FrameDecoder(
            f"{name}-decoder",
            unflattened_merged_shape, self.output_size,
            dec_usample_conv_channels, dec_conv_kernel_size,
            dec_upsample_scale, dec_upsample_mode,
            dec_conv_channels
        )

class DMBNOriginalJointFabricator(SingleModalityFabricator):
    def __init__(self, name, joint_size, embedding_size, merged_size):
        super().__init__(name, joint_size, embedding_size, merged_size)

        enc_fcn_features = (self.input_size[0], 32, 64, 64, 128, 128, 256)
        dec_fcn_features = (512, 216, 128, 32)

        self.encoder = SetRepresenter(
            module=JointEncoder(
                f"{name}-encoder",
                self.input_size, self.embedding_size,
                enc_fcn_features
            ),
            npf_type = CNP,
            batch_first=True
        )     
        self.decoder = JointDecoder(
            f"{name}-decoder",
            self.merged_size, self.output_size,
            dec_fcn_features
        )

DMBNOriginalHiddenModel = partial(HiddenMerger,
                                    mm_joiner=MMAdder(),
                                    time_encoder=IdentityTimeEncoder(),
                                    )

