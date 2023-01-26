import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import abc

# SEE: https://discuss.pytorch.org/t/any-pytorch-function-can-work-as-keras-timedistributed/1346/4
# NOTE: working on batch is identical to working on a set of data as weights of the 
# components are shared across batches the same way they would be shared across samples in a set
# Here the NPF implementation will then operate differently downstream, by merging the "samples as batches"
# without propagating them in parallel until the end.
class TimeDistributed(nn.Module):
    def __init__(self, module, batch_first=False):
        super(TimeDistributed, self).__init__()
        self.module = module
        self.batch_first = batch_first

    def forward(self, x):

        if len(x.size()) <= 2:
            return self.module(x)

        # Squash samples and timesteps into a single axis
        x_reshape = x.contiguous().view(-1, x.size(-1))  # (samples * timesteps, input_size)

        y = self.module(x_reshape)

        # We have to reshape Y
        if self.batch_first:
            y = y.contiguous().view(x.size(0), -1, y.size(-1))  # (samples, timesteps, output_size)
        else:
            y = y.view(-1, x.size(1), y.size(-1))  # (timesteps, samples, output_size)

        return y



##### ENCODERS #####

class SetEncoder(nn.Module, abc.ABC):
    def __init__(self, name, input_size, projected_size, hidden_size):
        self.name = name
        self.input_size = input_size
        self.embedder = Embedder(projected_size, hidden_size)
        self.layers = []
    
    def forward(self, x):
        return self.layers(x)

class FrameSetEncoder(SetEncoder):
    def __init__(
        self,
        name,
        input_size, hidden_size,
        conv_channels, conv_kernel_size, pool_kernel_size
        ):
        super().__init__(name, input_size, conv_channels[-1], hidden_size)

        self.layers = TimeDistributed(
            nn.Sequential(
                *list(
                    *list((nn.Conv2d(
                        in_channels=in_c,
                        out_channels=out_c,
                        kernel_size=conv_kernel_size,
                        padding="same"
                    ),
                    nn.MaxPool2d(kernel_size=pool_kernel_size),
                    nn.ReLU()
                    ) for in_c, out_c in zip(conv_channels[:-1], conv_channels[1:])),

                ),
                nn.Flatten(),
                self.embedder
            )
        )


class JointSetEncoder(SetEncoder):
    def __init__(
        self,
        name, input_size, hidden_size,
        n_features
    ):
        super().__init__(name, input_size, n_features[-1], hidden_size)

        self.layers = TimeDistributed(
            nn.Sequential(
                *list(
                    *list((nn.Linear(
                        in_features=in_f,
                        out_features=out_f
                    ),
                    nn.ReLU()
                    ) for in_f, out_f in zip(n_features[:-1], n_features[1:])),
                ),
                self.embedder
            )
        )


class Embedder(nn.Module):
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.network = nn.Linear(input_size, hidden_size),
            
    def forward(self, x):
        x = self.network(x)
        x = F.relu(x)
        return x

##### //////// #####
##### DECODERS #####

class SetDecoder(nn.Module, abc.ABC):
    def __init__(
        self,
        name, 
        hidden_size, output_size,
    ): 
        self.name = name
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.layers = None
    
    def forward(self, x):
        return self.layers(x)


class FrameSetDecoder(SetDecoder):
    def __init__(
        self,
        name,
        hidden_size, output_size,
        upsample_conv_channels, conv_kernel_size, upsample_scale, upsample_mode,
        conv_channels
    ):
        super().__init__(name, hidden_size, output_size)
        # TODO: enforce correct output dimensions looking at the number of upsampling steps
        # and usample scale
        self.layers = nn.Sequential(
            nn.Unflatten(0, hidden_size),
            *list(
                *list((
                    nn.Conv2d(
                        in_channels=in_c,
                        out_channels=out_c,
                        kernel_size=conv_kernel_size,
                        padding="same"
                    ),
                    nn.ReLU(),
                    nn.Upsample(scale_factor=upsample_scale, mode=upsample_mode)
                ) for in_c, out_c in zip(upsample_conv_channels[:-1], upsample_conv_channels[1:]))
            ),
            *list(
                *list((
                    nn.Conv2d(
                        in_channels=in_c,
                        out_channels=out_c,
                        kernel_size=conv_kernel_size,
                        padding="same"
                    ),
                    nn.ReLU(),
                ) for in_c, out_c in zip(conv_channels[:-1], conv_channels[1:]))
            ),
            nn.Conv2d(
                        in_channels=conv_channels[-1],
                        out_channels=output_size[1], # channel first
                        kernel_size=conv_kernel_size,
                        padding="same"
                    ),
                    nn.Sigmoid(),
        )



class JointSetDecoder(SetDecoder):
    def __init__(
        self,
        name, hidden_size, output_size,
        n_features
    ):
        super().__init__(name, hidden_size, output_size)
        self.layers = nn.Sequential(
                *list(
                    *list((nn.Linear(
                        in_features=in_f,
                        out_features=out_f
                    ),
                    nn.ReLU()
                    ) for in_f, out_f in zip(n_features[:-1], n_features[1:])),
                ),
                nn.Linear(n_features[-1], output_size)
            )

##### //////// #####

class SingleModalityNet(abc.ABC):
    def __init__(self, name, input_size, embedding_size, merged_size):
        """
        input_size: the size of a single observation, not of the whole set.
        """

        self.name = name
        self.input_size = torch.atleast_1d(input_size).detach()
        self.embedding_size = embedding_size
        self.merged_size = merged_size
        self.output_size = self.input_size.detach().clone()
        self.output_size[0].sub_(1).mul_(2) # do not reconstruct time, but double original channels (for mean and std)

        self.encoder = None
        self.decoder = None
    
    def encode(self, x):
        return self.encoder(x)

    def decode(self, R):
        return self.decoder(R)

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

        self.encoder = FrameSetEncoder(
            "frame-encoder",
            self.input_size, self.embedding_size,
            enc_conv_channels, enc_conv_kernel_size, enc_pool_kernel_size
        )       
        self.decoder = FrameSetDecoder(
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

        self.encoder = JointSetEncoder(
            "joint-encoder",
            self.input_size, self.embedding_size,
            enc_fcn_features
        )       
        self.decoder = FrameSetDecoder(
            "joint-decoder",
            self.merged_size, self.output_size,
            dec_fcn_features
        )

##### //////// #####
#####  HIDDEN  #####

# Needed:
# 1. One Interface to represent the process to obtain a single element out of the Set (SetRepresenter, the true NPF part)
# 2. To subclass that to obtain the actual CNP used here
# 3. The multimodal part that takes care of concatenating items
# 4. Another module that adds the time to the (concatenated) hidden repr and then projects it to higher dimension


##### //////// #####