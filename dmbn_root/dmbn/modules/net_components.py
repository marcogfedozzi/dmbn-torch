__all__ = [
    "SetRepresenter",
    "SingleModalityFabricator",
    "FrameDecoder", "FrameEncoder",
    "JointDecoder", "JointEncoder",
    "MMWeightedAdder", "ConstantWeightGenerator", "MMAdder",
    "HiddenTargetRepresenter", "TimeDistributed",
    "TimeConcat", "IdentityTimeEncoder",
    "reshape_padded_td", "expand_time_indexes"
    ]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import abc

from typing import List

from functools import partial

DATA_TYPE_ = torch.float32

# SEE: https://discuss.pytorch.org/t/any-pytorch-function-can-work-as-keras-timedistributed/1346/4
# NOTE: working on batch is identical to working on a set of data as weights of the 
# components are shared across batches the same way they would be shared across samples in a set
# Here the NPF implementation will then operate differently downstream, by merging the "samples as batches"
# without propagating them in parallel until the end.

def expand_time_indexes(time_per_batch, pad_time_len, device='cpu'):
    return torch.as_tensor([j for i, k in enumerate(time_per_batch) for j in np.arange(k)+pad_time_len*i], device=device, dtype=torch.long).requires_grad_(False)
    
def reshape_padded_td(x: torch.Tensor, exp_indices: torch.Tensor):
    return torch.index_select(x.contiguous().view((-1, *list(x.shape[2:]))), 0, exp_indices) # concat in 1D only the "true" input values, avoiding the padding ones
     

class TimeDistributed(nn.Module):
    def __init__(self, module, batch_first=False):
        super().__init__()
        self.inner = module
        self.batch_first = batch_first

    def forward(self, x: torch.Tensor, time_per_batch, t: torch.Tensor = None):

        # Split de-batching and rebatching into foos to be reused for subclassed instance

        if t is not None:
            # reshape into [b,t,c=1]
            # if t is 1d, each means that t there is 1 time frame per batch
            # t: shape [b,t,c] -> the time might be encoded to higher dim (d)
            t = torch.atleast_2d(t).unsqueeze(2)
            # x: shape [b,1,c,(w,h)] -> no time dimension, needs to be unsqzs and expndd
            x = x.expand(x.shape[0], t.shape[1], *list(x.shape[2:])) if self.batch_first else x.expand(t.shape[0], x.shape[1], *list(x.shape[2:]))

        if len(x.size()) <= 2:
            return self.inner(x)

        # Squash samples and timesteps into a single axis
        # x_reshape = x.contiguous().view(-1, *list(x.shape[2:]))  # (samples * timesteps, input_size)

        batch_size      = x.size(0) if self.batch_first else x.size(1)
        pad_time_len    = x.size(1) if self.batch_first else x.size(0)

        # NOTE: while MaskedTensors would be the simplest implementation for this problem, their
        # propagation through a Module seems to not be supported yet.

        # exp_indices = torch.as_tensor([j for i, k in enumerate(batch_len) for j in np.arange(k)+pad_time_len*i]).requires_grad_(False).to(device=x.device)
        exp_indices = expand_time_indexes(time_per_batch, pad_time_len, x.device)

        # x_reshape   = torch.index_select(x.contiguous().view((-1, *list(x.shape[2:]))), 0, exp_indices) # concat in 1D only the "true" input values, avoiding the padding ones
        x_reshape   = reshape_padded_td(x, exp_indices)
        
        if t is not None:
            t_reshape   = reshape_padded_td(t, exp_indices)
            y = self.inner(x_reshape, t_reshape)
        else:
            y = self.inner(x_reshape)

        # We now need to re-pad the output

        y_pad = torch.zeros((batch_size*pad_time_len, *list(y.shape[1:])), device=x.device)
        y_pad[exp_indices] = y # grads are passed through the "IndexPut" block

        # We have to reshape Y
        if self.batch_first:
            y_pad = y_pad.contiguous().view(x.size(0), -1, *list(y_pad.shape[1:]))  # (samples, timesteps, output_size)
        else:
            y_pad = y_pad.contiguous().view(-1, x.size(1), *list(y_pad.shape[1:]))  # (timesteps, samples, output_size)

        return y_pad
    
    # def __getattr__(self, *args):
        # return self.inner.__
        
    def get_output_size(self, *args):
        # TODO: this in not robust, should use "__getattr__" but there appears to be some underlying magic
        # that causes recursion
        if hasattr(self.inner, 'get_output_size'):
            return self.inner.get_output_size(*args)
        else:
            return None

##### EMBEDDER #####

class Embedder(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.network = nn.Linear(input_size, hidden_size)
            
    def forward(self, x):
        x = self.network(x)
        x = F.relu(x)
        return x

##### //////// #####
##### GENERATOR #####

class LayerChainGenerator(nn.Module, abc.ABC):
    def __init__(self):
        super().__init__()

        self.layer_list = []
        self.layers = None
    
    def add_chain_link(self, module: type[nn.Module]):
        self.layer_list.append((module(),))
    
    def add_chain_segment(self,
                layer: type[nn.Module],
                activation: type[nn.Module],
                channel_list,
                pre_linear=(nn.Identity,), # use `partial(module, params)` to pass module classes with parameters
                pre_activation=(nn.Identity,),
                post_activation=(nn.Identity,)):
        
        self.layer_list += self._construct_layer_list_(layer, activation, pre_linear, pre_activation, post_activation, channel_list)
    
    def close_chain(self, final_transform):
        self.layers =  nn.Sequential(
            *[l_ for cell in self.layer_list for l_ in cell],
            *[pe() for pe in final_transform]
        )
        return self.layers

    @classmethod
    def _construct_layer_list_(cls, layer: nn.Module, activation, pre_linear, pre_activation, post_activation, channel_list):
        return ((
                *(pl() for pl in pre_linear),
                layer(
                    in_c,
                    out_c,
                    dtype=DATA_TYPE_
                ),
                *(pa() for pa in pre_activation),
                activation(), 
                *(po() for po in post_activation),
                ) for in_c, out_c in zip(channel_list[:-1], channel_list[1:])) # features or channels
    

##### //////// #####
##### ENCODERS #####

class Encoder(nn.Module, abc.ABC):
    def __init__(self, 
                name,
                input_size, projected_size, hidden_size):
        
        super().__init__()
        self.name = name
        self.input_size = input_size
        self.embedder_t = partial(Embedder, projected_size, hidden_size)
        self.lc_generator = LayerChainGenerator()

        self.layers = nn.Identity()
    
    def forward(self, x):
        return self.layers(x)

class FrameEncoder(Encoder):
    def __init__(
        self,
        name,
        input_size, hidden_size,
        conv_channels, conv_kernel_size, pool_kernel_size,
        conv_layer_params = {},
        activation=nn.ReLU,
        pre_linear=(nn.Identity,), # use `partial(module, params)` to pass module classes with parameters
        pre_activation=(nn.Identity,),
        post_activation=(nn.Identity,)
        ):

        hid_conv_size = \
            input_size[-2]//(pool_kernel_size[-2]**(len(conv_channels)-1)) * \
            input_size[-1]//(pool_kernel_size[-1]**(len(conv_channels)-1)) * \
            conv_channels[-1]
        
        super().__init__(name, input_size, hid_conv_size, hidden_size)

        layer = partial(nn.Conv2d, kernel_size=conv_kernel_size, padding="same", **conv_layer_params)
        pre_activation=(*pre_activation, partial(nn.MaxPool2d, kernel_size=pool_kernel_size))

        self.lc_generator.add_chain_segment(layer, activation, conv_channels, pre_linear, pre_activation, post_activation)
        self.layers = self.lc_generator.close_chain((nn.Flatten, self.embedder_t))
        

class JointEncoder(Encoder):
    def __init__(
        self,
        name, input_size, hidden_size,
        n_features,
        linear_layer_params = {},
        activation=nn.ReLU,
        pre_linear=(nn.Identity,),
        pre_activation=(nn.Identity,),
        post_activation=(nn.Identity,)
    ):
        
        super().__init__(name, input_size, n_features[-1], hidden_size)
        
        layer = partial(nn.Linear, **linear_layer_params)
        
        self.lc_generator.add_chain_segment(layer, activation, n_features, pre_linear, pre_activation, post_activation)
        self.layers = self.lc_generator.close_chain((self.embedder_t,))


##### //////// #####
##### DECODERS #####

class Decoder(nn.Module, abc.ABC):
    def __init__(
        self,
        name, 
        hidden_size, output_size,
    ): 
        super().__init__()
        self.name = name
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.lc_generator = LayerChainGenerator()

        self.layers = nn.Identity()

    def forward(self, x):
        return self.layers(x)


class FrameDecoder(Decoder):
    def __init__(
        self,
        name,
        hidden_size, output_size,
        upsample_conv_channels, conv_kernel_size, upsample_scale, upsample_mode,
        conv_channels,
        activation=nn.ReLU,
        pre_linear=(nn.Identity,), 
        pre_activation=(nn.Identity,),
        post_activation=(nn.Identity,),
        conv_layer_params = {},
        upsample_activation=nn.ReLU,
        upsample_pre_linear=(nn.Identity,), 
        upsample_pre_activation=(nn.Identity,),
        upsample_post_activation=(nn.Identity,),
        upsample_conv_layer_params = {},
        out_activation=nn.Sigmoid
    ):
        super().__init__(name, hidden_size, output_size)
        # TODO: enforce correct output dimensions looking at the number of upsampling steps
        # and usample scale

        ## Unflattener

        self.lc_generator.add_chain_link(partial(nn.Unflatten, 1, hidden_size))

        ## Upsampling convolutional chain
        
        upsample_conv_channels = (hidden_size[0], *upsample_conv_channels)
        upsample_layer = partial(nn.Conv2d, kernel_size=conv_kernel_size, padding="same", **upsample_conv_layer_params)
        upsample_post_activation = (*upsample_post_activation, partial(nn.Upsample, scale_factor=upsample_scale, mode=upsample_mode))
        self.lc_generator.add_chain_segment(upsample_layer, upsample_activation, upsample_conv_channels, upsample_pre_linear, upsample_pre_activation, upsample_post_activation)

        ## Convolutional chain
        
        conv_channels = (upsample_conv_channels[-1], *conv_channels) # Connect the two Convolutional blocks
        conv_layer = partial(nn.Conv2d, kernel_size=conv_kernel_size, padding="same", **conv_layer_params)
        self.lc_generator.add_chain_segment(conv_layer, activation, conv_channels, pre_linear, pre_activation, post_activation)

        ## Close

        final_conv = partial(nn.Conv2d,
                        in_channels=conv_channels[-1],
                        out_channels=output_size[0], # channel first
                        kernel_size=conv_kernel_size,
                        padding="same",
                        dtype=DATA_TYPE_)

        self.layers = self.lc_generator.close_chain((final_conv, out_activation))

class JointDecoder(Decoder):
    def __init__(
        self,
        name, hidden_size, output_size,
        n_features,
        activation=nn.ReLU,
        pre_linear=(nn.Identity,), 
        pre_activation=(nn.Identity,),
        post_activation=(nn.Identity,),
        linear_layer_params = {},
        out_activation=nn.Tanh
    ):
        super().__init__(name, hidden_size, output_size)

        n_features = (hidden_size, *n_features) # Input is the merged projection

        layer = partial(nn.Linear, **linear_layer_params)

        self.lc_generator.add_chain_segment(layer, activation, n_features, pre_linear, pre_activation, post_activation)

        final_linear = partial(nn.Linear, n_features[-1], output_size)
        self.layers = self.lc_generator.close_chain((final_linear, out_activation))

class HiddenTargetRepresenter(nn.Module):
    # Call modality merger and time embedder, then forward to 1-layer FCN
    def __init__(self, hidden_size, output_size, time_joiner, time_encoder, projector=None):
        super().__init__()
        self.hidden_size    = hidden_size # trust it's coherent with other operations
        self.output_size    = output_size
        self.time_joiner    = TargetTimeJoiner(time_joiner, time_encoder)
        if projector:
            self.projector  = projector
        else:
            self.projector = nn.Sequential(
                                nn.Linear(in_features=hidden_size+self.time_joiner.get_output_size(), out_features=output_size), 
                                nn.ReLU()
                            )
    
    def forward(self, h, t):
        """
        The list of modalities' set representation is first merged,
        then time is added (possibly itself embedded somehow), 
        and the resulting hidden representation is projected
        through a linear layer.
        `time_lens` represents the actual length in time of each batch

        """

        # TODO: TimeDistributed Subclass with parallel time encoding for this module

        # TODO: join the time_joiner and projector in one single module, to which TimeDistributed is applied
        # in order to remove redundant double pass from padded->unpadded->padded

        # h = self.mm_joiner(modalities)
        h = self.time_joiner(h, t)
        h = self.projector(h)
        return h


# What should the TDHiddenmerger do:
# get modalities (dict(str, tensor)), where each modality is in the shape
# [b,t,c,(w,h)]
# get a tensor of times with len = t dimension in the modalities
# the only difference emerges in the time concatenation:
# if t is a tensor, then h will expand to accomodate also the time dimension
# (while h will not have it, as it's been shrinked in the joining process)
# then the projector must be TimeDistributed, but that can be accomplished by passing
# it from the outside. Therefore, the changes needed are simply:
# - make time joiner able to deal with a tensor of times
# - make the projector TD


##### //////// #####

class SingleModalityFabricator(abc.ABC):
    def __init__(self, name, input_size, embedding_size, merged_size):
        """
        input_size: the size of a single observation, not of the whole set.
        """

        self.name = name
        self.input_size = torch.atleast_1d(torch.as_tensor(input_size)).detach()
        self.embedding_size = embedding_size
        self.merged_size = merged_size
        self.output_size = self.input_size.detach().clone()
        self.output_size[0].sub_(1).mul_(2) # do not reconstruct time, but double original channels (for mean and std)

        self.encoder = nn.Identity()
        self.decoder = nn.Identity()
    
    def __call__(self) -> List[nn.Module]:
        return self.encoder, self.decoder

##### //////// #####
#####  HIDDEN  #####

# Needed:
# [x] One Interface to represent the process to obtain a single element out of the Set (SetRepresenter, the true NPF part)
# [x] To subclass that to obtain the actual CNP used here
# [x] The multimodal part that takes care of concatenating items
# [x] Another module that adds the time to the (concatenated) hidden repr and then projects it to higher dimension

class SetRepresenter(nn.Module):
    """
    A class that generates a single representative element for a set of items.
    """

    def __init__(self, module, npf_type, batch_first=False, **kwargs):
        super().__init__()
        self.module = TimeDistributed(module, batch_first)
        self.npf = npf_type(batch_first, **kwargs)
        self.batch_first = batch_first
    
    def forward(self, x, batch_len):

        return self.npf(self.module(x, batch_len), batch_len)

##### //////// #####
##### MULTIMOD #####

class MM_Op(abc.ABC):
    def __init__(self, name=""):
        self.name = name
    @abc.abstractmethod
    def __call__(self, modalities: List[torch.Tensor]):
        pass

class MMAdder(MM_Op):
    def __call__(self, modalities: List[torch.Tensor]):
        # NOTE: the summation would return a tensor [b,*(dim)], but we need to add a fictious
        # dimension in order for TimeDistributed to handle it correctly
        return torch.sum(torch.stack(modalities), dim=0, keepdim=False).unsqueeze(1)
        
class MMWeightedAdder(MM_Op):
    def __init__(self, weight_generator):
        super().__init__()
        self.weight_generator = weight_generator

    def __call__(self, modalities: List[torch.Tensor]):
        weights = self.weight_generator(device=modalities[0].device, dtype=modalities[0].dtype)
        return torch.sum(torch.stack(modalities).mul(weights.view(-1, *(1,)*modalities[0].dim())), dim=0, keepdim=False).unsqueeze(1)

class WeightGenerator(abc.ABC):
    """
    Class to generate the weights to be used in weighted addition of hidden representations.
    This abstract class can be instantiated to generate weigths that are constant, random,
    or dependent on external factors (e.g. the observation themselves).
    """

    def __init__(self, w_size, normalized: bool = False, **kwargs):
        self.w_size = w_size # number of modalities
        # self.normalized = normalized
        self.op = (lambda w : w.div(w.sum())) if normalized else (lambda w: w)

    def __call__(self, **gen_kwargs):
        return self.op(self._gen_weights_(**gen_kwargs))
        
    @abc.abstractmethod
    def _gen_weights_(self):
        pass


class ConstantWeightGenerator(WeightGenerator):
    """
    Class to generate constant weights for the weighted addition of hidden representations.
    """

    def __init__(self, w_size, normalized: bool = False, **kwargs):
        super().__init__(w_size, normalized, **kwargs)

        self.weights = kwargs.pop("weights", (1.0,)*self.w_size)
        assert len(self.weights) == self.w_size

    def _gen_weights_(self, **kwargs):
        return torch.tensor(self.weights, **kwargs)

#############

class MMConcatenator(MM_Op):
    def __call__(self, modalities: List[torch.Tensor]):
        return torch.cat(modalities, dim=0)

class MultimodalJoiner(nn.Module):
    # WARN: we first find the representative element for each modality, then merge those.
    # Could I make this more general to allow the inverse order somehow?

    def __init__(self, joiner_module: MM_Op, modality_modifiers = None):
        super().__init__()
        self.joiner_module = joiner_module
        self.modality_modifiers = modality_modifiers

    def forward(self, modalities: List[torch.Tensor], **kwargs):
        """
        `modalities` is assumed to bo a list of encodings.
        The `N` tensors are assumed to have the same dimension
        otherwise a list of 1-layer FCN can be passed modality modifier .
        """
        if self.modality_modifiers:
            modalities = list(foo(modality) for foo, modality in zip(self.modality_modifiers, modalities))

        return self.joiner_module(modalities, **kwargs)


##### //////// #####
#####   TIME   #####

class Time_Op(nn.Module, abc.ABC):
    @abc.abstractmethod
    def forward(self, x, t):
        pass
    
    @abc.abstractmethod
    def get_output_size(self, encoded_t_size):
        pass

class TimeConcat(Time_Op):
    def forward(self, x: torch.Tensor, t: torch.Tensor):
        return torch.concat((x, t), dim=1)

    def get_output_size(self, encoded_t_size):
        return encoded_t_size

class TimeEncoder(nn.Module, abc.ABC):
    @abc.abstractmethod
    def forward(self, t):
        pass

    @abc.abstractmethod
    def get_output_size(self):
        pass

class IdentityTimeEncoder(TimeEncoder):
    def forward(self, t: torch.Tensor):
        return t

    def get_output_size(self):
        return 1

class TargetTimeJoiner(nn.Module):
    """
    Class inserts target time information into the Observed Set's representation
    to then be decoded
    """

    def __init__(self, time_joiner: Time_Op, time_encoder: TimeEncoder):
        super().__init__()
        self.time_joiner = time_joiner
        self.time_encoder = time_encoder

    def forward(self, x, t):
        t = self.time_encoder(t)

        return self.time_joiner(x, t)

    def get_output_size(self):
        return self.time_joiner.get_output_size(self.time_encoder.get_output_size())

##### //////// #####