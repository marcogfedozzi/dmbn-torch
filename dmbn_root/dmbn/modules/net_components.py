__all__ = [
    "SetRepresenter",
    "SingleModalityFabricator",
    "FrameDecoder", "FrameEncoder",
    "JointDecoder", "JointEncoder",
    "MMWeightedAdder", "ConstantWeightGenerator", "MMAdder",
    "HiddenTargetRepresenter",
    "TimeConcat", "TimeAdd", "IdentityTimeEncoder", "ProjectorTimeEncoder"
    ]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import abc
from typing import Optional, List

from collections import OrderedDict
from functools import partial

from dmbn.modules.utils import TimeDistributed, LayerChainGenerator, LayerMultiHeadGenerator, DATA_TYPE_
from dmbn.modules.contextualizers import EmptyContextualizer, TimeContextualizer

##### EMBEDDER #####

class Embedder(nn.Module):
    def __init__(self, input_size, hidden_size, normed=False, activation=nn.ReLU):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            activation(),
            nn.LayerNorm(hidden_size) if normed else nn.Identity() # avoid explosion, might not be needed using tanh
        )
            
    def forward(self, x):
        return self.network(x)

##### //////// #####
##### ENCODERS #####

class Encoder(nn.Module, abc.ABC):
    def __init__(self, 
                name,
                input_size, projected_size, hidden_size, embedder_params={}):
        
        super().__init__()
        self.name = name
        self.input_size = input_size
        self.embedder_t = partial(Embedder, projected_size, hidden_size, **embedder_params)
        self.lc_generator = LayerMultiHeadGenerator()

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
        post_activation=(nn.Identity,),
        pre_flattener=nn.Identity,
        proj_size=None,
        embedder_params={}
        ):

        if not proj_size:
            proj_size = \
                input_size[-2]//(pool_kernel_size[-2]**(len(conv_channels)-1)) * \
                input_size[-1]//(pool_kernel_size[-1]**(len(conv_channels)-1)) * \
                conv_channels[-1]
        
        super().__init__(name, input_size, proj_size, hidden_size, embedder_params)

        layer = partial(nn.Conv2d, kernel_size=conv_kernel_size, padding="same", **conv_layer_params)
        pre_activation=(*pre_activation, partial(nn.MaxPool2d, kernel_size=pool_kernel_size))

        self.lc_generator.add_chain_segment(
            layer, activation, conv_channels, 
            pre_linear, pre_activation, 
            post_activation, name=f"{self.name}-c")
        
        self.lc_generator.add_chain_link(pre_flattener, name=f"{self.name}-pf")
        self.layers = self.lc_generator.close_chain((nn.Flatten, self.embedder_t), name=f"{self.name}-e")
        

class JointEncoder(Encoder):
    def __init__(
        self,
        name, input_size, hidden_size,
        n_features,
        linear_layer_params = {},
        activation=nn.ReLU,
        pre_linear=(nn.Identity,),
        pre_activation=(nn.Identity,),
        post_activation=(nn.Identity,),
        embedder_params={}
    ):
        
        super().__init__(name, input_size, n_features[-1], hidden_size, embedder_params)
        
        layer = partial(nn.Linear, **linear_layer_params)
        
        self.lc_generator.add_chain_segment(
            layer, activation, n_features, 
            pre_linear, pre_activation, 
            post_activation, name=f"{self.name}-c")
        self.layers = self.lc_generator.close_chain((self.embedder_t,), name=f"{self.name}-e")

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

        self.lc_generator = LayerMultiHeadGenerator()

        self.layers = nn.Identity()

    def forward(self, x):
        return self.layers(x)


class FrameDecoder(Decoder):
    def __init__(
        self,
        name,
        hidden_size, output_size,
        upsample_conv_channels, conv_kernel_size,
        conv_channels,
        upsample_kernel_size=None,
        unflattener=(nn.Identity,),
        activation=nn.ReLU,
        pre_linear=(nn.Identity,), 
        pre_activation=(nn.Identity,),
        post_activation=(nn.Identity,),
        conv_layer_params = {},
        upsample_activation=nn.ReLU,
        upsample_pre_linear=(nn.Identity,),
        upsample_linear=partial(nn.Conv2d, padding="same"),
        upsample_pre_activation=(nn.Identity,),
        upsample_post_activation=(nn.Identity,),
        out_activation=nn.Sigmoid,
        final_heads: Optional[OrderedDict] = None
    ):
        super().__init__(name, hidden_size, output_size)
        # TODO: enforce correct output dimensions looking at the number of upsampling steps
        # and usample scale

        ## Unflattener

        #self.lc_generator.add_chain_link(unflattener)
        self.lc_generator.add_chain_link(unflattener, name=f"{self.name}-uf")

        ## Upsampling convolutional chain
        
        upsample_conv_channels = (hidden_size[0], *upsample_conv_channels)
        if upsample_kernel_size:
            upsample_linear = partial(upsample_linear, kernel_size=upsample_kernel_size)
        
        upsample_layer = upsample_linear
        self.lc_generator.add_chain_segment(
            upsample_layer, upsample_activation, upsample_conv_channels, 
            upsample_pre_linear, upsample_pre_activation, 
            upsample_post_activation, name=f"{self.name}-upsmpl")

        ## Convolutional chain
        
        conv_channels = (upsample_conv_channels[-1], *conv_channels) # Connect the two Convolutional blocks
        conv_layer = partial(nn.Conv2d, kernel_size=conv_kernel_size, padding="same", **conv_layer_params)
        self.lc_generator.add_chain_segment(
            conv_layer, activation, conv_channels, 
            pre_linear, pre_activation, 
            post_activation, name=f"{self.name}-conv")

        ## Close
        if final_heads is None:
            final_conv = partial(nn.Conv2d,
                            in_channels=conv_channels[-1],
                            out_channels=output_size[0], # channel first
                            kernel_size=conv_kernel_size,
                            padding="same",
                            dtype=DATA_TYPE_)

            self.layers = self.lc_generator.close_chain((final_conv, out_activation), name=f"{self.name}-end")
        else:
            self.layers = self.lc_generator.close_chain(final_heads)
            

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
        out_activation=nn.Tanh,
        final_heads: Optional[OrderedDict] = None
    ):
        super().__init__(name, hidden_size, output_size)

        n_features = (hidden_size, *n_features) # Input is the merged projection

        layer = partial(nn.Linear, **linear_layer_params)

        self.lc_generator.add_chain_segment(
            layer, activation, n_features, 
            pre_linear, pre_activation, 
            post_activation, name=f"{self.name}-c")

        if final_heads is None:
            final_linear = partial(nn.Linear, n_features[-1], output_size)
            self.layers = self.lc_generator.close_chain((final_linear, out_activation), name=f"{self.name}-end")
        else:
            self.layers = self.lc_generator.close_chain(final_heads)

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
                                nn.Linear(
                                    in_features=hidden_size+self.time_joiner.get_output_size(), 
                                    out_features=output_size), 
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
    
class MultimodalHiddenRepresenter(nn.Module):
    def __init__(self, NPF_module, projector, contextualizer) -> None:
        super().__init__()

        self.npf = NPF_module
        self.projector = projector
        self.contextualizer = contextualizer
        
    def forward(self, modalities: List[torch.Tensor], batch_lens, times, target_batch_lens, context: Optional[dict] = None):

        # 4 (5) steps:

        # 1.    Concatenation: for each batch create a single sequence of hidden representations,
        #       mixing the different modalities
        #       (NOTE: the sequences are already padded in each batch to have the same len)
        sequence = torch.cat(modalities, dim=1) # [batch, time_mod1+time_mod2, hidden_len]
        # 2.    Context: contextual information (e.g. time, action label) can be added to each
        #       element in the sequence
        sequence = self.contextualizer(sequence, context)
        # 3.    Time-agnostic representation: combine the hidden previous sequence without
        #       looking at the target times
        # 4.    Time-dependent representation: add the time information and generate the output
        #       hidden representation
        out = self.npf(sequence, batch_lens, times, target_batch_lens)

        # (5.    Projection) optional
        out = self.projector(out)

        return out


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
    def __init__(self, name, input_size, output_size, embedding_size, merged_size):
        """
        input_size: the size of a single observation, not of the whole set.
        """

        self.name = name
        self.input_size = torch.atleast_1d(torch.as_tensor(input_size)).detach()
        self.embedding_size = embedding_size
        self.merged_size = merged_size
        #self.output_size = self.input_size.detach().clone()
        #self.output_size[0].sub_(1).mul_(2) # do not reconstruct time, but double original channels (for mean and std)
        self.output_size = torch.atleast_1d(torch.as_tensor(output_size)).detach()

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

    def __init__(self, module, batch_first=False, **kwargs):
        super().__init__()
        self.module = TimeDistributed(module, batch_first)
        self.batch_first = batch_first
    
    def forward(self, x, batch_len):

        return self.module(x, batch_len)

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
    def __init__(self, batch_first=False):
        super().__init__()
        self.batch_first = batch_first

    # def forward(self, x, t):
    #     """
    #     Assumed to receive the following shapes:
    #     x: [batch, emb_dim]
    #     t: [batch, sequence[, emb_dim]]
# 
    #     Notice that t might contain padding
    #     """
    #     # One copy of x for each entry in t time sequence
    #     x = x.unsqueeze(1)
    #     x = x.expand(x.shape[0], t.shape[1], *list(x.shape[2:])) if self.batch_first else x.expand(t.shape[0], x.shape[1], *list(x.shape[2:]))
    #     t = torch.atleast_3d(t)
    #     return self._inner_forward_(x, t)

    @abc.abstractmethod
    def forward(self, x, t):
        pass
    
    @abc.abstractmethod
    def get_output_size(self, encoded_t_size):
        pass

class TimeConcat(Time_Op):
    def forward(self, x: torch.Tensor, t: torch.Tensor):
        return torch.concat((x, t), dim=-1)

    def get_output_size(self, encoded_t_size):
        return encoded_t_size
    
class TimeAdd(Time_Op):
    def forward(self, x: torch.Tensor, t: torch.Tensor):

        return torch.add(x, t)

    def get_output_size(self, _):
        return 0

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

class ProjectorTimeEncoder(TimeEncoder):
    """
    Projects the time to the same dimension as the hidden representations
    of the modalities.
    """
    def __init__(self, projected_size, activation=nn.Tanh, normed=False) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(1,projected_size),
            activation(),
            nn.LayerNorm(projected_size) if normed else nn.Identity()
        )
        self.projected_size = projected_size

    def forward(self, t):
        t = self.layer(t)
        return t
    
    def get_output_size(self):
        return self.projected_size

class TargetTimeJoiner(nn.Module):
    """
    Class inserts target time information into the Observed Set's representation
    to then be decoded
    """

    def __init__(self, time_joiner: Time_Op, time_encoder: TimeEncoder):
        super().__init__()
        self.time_joiner = time_joiner
        self.time_encoder = time_encoder

    def forward(self, t, x):
        # x: [batch, hid_len]
        # t: [batch, n_queries]

        t = self.time_encoder(t)

        # out: [batch, n_queries, hid_len]

        out = self.time_joiner(x, t)

        return out

    def get_output_size(self):
        return self.time_joiner.get_output_size(self.time_encoder.get_output_size())

##### //////// #####