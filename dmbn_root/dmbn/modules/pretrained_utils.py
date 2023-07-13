# Utility functions to handle pretrained image encoders for Transfer Learning and Fine Tuning

__all__ = ["PretrainedModelDispatcher"]

import torch
import torch.nn as nn

from typing import Tuple, Dict

from dmbn.modules.net_components import Embedder
import copy

class PreprocessImages(nn.Module):
	"""Preprocess images for pretrained models"""

	def __init__(self, weights):
		"""Init preprocessing with weights from torchvision.models"""
		super().__init__()
		self.image_preprocess = weights.transforms()

	def forward(self, x):
		"""
		Preprocess a batch of images
		
		Images are expected to be in the first element of the mm_sequence list
		"""

		return self.image_preprocess(x)

class PretrainedModelDispatcher():
    #compatible_models = ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet_152', 'inception_v3')

    def __init__(self, name, weights, **kwargs) -> None:
            """Load a pretrained model from torchvision.models"""
            #assert name in self.compatible_models, f"Model {name} not supported yet. Supported models are: {self.compatible_models}"
                
            self.weights = torch.hub.load("pytorch/vision", "get_weight", name=weights)
            self.model 	= torch.hub.load('pytorch/vision', name, weights=self.weights)

            for k, v in kwargs.items():
                setattr(self.model,k, v)

    def __call__(self, unfreeze_from, embedding_size, embedding_kwargs) -> Tuple[nn.Module, Dict[str, nn.Module]]:
        """
        Freeze the net up to `unfreeze_from` layer substitute the classification head with the embedding head.

        Freeze all if `unfreeze_from` is 'all', keep it unforzen if `unfreeze_from` is None.
        """

        model = copy.deepcopy(self.model)
        fcn_head_name, fcn_head_layer = self._get_head_(model)

        if unfreeze_from != 'all':
            for name, module in model.named_modules():
                if name == unfreeze_from:
                    break
                for param in module.parameters():
                    param.requires_grad = False

        backbone_layers_dict = {k:v for k, v in filter(lambda kv: kv[0] != fcn_head_name, model.named_children())}


        num_ftrs 	= fcn_head_layer.in_features
        head 		= Embedder(num_ftrs, embedding_size, **embedding_kwargs)
        self._add_head_to_tree_(model, fcn_head_name, head)
        model 		= nn.Sequential(PreprocessImages(self.weights), model) 

        return model, backbone_layers_dict
            
    def _add_head_to_tree_(self, model, head_name, head) -> None:
        layers_ = head_name.split('.')
        if len(layers_) == 1:
            model.add_module(head_name, head)
            return
    
        sm_ = model.get_submodule('.'.join(layers_[:-1]))
        sm_.add_module(layers_[-1], head)
            
    def _get_head_(self, model) -> Tuple[str, nn.Module]:
        """NOTE: the trainable_cells is presented from bottom to top, in reverse order wrt to input propagation"""

        # Get all the children of the model beside the last fc, loop through them from the bottom
        # find the last layer that has no children or the first that is trainable

        fcn_head = None
        
        for name, child in reversed(list(model.named_modules())):
            #last_non_trainable = child
            if isinstance(child, nn.Linear) and fcn_head is None:
                return name, child
    