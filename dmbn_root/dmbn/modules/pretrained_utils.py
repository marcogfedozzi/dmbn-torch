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
    compatible_models = ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet_152', 'inception_v3')

    def __init__(self, name, weights) -> None:
            """Load a pretrained model from torchvision.models"""
            assert name in self.compatible_models, f"Model {name} not supported yet. Supported models are: {self.compatible_models}"
                
            self.weights = torch.hub.load("pytorch/vision", "get_weight", name=weights)
            self.model 	= torch.hub.load('pytorch/vision', name, weights=self.weights)

            if name == 'inception_v3':
                self.model.aux_logits = False

            
    def __call__(self, unfrozen_layers, embedding_size, embedding_kwargs) -> Tuple[nn.Module, Dict[str, nn.Module]]:
        """Freeze the net up to the last unfrozen_layer cell and substitute the classification head with the embedding head"""

        model = copy.deepcopy(self.model)
        trainable_cells, (fcn_head_name, fcn_head_layer) = self._get_last_trainable_layer(model)

        for l in trainable_cells[unfrozen_layers:]:
            for param in l.parameters():
                param.requires_grad = False

        backbone_layers_dict = {k:v for k, v in filter(lambda kv: kv[0] != fcn_head_name, model.named_children())}


        num_ftrs 	= fcn_head_layer.in_features
        head 		= Embedder(num_ftrs, embedding_size, **embedding_kwargs)
        model.add_module(fcn_head_name, head)
        model 		= nn.Sequential(PreprocessImages(self.weights), model) 

        return model, backbone_layers_dict
            
            
            
    def _get_last_trainable_layer(self, model) -> Tuple[int, str]:
        """NOTE: the trainable_cells is presented from bottom to top, in reverse order wrt to input propagation"""

        # Get all the children of the model beside the last fc, loop through them from the bottom
        # find the last layer that has no children or the first that is trainable

        fcn_head = None
        trainable_cells = []
        
        for name, child in reversed(list(model.named_children())):
            #last_non_trainable = child
            if isinstance(child, nn.Linear) and fcn_head is None:
                fcn_head = (name, child)
                continue

            # if len(list(child.children())) > 0 or hasattr(child, 'weight'):
            #     # exit at the first non-normalization/pooling/dropout layer
            #     break

            # always retrain the normalization layers befor the fc/head if present
            if sum(1 for _ in filter(lambda p: p.requires_grad, child.parameters())) > 0 and not self._is_norm_layer_(child):
                trainable_cells.append(child)

        return trainable_cells, fcn_head
    
    @classmethod
    def _is_norm_layer_(cls, layer):
        return 'Norm' in type(layer).__name__ 