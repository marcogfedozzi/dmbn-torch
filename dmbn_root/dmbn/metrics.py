__all__ = ["SequenceMetric"]

import torch
from torchmetrics import (
    PeakSignalNoiseRatio, MultiScaleStructuralSimilarityIndexMeasure,
    StructuralSimilarityIndexMeasure, 
    MeanSquaredError,
	MetricCollection)

from dmbn.modules.utils import reshape_padded_td, expand_time_indexes

from typing import Dict



class SequenceMetric():
	def __init__(self, reduction="mean", modalities=('frame', 'joint')):
		if 		reduction == 'none': 	self.reduction = torch.nn.Identity()
		elif 	reduction == 'mean': 	self.reduction = torch.sum
		elif 	reduction == 'sum': 	self.reduction = torch.mean
		else:	raise ValueError(f"Unknown reduction type {reduction}")

		self.metric_collection = {} # use different metrics for different modalities
		self.metric_collection[modalities[0]] = MetricCollection([
			StructuralSimilarityIndexMeasure(),
			#MultiScaleStructuralSimilarityIndexMeasure(kernel_size=7, data_range=1.0),
			PeakSignalNoiseRatio(data_range=1.0)
		])
		# TODO: a better metric (that could be used for the loss too)
		# would be the EEF distance given the generated angles, which would need the
		# model of the robotic arm
		self.metric_collection[modalities[1]] = MetricCollection([MeanSquaredError()])

	def __call__(self, prediction: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor], target_lens):
		out = {}
		for mod in target.keys():

			prd = prediction[mod]
			tgt = target[mod]
			ch_size = prd.shape[2]//2

			prd = prd[:, :, :ch_size]
			tgt = tgt[:, :, :ch_size]

			# TODO: notice that to have custom accumulation
			# I would need to compute the metric in a for loop over batches
			# considering only the non-padded values
			idx = expand_time_indexes(target_lens, tgt.shape[1], tgt.device)
			td_tgt = reshape_padded_td(tgt, idx)
			td_prd = reshape_padded_td(prd, idx)

			out[mod] = self.metric_collection[mod](td_prd, td_tgt)

			#print(f"[DEBUG] SequenceMetric {out[mod]=}")
		
		return out
	
	def __repr__(self) -> str:
		s = ''
		for k, v in self.metric_collection.items():
			s += f'[{k}]: {v}'

		return s
	
	def compute(self):
		out = {}
		for k, v in self.metric_collection.items():
			out[k] = v.compute()
		
		return out

	def reset(self):
		for v in self.metric_collection.values():
			v.reset()
