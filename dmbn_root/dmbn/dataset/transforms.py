__all__ = ["Normalize1D", "GaussNoise1D", "StopMotion", 
	   "TimeImageSplitTransform", "TimeAsChannelTransform", 
	   "RandomSetSample", "UncorrelatedObsTgtSampler", "NoSplitObsTgtSampler", "RandomSequenceSample",
	   "ConstantContinuousTimeDeltaGenerator", "ConstantDiscreteTimeDeltaGenerator", 
	   "SinusoidTimeDeltaGenerator"]

import torch
from typing import List, Tuple, Dict
from math import ceil, floor
import abc

## Transforms ##

class Normalize1D():
		def __init__(self, mean_, std_):
				self.mean = torch.as_tensor(mean_)
				self.std = torch.as_tensor(std_)
				assert self.mean.shape[0] == self.std.shape[0], "Mean and Std must have the same size"

		def __call__(self, sample):
				sample = torch.as_tensor(sample)
				assert sample.shape[-1] == self.mean.shape[0], f"Expected the last dimension of the sample to be {self.mean.shape[0]}, got {sample.shape}"
				return sample.sub(self.mean).divide(self.std)

class GaussNoise1D():
		def __init__(self, mean_, std_):
				self.mean = torch.as_tensor(mean_)
				self.std = torch.as_tensor(std_)
				assert self.mean.shape[0] == self.std.shape[0], "Mean and Std must have the same size"

		def __call__(self, sample):
				return torch.as_tensor(sample).add(torch.randn_like(sample).mul(self.std).add(self.mean))

class StopMotion(torch.nn.Module):
	"""Always repeat at least once, use an external control to enable this or not randomly"""

	def __init__(self, max_num_repetitions=10):
		super().__init__()
		self.max_num_repetitions = max_num_repetitions

	def forward(self, mm_sequence):
		seq_len = mm_sequence[0].shape[0]
		stop_idx 	= torch.randint(0, seq_len, (1,)).item()
		num_rep 	= torch.randint(1, self.max_num_repetitions, (1,)).item()

		for i in range(len(mm_sequence)):
			mm_sequence[i] = torch.cat(
				[
					mm_sequence[i][:stop_idx],
					torch.repeat_interleave(mm_sequence[i][stop_idx].unsqueeze(0), num_rep, dim=0),
					mm_sequence[i][stop_idx:],
				]
			)
		
		return mm_sequence

###################################################################
		
class TimeDeltaGenerator(abc.ABC):
	@abc.abstractmethod
	def __call__(self, signal: torch.Tensor) -> torch.Tensor:
		pass

class ConstantContinuousTimeDeltaGenerator(TimeDeltaGenerator):
	def __call__(self, signal: torch.Tensor) -> torch.Tensor:
		return torch.linspace(0,1,signal.shape[0])
	
class ConstantDiscreteTimeDeltaGenerator(TimeDeltaGenerator):
	def __call__(self, signal: torch.Tensor) -> torch.Tensor:
		return torch.arange(0,signal.shape[0])


class SinusoidTimeDeltaGenerator(TimeDeltaGenerator):
	"""
	Generated delta_t as as a piecewise function
	"""

	def __init__(self) -> None:
		super().__init__()

	def __call__(self, signal: torch.Tensor) -> torch.Tensor:
		"""
		- sample the support for the sinusoid (start: uniform, end: normal)
		- sample the support on the time (start: uniform, end: uniform)
		- generate the piecewise function
		- compute approx integral and use it to normalize
		"""

		sample_intervals = torch.zeros(signal.shape[0], dtype=torch.float32)
		x_a, x_b = self._sample_sin_support_()
		ind_i, ind_j = torch.randperm(signal.shape[0])[:2].sort()[0] # indexes

		num_sin_samples = int(ind_j - ind_i)
		sin_subfunc = torch.sin(torch.linspace(float(x_a), float(x_b), num_sin_samples)) # the nonlinear part

		# if ind < ind_i:
		sample_intervals[:ind_i] = sin_subfunc[0]

		# if ind >= ind_j:
		sample_intervals[ind_j:] = sin_subfunc[-1]

		# if ind_i < ind < ind_j
		sample_intervals[ind_i:ind_j] = sin_subfunc

		# raise the function in order to avoid deltas going to 0
		min_ = sample_intervals.min()
		sample_intervals = sample_intervals.sub(min_).add(1e-1)

		integral_ = sample_intervals.sum()

		sample_intervals = sample_intervals.div(integral_)


		return torch.cumsum(sample_intervals, dim=0)

	def _sample_sin_support_(self):
		"""
		Start falls anywhere, while end is usually halp a period away from start.
		"""

		start 	= torch.rand((1,)).mul(2*torch.pi).item()
		end 	= torch.clamp(torch.randn((1,)), min=-3, max=3).mul(torch.pi/3).add(torch.pi).add(start).item()
		return start, end

###################################################################

class TimeInsertionTransform(abc.ABC):

	@abc.abstractmethod
	def __call__(self, frame_sequence, time_sequence, indexes=None, max_len=-1) -> Tuple[torch.Tensor, torch.Tensor]:
			"""
			Return a copy of the original sequence of frames, with time added somehow, as well as the time entire sequence
			"""

			pass
	
	def get_transformed_size(self, data_size) -> torch.Size:
		pass

class TimeImageSplitTransform():
		def __call__(self, frame_sequence, time_sequence, indexes=None, max_len=-1):

			frame_sequence = torch.as_tensor(frame_sequence)

			if indexes is not None and len(indexes) >= 0:
				time_sequence = time_sequence[indexes]

			# frame_sequence shape: [T,C,W,H]
			return frame_sequence, time_sequence
		
		def get_transformed_size(self, data_size):
			return  data_size
		
class TimeAsChannelTransform(TimeImageSplitTransform):
	def __call__(self, frame_sequence, time_sequence, indexes=None, max_len=-1):
		"""
		Return a copy of the original sequence of frames, where a time index is added as a 4th channel 
		"""
		frame_sequence, time_sequence =  super().__call__(frame_sequence, time_sequence, indexes, max_len)

		# NOTE: is this one-line cat, unsqueezing, and expansion really necessary?
		# No, but doing things in one line apparently makes it clear you know what you are doing.
		frame_sequence = torch.cat(
			(
				frame_sequence,
				time_sequence.view(-1, *(1,)*(frame_sequence.dim()-1)).expand(-1, 1, *list(frame_sequence.shape[2:]))
			),
			dim=1
		)
		return frame_sequence, time_sequence
	
	def get_transformed_size(self, data_size):
		s = list(data_size)
		s[0] += 1
		return torch.Size(s)

# class DiscreteTimeImageSplitTransform(TimeInsertionTransform):
# 		def __call__(self, frame_sequence, indexes=None, max_len=-1):
# 			"""
# 			Return a copy of the original sequence of frames, where a time index is added as a 4th channel 
# 			"""
# 
# 			frame_sequence = torch.as_tensor(frame_sequence)
# 
# 			if max_len <= 0:
# 					max_len = frame_sequence.shape[0]
# 
# 			if indexes is  None:
# 				indexes = torch.arange(max_len)
# 
# 			# frame_sequence shape: [T,C,W,H]
# 			return frame_sequence, torch.as_tensor(indexes, dtype=torch.int64)
# 		
# 		def get_transformed_size(self, data_size):
# 			return  data_size


##################################################################

class RandomSetSample():
		def __init__(
						self, **kwargs
						):
				"""
				Args: 
				min_samples: minumum number of samples to pick
				max_samples: maximum number of samples to pick
				perc_min_samples: minumum percentage of samples to pick 
						(if specified, the absolute values will take precedence)
				perc_max_samples: maximum percentage of samples to pick 
						(if specified, the absolute values will take precedence)
				"""

				self.sample_limits = {}
				for minmax in ("min", "max"):
						try:
								val_ = kwargs[f"{minmax}_samples"]
								is_perc_ = False
						except KeyError:
								try:
										val_ = kwargs[f"perc_{minmax}_samples"]
										is_perc_ = True
								except KeyError:
										raise KeyError("You should declare at least an absolute or percentage value for both min and max limits")

						self.sample_limits[minmax] = self.NumSamplesDefiner(val_, is_perc_, minmax=="min")

		def __call__(self, sequence: Tuple[List[torch.Tensor],List[torch.Tensor]]) -> Tuple[List[torch.Tensor], torch.Tensor]:
				"""
				Get the full sequence of images and joints, from that select a random number
				of samples to be the observation set and another one to be the target set.
				"""
				seq_len = sequence[0].shape[0]

				# Unnecessary check: assume you know what you are doing
				# for i in range(1,len(sequence)):
				#     assert sequence[i].shape[0] == seq_len, "all modalities should have the same sequence length"
				
				num_observations_ = torch.randint(self.sample_limits["min"](seq_len), self.sample_limits["max"](seq_len)+1, (1,))

				idxs_ = torch.randperm(seq_len)[:num_observations_]
		
				# For each tensor in the list return a view to only selected indexes

				return list(mod_seq[idxs_].detach().clone() for mod_seq in sequence), idxs_

		class NumSamplesDefiner():
				"""
				An utility class to return the min(max) absolute(percentage) cardinality given a total.
				"""

				def __init__(self, val: float, is_perc: bool, is_min: bool):
						self.is_perc = is_perc
						self.val = val if not is_perc else min(val, 1.0)
						self.round_ = ceil if is_min else floor

				def __call__(self, tot: int) -> int:
						return min(self.val, tot) if not self.is_perc else self.round_(self.val*tot)

class UncorrelatedObsTgtSampler():
	"""
	Can be used for both observations and targets in parallel, as the two sets need not have
	an empty intersection.
	"""

	def __init__(self, target_include_obs=False, **kwargs):
		obs_kwargs, tgt_kwargs = {}, {}
		for key, value in kwargs.items():
			if "observation" in key or "obs" in key:
				obs_kwargs[self._clean_key_(key)] = value
			elif "target" in key or "tgt" in key:
				tgt_kwargs[self._clean_key_(key)] = value
		
		self.observation_sampler    = RandomSetSample(**obs_kwargs)
		self.target_sampler         = RandomSetSample(**tgt_kwargs)
		self.target_include_obs 		= target_include_obs

	def __call__(self, sequence: Tuple[List[torch.Tensor],List[torch.Tensor]]) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
		observation, idxs_o = self.observation_sampler(sequence)
		target     , idxs_t = self.target_sampler(sequence)
		
		if self.target_include_obs:
			idxs_o_to_add = torch.as_tensor(list(set(idxs_o.numpy()) - set(idxs_t.numpy())), dtype=torch.long)
			idxs_t        = torch.cat((idxs_t, idxs_o_to_add), dim=0)
			for i, mod in enumerate(sequence):
					target[i] = torch.cat((target[i], mod[idxs_o_to_add].detach().clone()), dim=0)  

		return observation, target, idxs_o, idxs_t
	
	def _clean_key_(self, key):
		return "_".join(key.split("_")[1:])

class NoSplitObsTgtSampler():
	def __call__(self, sequence: List[torch.Tensor]) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
		observation = sequence
		target = [m.detach().clone() for m in sequence]
		idxs_o = torch.arange(sequence[0].shape[0])
		idxs_t = idxs_o.detach().clone()

		return observation, target, idxs_o, idxs_t
	

class RandomSequenceSample():
	"""
	A sampler that, given the full sequence of (framse,joints) selects a subsequecne with length 
	`sequence_length` of consecutive items. Of that list, between `obs_min_samples` and `obs_max_samples`
	items are selected as observations and between `tgt_min_samples` and `tgt_max_samples` of
	the rest are selected as targets
	(or the two subsets are returned as target if `target_include_obs==True`).
	
	The idea behind this sampler is to strentghen the temporal coherence of the observations 
	"""
	def __init__(self,
	    target_include_obs=False, sequence_length=10, 
	    obs_min_samples=1, obs_max_samples=1,
	    tgt_min_samples=-1, tgt_max_samples=-1,
		):

		assert sequence_length >= obs_max_samples+tgt_max_samples, "the sequence length should be at least the sum of the max number of observations and targets"

		self.target_include_obs = target_include_obs
		self.sequence_length 	= sequence_length
		self.obs_min_samples 	= obs_min_samples
		self.tgt_min_samples 	= tgt_min_samples
		self.obs_max_samples 	= obs_max_samples
		self.tgt_max_samples 	= tgt_max_samples

	def __call__(self, sequence: Tuple[List[torch.Tensor],List[torch.Tensor]]) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
		"""Select among the sequece"""

		seq_len = sequence[0].shape[0]

		# Select a random starting point
		start_idx = torch.randint(0, max(seq_len-self.sequence_length,1), (1,))

		# Select the sequence (randomize the order)
		idxs_ = torch.randperm(self.sequence_length)+start_idx

		# Select the observation and target sets
		num_observations_ = torch.randint(self.obs_min_samples, self.obs_max_samples+1, (1,))
		num_targets_      = torch.randint(self.tgt_min_samples, self.tgt_max_samples+1, (1,))

		# Select the observation set
		idxs_o = idxs_[:num_observations_]

		# Select the target set
		if self.target_include_obs:
			idxs_t = idxs_[:num_observations_+num_targets_]
		else:
			idxs_t = idxs_[num_observations_:num_observations_+num_targets_]

		# For each tensor in the list return a view to only selected indexes
		observation = list(mod_seq[idxs_o].detach().clone() for mod_seq in sequence)
		target      = list(mod_seq[idxs_t].detach().clone() for mod_seq in sequence)
		return observation, target, idxs_o, idxs_t

# TODO: allow the sampler to increase the sequence length with time, by applying a "scheduler"
# (notice that this won't change the max num of observations and targets, but simply decrease
# the time coherency of the observations)