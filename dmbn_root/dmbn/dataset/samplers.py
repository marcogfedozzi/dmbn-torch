__all__ = [
	   "RandomSetSample", "RandomSetSample", "NoSplitObsTgtSampler", "RandomSequenceSample", "FixedExtremaSample"
	   ]

import torch
from typing import List, Tuple, Dict
from math import ceil, floor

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

# NOTE: this class is not used but it is kept for future reference
class UncorrelatedObsTgtSampler():
	"""
	Can be used for both observations and targets in parallel, as the two sets need not have
	an empty intersection.
	"""

	def __init__(self, target_include_observation=False, **kwargs):
		obs_kwargs, tgt_kwargs = {}, {}
		for key, value in kwargs.items():
			if "observation" in key or "obs" in key:
				obs_kwargs[self._clean_key_(key)] = value
			elif "target" in key or "tgt" in key:
				tgt_kwargs[self._clean_key_(key)] = value
		
		self.observation_sampler    = RandomSetSample(**obs_kwargs)
		self.target_sampler         = RandomSetSample(**tgt_kwargs)
		self.target_include_observation 		= target_include_observation

	def __call__(self, sequence: Tuple[List[torch.Tensor],List[torch.Tensor]], _) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
		observation, idxs_o = self.observation_sampler(sequence)
		target     , idxs_t = self.target_sampler(sequence)
		
		if self.target_include_observation:
			idxs_o_to_add = torch.as_tensor(list(set(idxs_o.numpy()) - set(idxs_t.numpy())), dtype=torch.long)
			idxs_t        = torch.cat((idxs_t, idxs_o_to_add), dim=0)
			for i, mod in enumerate(sequence):
					target[i] = torch.cat((target[i], mod[idxs_o_to_add].detach().clone()), dim=0)  

		return observation, target, idxs_o, idxs_t
	
	def _clean_key_(self, key):
		return "_".join(key.split("_")[1:])

class NoSplitObsTgtSampler():
	def __call__(self, sequence: Tuple[List[torch.Tensor],List[torch.Tensor]], _) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
		observation = sequence
		target = [m.detach().clone() for m in sequence]
		idxs_o = torch.arange(sequence[0].shape[0])
		idxs_t = idxs_o.detach().clone()

		return observation, target, idxs_o, idxs_t
	

class RandomSetSample():
	"""
	A sampler that, given the full sequence of (frames, joints) returns to random subsets of them.
	"""
	
	def __init__(self,
	    target_include_observation=False, 
	    obs_min_samples=1, obs_max_samples=1,
	    tgt_min_samples=-1, tgt_max_samples=-1,
	    **kwargs
		):

		self.target_include_observation = target_include_observation
		self.obs_min_samples 	= obs_min_samples
		self.tgt_min_samples 	= tgt_min_samples
		self.obs_max_samples 	= obs_max_samples
		self.tgt_max_samples 	= tgt_max_samples

	def __call__(self, sequence: Tuple[List[torch.Tensor],List[torch.Tensor]], epoch=0) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
		"""Select among the sequece"""

		seq_len = int(sequence[0].shape[0])

		# Select the observation and target sets
		num_observations_ = torch.randint(self.obs_min_samples, self.obs_max_samples+1, (1,)).item()
		num_targets_      = torch.randint(self.tgt_min_samples, self.tgt_max_samples+1, (1,)).item()

		# Select the sequence (randomize the order)
		idxs_ = self._get_idxs_(seq_len, epoch, num_observations_+num_targets_)
		# Select the observation set
		idxs_o = idxs_[:num_observations_]

		# Select the target set
		if self.target_include_observation:
			idxs_t = idxs_[:num_observations_+num_targets_]
		else:
			idxs_t = idxs_[num_observations_:num_observations_+num_targets_]
		
		# For each tensor in the list return a view to only selected indexes
		observation = list(mod_seq[idxs_o].detach().clone() for mod_seq in sequence)
		target      = list(mod_seq[idxs_t].detach().clone() for mod_seq in sequence)
		return observation, target, idxs_o, idxs_t

	def _get_idxs_(self, seq_len, epoch, num_tot):
		return torch.randperm(seq_len)


class RandomSequenceSample(RandomSetSample):
	"""
	A sampler that, given the full sequence of (frames,joints) selects a subsequecne with length 
	`sequence_length` of consecutive items. Of that list, between `obs_min_samples` and `obs_max_samples`
	items are selected as observations and between `tgt_min_samples` and `tgt_max_samples` of
	the rest are selected as targets
	(or the two subsets are returned as target if `target_include_observation==True`).
	
	The idea behind this sampler is to strentghen the temporal coherence of the observations 
	"""
	def __init__(self,
	    target_include_observation=False, sequence_length={0: 0.1}, 
	    obs_min_samples=1, obs_max_samples=1,
	    tgt_min_samples=-1, tgt_max_samples=-1,
	    **kwargs
		):
		super().__init__(target_include_observation, obs_min_samples, obs_max_samples, tgt_min_samples, tgt_max_samples, **kwargs)
		self.sequence_length = self.SequenceLengthScheduler(sequence_length)

	
	def _get_idxs_(self, seq_len, epoch, num_tot):
		
		sl_ = max(self.sequence_length(seq_len, epoch), num_tot)

		# Select a random starting point
		start_idx = torch.randint(0, max(seq_len-sl_,1), (1,))

		# Select the sequence (randomize the order)
		return torch.randperm(sl_)+start_idx


	class SequenceLengthScheduler():
		"""
		A "scheduler that allows the sampler to increase the sequence length with time,
		(notice that this won't change the max num of observations and targets, but simply decrease
		the time coherency of the observations)
		"""

		def __init__(self, milestones: Dict[int, float]):
			"""`milestones` is a dictionary of the form {epoch: fraction_sequence_length}"""

			# sort the milestones by epoch
			self.milestones = {k: v for k, v in sorted(milestones.items(), key=lambda item: item[0])}

		def __call__(self, sequence_length, epoch=0):
			"""Return the sequence length for the given epoch"""
			
			# get the last milestone before the current epoch, knowing the milestones are sorted
			frac = [v for k, v in self.milestones.items() if k <= epoch][-1]

			return int(sequence_length*frac)
		
class FixedExtremaSample():
	"""A sampler that always returns the start frames as observations, with targets immediately after"""
	def __init__(self,
	    target_include_observation=False, 
	    obs_min_samples=1, obs_max_samples=1,
	    tgt_min_samples=-1, tgt_max_samples=-1,
	    type="start", **kwargs
		):
		assert type in ('start', 'end', 'extrema'), "type must be one of 'start', 'end', 'extrema'"
		self.type 				= type

		self.target_include_observation = target_include_observation
		self.obs_min_samples 	= obs_min_samples
		self.tgt_min_samples 	= tgt_min_samples
		self.obs_max_samples 	= obs_max_samples
		self.tgt_max_samples 	= tgt_max_samples

	def __call__(self, sequence: Tuple[List[torch.Tensor],List[torch.Tensor]], epoch=0) -> Tuple[List[torch.Tensor],List[torch.Tensor], torch.Tensor, torch.Tensor]:
		"""Select among the sequece"""

		seq_len = int(sequence[0].shape[0])

		num_obs = torch.randint(self.obs_min_samples, self.obs_max_samples+1, (1,)).item()
		num_tgt = torch.randint(self.tgt_min_samples, self.tgt_max_samples+1, (1,)).item()

		if self.type == "start":
			idxs_o = torch.arange(num_obs)
			idxs_t = torch.arange(num_obs,num_tgt+num_obs)
		elif self.type == 'end':
			idxs_o = torch.arange(-num_obs,0) + seq_len
			idxs_t = torch.arange(-(num_tgt+num_obs),-num_obs) + seq_len
		else:
			idxs_o = torch.arange(num_obs)
			idxs_t = torch.arange(-num_tgt,0) + seq_len


		observation = list(mod_seq[idxs_o].detach().clone() for mod_seq in sequence)
		target      = list(mod_seq[idxs_t].detach().clone() for mod_seq in sequence)

		return observation, target, idxs_o, idxs_t