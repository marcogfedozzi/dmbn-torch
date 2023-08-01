__all__ = ["Normalize1D", "GaussNoise1D", "StopMotion", "RemoveRandomModality", 
	   "TimeImageSplitTransform", "TimeAsChannelTransform", 
	   "ConstantContinuousTimeDeltaGenerator", "ConstantDiscreteTimeDeltaGenerator", 
	   "SinusoidTimeDeltaGenerator", "InvertTime"]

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

class RemoveRandomModality(torch.nn.Module):
	"""
	A transformation that selects one of the modalities (at random or with given weights) and
	sets it to white noise.
	"""
	
	def __init__(self, weights=(0.5,0.5)) -> None:
		super().__init__()
		self.weights = torch.as_tensor(weights)

	def forward(self, mm_sequence):
		modality_idx = torch.multinomial(self.weights, 1).item()

		o_ = torch.transpose(mm_sequence[modality_idx], 1, -1)
		m = torch.amin(o_, dim=list(range(o_.ndim-1)), keepdim=True).transpose(-1,1)
		M = torch.amax(o_, dim=list(range(o_.ndim-1)), keepdim=True).transpose(-1,1)

		mm_sequence[modality_idx] = (torch.randn_like(mm_sequence[modality_idx])*(M-m)/5.0 + (m+M)/2.0).clamp(m, M)
		return mm_sequence

class InvertTime(torch.nn.Module):
	"""
	A transformation that inverts the time axis of the input sequence
	(aka inverts the order of the input) with probability p
	"""

	def __init__(self, p=0.5) -> None:
		super().__init__()
		self.p = p
	
	def forward(self, mm_sequence):
		if torch.rand(1).item() < self.p:
			for i in range(len(mm_sequence)):
				mm_sequence[i] = torch.flip(mm_sequence[i], dims=[0])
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
	def __init__(self, time_enc="absolute") -> None:
		super().__init__()
		self.time_enc = time_enc
		if time_enc == "absolute":
			self.time_enc = self.AbsoluteTimeRepresentation()
		elif time_enc == "relative":
			self.time_enc = self.RelativeTimeRepresentation()
		elif time_enc == "dilated":
			self.time_enc = self.DilatedTimeRepresentation()
		elif time_enc == "random_shift":
			self.time_enc = self.RandomShiftTimeRepresentation()
		else:
			raise ValueError(f"Invalid time encoding: {time_enc}")
	
	def reset(self, time_sequence: torch.Tensor, indexes=None):
		self.time_enc.reset(time_sequence, indexes)

	@abc.abstractmethod
	def __call__(self, frame_sequence, time_sequence, indexes=None, max_len=-1) -> Tuple[torch.Tensor, torch.Tensor]:
			"""
			Return a copy of the original sequence of frames, with time added somehow, as well as the time entire sequence
			"""
			pass
	
	def get_transformed_size(self, data_size) -> torch.Size:
		pass

	class _TRBase_(abc.ABC):
		@abc.abstractmethod
		def __call__(self, time_sequence):
			pass
		def reset(self, time_sequence: torch.Tensor = None, indexes=None):
			pass

	class AbsoluteTimeRepresentation(_TRBase_):
		"""Return the time_sequence as is, possibly a portion of a full one going from 0 to 1"""
		def __call__(self, time_sequence):
			return time_sequence
	class RelativeTimeRepresentation(_TRBase_):
		"""Return the time sequnce shifted so that it starts from 0, same pace as original one"""
		def __call__(self, time_sequence):
			return time_sequence-torch.min(time_sequence)
	class DilatedTimeRepresentation(_TRBase_):
		"""Return the time sequnce shifted and dilated so that it starts from 0 and ends at 1, slowed down"""
		def __call__(self, time_sequence):
			m = torch.min(time_sequence)
			M = torch.max(time_sequence)
			return (time_sequence-m)/(M-m)
	class RandomShiftTimeRepresentation(_TRBase_):
		"""Return the sequence with the same pace, but shifted by a random amount"""
		def __init__(self) -> None:
			super().__init__()
			self.shift = 0

		def reset(self, time_sequence: torch.Tensor, indexes=None):
			"""To have the same shift requires both obs and tgt time sequences here"""
			if indexes is not None and len(indexes[0]) > 0:
				time_sequence = torch.cat([time_sequence[i] for i in indexes], dim=0)

			m = torch.min(time_sequence)
			M = torch.max(time_sequence)

			self.shift = torch.rand((1,)).item()*(1-M+m)-m

		def __call__(self, time_sequence):
			return time_sequence + self.shift

class TimeImageSplitTransform(TimeInsertionTransform):
	

	def __call__(self, frame_sequence, time_sequence, indexes=None, max_len=-1):

		frame_sequence = torch.as_tensor(frame_sequence)

		if indexes is not None and len(indexes) >= 0:
			time_sequence = time_sequence[indexes]
		
		time_sequence = self.time_enc(time_sequence) # encode time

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