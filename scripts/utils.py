import torch
from omegaconf import OmegaConf, DictConfig, open_dict
import os
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from scripts.config import InstanceConfig, MultimodalWeightSampler, VariationalSubnet, ImageSubnet, PPCSubnet

def get_version_from_load_name(name: str = 'last'):
	try:
		return name.split('-v')[1]
	except IndexError:
		return '0'
	
def fix_old_models(checkpoint, args):
	CP = torch.load(checkpoint, map_location=lambda storage, loc: storage)

	hyperparams:DictConfig = CP["hyper_parameters"]
	kwargs = {}

	if "model_kwargs" in hyperparams:
		if 'variational_kwargs' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['variational_subnet'] = VariationalSubnet(**hyperparams['model_kwargs']['variational_kwargs'])
				hyperparams['model_kwargs']['variational_subnet']['_target_']  = 'config.VariationalSubnet'

				tmp = hyperparams['model_kwargs']['variational_subnet']['capacity']
				if tmp is None or tmp<0:
					hyperparams['model_kwargs']['variational_subnet']['capacity'] = 0

		if not 'embedding_size' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['embedding_size'] = 128

		if not 'mmw_sampler' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['mmw_sampler'] = MultimodalWeightSampler()
		
		if not 'image_subnet' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['image_subnet'] = ImageSubnet()
		if not 'ppc_subnet' in hyperparams['model_kwargs']:
			with open_dict(hyperparams['model_kwargs']):
				hyperparams['model_kwargs']['ppc_subnet'] = PPCSubnet()


		args = DictConfig({'model': hyperparams['model_kwargs'], 'train': hyperparams['train_kwargs'], 'dataset':args.dataset,
			'modalities': hyperparams['model_kwargs']['modality_names']})


	state_dict = CP['state_dict']

	for k in list(state_dict.keys()):
		# check if k begins with 'model.'
		if k[:6] == 'model.':
			state_dict[k[6:]] = state_dict.pop(k)
	
	if 'training_variational_model.projector.0.bias' in state_dict:
		beta = hyperparams['model_kwargs']['variational_subnet']['beta'] if 'model_kwargs' in hyperparams else hyperparams['args'].model.variational_subnet.beta
		beta = torch.as_tensor([]) if beta is None else torch.as_tensor(beta)
		state_dict['variational_net.beta'] = beta


		capacity  = hyperparams['model_kwargs']['variational_subnet']['capacity'] if 'model_kwargs' in hyperparams else hyperparams['args'].model.variational_subnet.capacity
		state_dict['variational_net.capacity'] = torch.as_tensor(capacity)

		state_dict['variational_net.projector.0.bias'] = state_dict.pop('training_variational_model.projector.0.bias')
		state_dict['variational_net.projector.0.weight'] = state_dict.pop('training_variational_model.projector.0.weight')

		state_dict.pop('validation_variational_model.projector.0.bias')
		state_dict.pop('validation_variational_model.projector.0.weight')

		state_dict['variational_net.model.posterior.projector.0.bias'] = state_dict['variational_net.projector.0.bias']
		state_dict['variational_net.model.posterior.projector.0.weight'] = state_dict['variational_net.projector.0.weight']
		state_dict['variational_net.model.prior.projector.0.bias'] = state_dict['variational_net.projector.0.bias']
		state_dict['variational_net.model.prior.projector.0.weight'] = state_dict['variational_net.projector.0.weight']
	
	if 'mmw_sampler.alpha' in state_dict:
		if state_dict['mmw_sampler.alpha'].dim() == 1:	state_dict['mmw_sampler.alpha'].unsqueeze_(1)



	return args, state_dict