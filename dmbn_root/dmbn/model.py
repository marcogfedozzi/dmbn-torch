__all__ = ["DMBN", "plot_observed_target_generated", "save_joints_target_generated"]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import numpy as np
import csv

from typing import Dict, List, Union

import matplotlib.pyplot as plt
import os
from functools import partial
plt.ion()

# Model structure:
from dmbn.modules import DMBNOriginalFrameFabricator, DMBNOriginalJointFabricator, DMBNOriginalHiddenFabricator


class DMBN(nn.Module):
    def __init__(self,
                 frame_size, joint_size,
                 embedding_size=128, merged_size=1024,
                 verbose=False, name="",
                 model_size="large", split_heads=False, 
                 warmup=0):
        super().__init__()
        # Submodels
        self.name = name
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.encoders["frame"], self.decoders["frame"] = DMBNOriginalFrameFabricator("frame-submodel", frame_size, embedding_size, merged_size, size=model_size, split_heads=split_heads)()
        self.encoders["joint"], self.decoders["joint"] = DMBNOriginalJointFabricator("joint-submodel", joint_size, embedding_size, merged_size, size=model_size, split_heads=split_heads)()
        self.verbose = verbose
        self.counter = 0
        self.warmup  = warmup

        self.mm_merger, self.hidden                    = DMBNOriginalHiddenFabricator("hidden", hidden_size=embedding_size, output_size=merged_size)()
        self.variance_layers = []

        if split_heads:
            self.discover_variance_layers()
            self._init_variance_wb_()
        
        self.freeze_variance_layers     = partial(self._fuf_variance_layers_, False)
        self.unfreeze_variance_layers   = partial(self._fuf_variance_layers_, True)
        self.frozen = False
        if not self.hot: self.freeze_variance_layers()

    def forward(self, mm_input: Dict[str, torch.tensor], input_time_lens, target_times, target_time_lens):
        """
        Expects to have as many input tensors as the networks here present,
        placed in a dict with the same modality name as key. Available names:
        - frame
        - joint

        `input_time_lens` represents the number of instants in time used as observation (true cardinality of each batch)

        `target_times` has to  be a list with the time instants in which the modalities
        have to be reconstructed.

        `target_time_lens` represents the number of instants in time used for targets (true cardinality of each batch)

        """

        ##### UNIMODAL ENCODING #####
        # Encode each modality independently of the others
        hidden_modalities = []
        
        for mod, obs in mm_input.items():
            hidden_modalities.append(self.encoders[mod](obs, input_time_lens))

        ##### UNI to MULTI MODAL #####
        # From multiple unimodal repr to a single multimodal repr
        hidden_mm_repr = self.mm_merger(hidden_modalities)

        # Notice how the hidden representations of each individual modality is
        # computed only once, despite multiple target points
        # the decoding however is computed once for each target time, as the
        # queried time instant is necessary to decode the hidden representation

        ##### TARGET TIMES INSERTION #####
        # Add the information regarding the target times to the multimodal representation
        hidden_target_repr = self.hidden(hidden_mm_repr, target_time_lens, target_times)

        ##### TARGET DECODING #####
        # Decode targets for each time instant queried in each batch
        output_modalities = {}
        for mod, model in self.decoders.items():
            output_modalities[mod] = model(hidden_target_repr, target_time_lens)

        return output_modalities
    
    def _init_variance_wb_(self):
        """Initialize parameters of variance layers"""
        op_weight   = lambda t :  t.data.normal_(mean=0.0, std=0.1)
        op_bias     = lambda t :  t.data.zero_().add_(1.0)
        self._apply_to_variance_layers_(op_weight, op_bias)

    def _fuf_variance_layers_(self, unfreeze: bool):
        """Freeze parameters of variance layers"""
        op_weight   = lambda t :  t.requires_grad_(unfreeze)
        op_bias     = lambda t :  t.requires_grad_(unfreeze)
        self._apply_to_variance_layers_(op_weight, op_bias)
        self.frozen = not unfreeze
        
        if self.verbose:
            print(f"{'un' if unfreeze else ''}freezing variance layers")
    
    def _gradprint_variance_layers_(self):
        """Print layer's grads"""
        op_   = lambda t: print(t.grad)
        self._apply_to_variance_layers_(op_, op_)

    def _gradnone_variance_layers_(self):
        """Grads to None"""
        op_   = lambda t: setattr(t, "grad", None)
        self._apply_to_variance_layers_(op_, op_)

    def _apply_to_variance_layers_(self, op_weight, op_bias):
        """Apply operations only on variance layers"""
        for m in self.variance_layers:
            op_weight(m.weight)
            if m.bias is not None:
                op_bias(m.bias)

    def discover_variance_layers(self):
        """Self-discovery of variance layers"""
        def _iv_(m: nn.Module):
            def _v_(module: nn.Module):
                if  not isinstance(module, nn.Module) or \
                    not hasattr(module, "weight"): return
                    
                self.variance_layers.append(module)
            
            for name, module in filter(lambda nm: "psvar" in nm[0], m.named_children()):
                module.apply(_v_)
        
        self.apply(_iv_)
    
    @property
    def hot(self):
        return self.counter >= self.warmup

    def warm(self):
        """Increase counter and unfreeze variance layers if warmed up"""
        self.counter += 1
        if self.hot and self.frozen:
            self.unfreeze_variance_layers()
    
    def set_grad(self):
        """
        Set variance grad to None explicitly
        
        Might be needed for Adam optimizer to correctly handle
        freezing/defreezing layers, given its stateful nature.

        NOTE: Must be called after loss.backward() but before optim.step()
        """

        if self.hot: return
        
        self._gradnone_variance_layers_()
    
    def get_extra_state(self):
        # state =  super().get_extra_state()
        state = {"counter": self.counter, "warmup": self.warmup}
        return state
    
    def set_extra_state(self, state):
        self.counter    = state.get("counter", 0)
        self.warmup     = state.get("warmup", 0)
        # freeze if needed, after properly initializing
        # the counter 
        if not self.hot:    self.freeze_variance_layers()
        else:               self.unfreeze_variance_layers()



def  plot_observed_target_generated(observed_frames, generated_frames, target_frames, times, title_prefix="test", savepath=None):
    """
    One figure for each batch, one column for each queried time, row0 -> target, row1 -> generated
    """

    target_frames = target_frames[:generated_frames.shape[0]]
    assert generated_frames.shape[-2:] == target_frames.shape[-2:], f"Generated and Target images should have the sime size\nGot {generated_frames.shape[-2:]} {target_frames.shape[-2:]}"

    n_rows = 4
    n_cols = target_frames.shape[1]
    def _normalize_(t: torch.Tensor):
        t_ = t[:, :3].reshape([t.shape[0], 3,-1]).detach().cpu()
        t_ -= t_.min(dim=2, keepdim=True)[0]
        t_ /= t_.max(dim=2, keepdim=True)[0]
        return t_.reshape(t.shape)

    def plot_frames(axs, frames, time, frame_name=""):
        for ax, frame, t in zip(axs, frames, time):
            frame = frame[:3].to(device="cpu").permute((1,2,0))
            ax.set_title(f"{frame_name}_{t.item():.2f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.imshow(frame)
        for i in range(len(frames), len(axs)):
            axs[i].remove()

    for b, (observed_frame_seq, target_frame_seq, generated_frame_seq, time_seq) in enumerate(zip(observed_frames, target_frames, generated_frames, times)):

        fig, axes = plt.subplots(n_rows, n_cols)
        fig.suptitle(f"{title_prefix} - batch {b}")
        axes = np.asarray(axes).reshape((n_rows, n_cols))
        generated_var_seq = torch.nn.functional.normalize(torch.exp(generated_frame_seq[:,3:]), p=0, dim=1)
        for axs, frames, frame_name in zip(axes, (observed_frame_seq, target_frame_seq, generated_frame_seq, generated_var_seq), ("O", "T", "G_m", "G_v")):
            if frame_name=="O":
                t_ = frames[:,-1].view((frames.shape[0], -1))[:,0] 
            else:
                t_ = time_seq
                
            if frame_name=='G_v':
                frames = _normalize_(frames)
            plot_frames(axs, frames, t_, frame_name)

        if savepath:
            os.makedirs(os.path.join(savepath,title_prefix), exist_ok=True)
            fig.savefig(os.path.join(savepath,title_prefix,str(b)))
            plt.close('all')

    #plt.show(block=True) # <- not needed as we set interactive mode

def save_joints_target_generated(generated_joints, target_joints, times, savepath, dirname="tmp"):

    target_joints = target_joints[:generated_joints.shape[0]]
    n_chan = int(generated_joints.shape[-1]//2)
    target_joints = target_joints[:,:,:n_chan]
    generated_joints = generated_joints[:,:,:n_chan]
    var_generated_joints = torch.exp(generated_joints[:,:,n_chan:])
    mat = torch.cat((times.unsqueeze(2), target_joints, generated_joints, var_generated_joints), dim=2).cpu().numpy()

    header = ["time", 
              *[f"tgt_j_{i}"        for i in range(n_chan)], 
              *[f"gen_j_{i}"        for i in range(n_chan)], 
              *[f"var_gen_j_{i}"    for i in range(n_chan)]]

    assert generated_joints.shape[-2:] == target_joints.shape[-2:], f"Generated and Target images should have the sime size\nGot {generated_joints.shape[-2:]} {target_joints.shape[-2:]}"
    with open(os.path.join(savepath, dirname, "joints.csv"), 'w') as f:
        wrtr = csv.writer(f)
        wrtr.writerow(header)
        for jnt_seq in mat:
            wrtr.writerows(jnt_seq)

    
def main():
    import os
    from torchviz import make_dot
    from dmbn.dataset.dataset import get_dataloaders, obs_tgt_dict_to
    from dmbn.modules import DMBNLoss
    from dmbn.dataset.configs import DatasetParams
    from contextlib import nullcontext
    from functools import partial

    PROFILE_        = False
    PRINT_MODEL_    = False
    EPOCHS = 100

    torch.set_default_dtype(torch.float32)
    torch.set_default_tensor_type(torch.FloatTensor)

    torch.manual_seed(42) # reproducibility

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from torch.profiler import profile, record_function, ProfilerActivity

    print(device)

    # not setting device, as memory-pinned cpu dataset is pushed to gpu instead of loading it already in gpu
    dp = DatasetParams()

    train_dl, _, _, (frame_size, joint_size) = get_dataloaders(
        *dp("DMBN", "DEFAULT"),
            mod_names=("frame", "joint"), 
            num_workers=4, data_rel='.')

    model = DMBN(
        frame_size, joint_size, 
        name='dmbn', 
        merged_size=1024, 
        model_size="large",
        verbose=True, 
        split_heads=True, 
        warmup=50).to(device, dtype=torch.float32)
    
    if PRINT_MODEL_:
        print("############################")
        print("Model Structure:")
        print("Encoding")
        print(model.encoders["frame"])
        print(model.encoders["joint"])
        print("MM-Merger")
        print(model.mm_merger)
        print("Decoding")
        print(model.decoders["frame"])
        print(model.decoders["joint"])
        print("############################")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2)
    #optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)


    criterion = DMBNLoss(criterion_type="gnlll", weights={'frame': 10, 'joint':1.0})
    

    # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
    # print(prof.key_averages(group_by_input_shape=True).table(sort_by="self_cpu_time_total", row_limit=10))
    
    # Run one Epoch
    os.makedirs('log', exist_ok=True)

    cntxt = nullcontext
    if PROFILE_:
        cntxt = partial(
            torch.profiler.profile,
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(f'./log/{model.name}'),
            record_shapes=True,
            profile_memory=True,
            with_stack=True
        )

    with cntxt() as prof:
        for epoch in range(EPOCHS):
            for observation, target, train_labels, observation_lens, target_lens in train_dl:

                observation, target = obs_tgt_dict_to(observation, target, device)
                query_times = train_dl.dataset.get_time_instants(target).to(dtype=torch.float32, device=device)

                model.train()

                y_hat = model(observation, observation_lens, query_times, target_lens)

                optimizer.zero_grad(set_to_none=True)
                loss = criterion(y_hat, target, target_lens)
                loss.backward()
                model.set_grad() # actually not needed, probably only useful if re-freeze
                optimizer.step()

                try:
                    prof.step()
                except AttributeError:  pass

            print(f"##### EPOCH {epoch} #####")
            # for k, v in filter(lambda kv: kv[0] == "joint", y_hat.items()):
            #     #print(f"y_hat {k} mean  grads: {v[:,:frame_size[0]//2].grad}")
            #     #print(f"y_hat {k} mean  grads: {v[:,:frame_size[0]//2].grad}")
            #     print(f"Shape {v.shape}")
            #     n_c = int(v.shape[2])//2
            #     print(f"y_hat {k} mean grads: {v.grad[0,0,:n_c]}")
            #     print(f"y_hat {k} var grads: {v.grad[0,0,n_c:]}")
            #     # print(f"Values: {v[0,0]}")
            # print(f"Loss: {loss.detach()}")
            try:
                criterion.step()
            except AttributeError:  pass

            model.warm()

            if epoch%20 == 0 or (epoch >= EPOCHS//2 -1 and epoch <= EPOCHS/2 +1):
                plot_observed_target_generated(
                    observation["frame"].detach().clone(), 
                    y_hat["frame"].detach().clone(), 
                    target["frame"].detach().clone(), 
                    query_times.detach().clone(), 
                    title_prefix=str(epoch))
    
    print(query_times)
    
    print(observation["frame"].type())
    print(observation["frame"].shape)
    print(observation["joint"].type())
    print(observation["joint"].shape)

    plot_observed_target_generated(
        observation["frame"].detach().clone(), 
        y_hat["frame"].detach().clone(), 
        target["frame"].detach().clone(), 
        query_times.detach().clone(), 
        title_prefix=str(epoch))
    
    print("##############################")
        
    os.makedirs("graph_renders", exist_ok=True)
    make_dot(y_hat["frame"], params=dict(list(model.named_parameters()))).render("graph_renders/frame_torchviz", format="png")
    make_dot(y_hat["joint"], params=dict(list(model.named_parameters()))).render("graph_renders/joint_torchviz", format="png")

    print(y_hat["frame"].shape)
    print(y_hat["joint"].shape)
    ####
    
    

    print(f"Loss: {loss} [{loss.shape}]")
    make_dot(loss, params=dict(list(model.named_parameters()))).render("graph_renders/loss", format="png")

    ####

    print(f"[DEBUG] mean value in frames: " + \
            f"TGT[{target['frame'].detach().clone().mean().item():.2f}] vs " + \
            f"GEN[{y_hat['frame'][:,:,:3].detach().clone().mean().item():.2f}]"
        )

    n_c = int(y_hat["joint"].shape[2])//2

    print(f"[DEBUG] difference in joints {torch.dist(target['joint'].detach().clone()[:,:,:n_c], y_hat['joint'].detach().clone()[:,:,:n_c], p=1):.2f}")

    input("Press a key to exit: ")


if __name__=="__main__":
    main()