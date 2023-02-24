__all__ = ["DMBN", "plot_target_generated", "save_joints_target_generated"]

def __dir__():
    return __all__

import torch
import torch.nn as nn
import numpy as np

from typing import Dict, List

import matplotlib.pyplot as plt
import os
plt.ion()

# Model structure:
from dmbn.modules import DMBNOriginalFrameFabricator, DMBNOriginalJointFabricator, DMBNOriginalHiddenFabricator

class DMBN(nn.Module):
    def __init__(self, frame_size, joint_size, embedding_size=128, merged_size=1024, verbose=False, name=""):
        super().__init__()
        # Submodels
        self.name = name
        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.encoders["frame"], self.decoders["frame"] = DMBNOriginalFrameFabricator("frame-submodel", frame_size, embedding_size, merged_size)()
        self.encoders["joint"], self.decoders["joint"] = DMBNOriginalJointFabricator("joint-submodel", joint_size, embedding_size, merged_size)()
        self.verbose = verbose
        
        self.mm_merger, self.hidden                    = DMBNOriginalHiddenFabricator("hidden", hidden_size=embedding_size, output_size=merged_size)()

    def forward(self, mm_input: Dict[str, torch.tensor], input_time_lens, target_times, target_time_lens):
        """
        Expects to have as many input tensors as the networks here present,
        placed in a dict with the same modality name as key. Available names:
        - frame
        - joint

        `input_time_lens` represents the number of instants in time used as observation (true cardinality of each batch)

        `target_times` has to  be a list with the time isntants in which the modalities
        have to be reconstructed.

        `target_time_lens` represents the number of instants in time used for targets (true cardinality of each batch)

        """

        # TODO: think about a handling unimodal information (should simply skip the MM merging part)
        
        ##### UNIMODAL ENCODING #####
        # Encode each modality independently of the others
        hidden_modalities = []
        
        for mod, obs in mm_input.items():
            if self.verbose:
                print(f"ENCODING {mod}")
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
            if self.verbose:
                print(f"DECODING {mod}")
            output_modalities[mod] = model(hidden_target_repr, target_time_lens)

        return output_modalities

def  plot_target_generated(generated_frames, target_frames, times, title_prefix="test", savepath=None):
    """
    One figure for each batch, one column for each queried time, row0 -> target, row1 -> generated
    """

    target_frames = target_frames[:generated_frames.shape[0]]
    assert generated_frames.shape[-2:] == target_frames.shape[-2:], f"Generated and Target images should have the sime size\nGot {generated_frames.shape[-2:]} {target_frames.shape[-2:]}"

    n_rows = 2
    n_cols = target_frames.shape[1]

    def plot_frames(axs, frames, time, frame_name=""):
        for ax, frame, t in zip(axs, frames, time):
            frame = frame[:3].to(device="cpu").permute((1,2,0))
            ax.set_title(f"{frame_name}_{t.item():.2f}")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.imshow(frame)

    for b, (target_frame_seq, generated_frame_seq, time_seq) in enumerate(zip(target_frames, generated_frames, times)):

        fig, axes = plt.subplots(n_rows, n_cols)
        fig.suptitle(f"{title_prefix} - batch {b}")
        axes = np.asarray(axes).reshape((n_rows, n_cols))
        for axs, frames, frame_name in zip(axes, (target_frame_seq, generated_frame_seq), ("Target", "Generated")):
            plot_frames(axs, frames, time_seq, frame_name)

        if savepath:
            os.makedirs(os.path.join(savepath,title_prefix), exist_ok=True)
            fig.savefig(os.path.join(savepath,title_prefix,str(b)))
            plt.close('all')

    #plt.show(block=True) # <- not needed as we set interactive mode

def save_joints_target_generated(generated_joints, target_joints, times, savepath, dirname="tmp"):
    import csv

    target_joints = target_joints[:generated_joints.shape[0]]
    target_joints = target_joints[:,:,:7]
    generated_joints = generated_joints[:,:,:7]
    mat = torch.cat((times.unsqueeze(2), target_joints, generated_joints), dim=2).cpu().numpy()

    header = ["time", *[f"tgt_j_{i}" for i in range(7)], *[f"gen_j_{i}" for i in range(7)]]

    target_joints = target_joints[:generated_joints.shape[0]]
    assert generated_joints.shape[-2:] == target_joints.shape[-2:], f"Generated and Target images should have the sime size\nGot {generated_joints.shape[-2:]} {target_joints.shape[-2:]}"
    with open(os.path.join(savepath, dirname, "joints.csv"), 'w') as f:
        wrtr = csv.writer(f)
        wrtr.writerow(header)
        for b, jnt_seq in enumerate(mat):
            wrtr.writerows(jnt_seq)

    
def main():
    import os
    from torchviz import make_dot
    from dmbn.dataset import get_original_dataloaders, obs_tgt_dict_to
    from dmbn.modules import DMBNLoss

    torch.set_default_dtype(torch.float32)
    torch.set_default_tensor_type(torch.FloatTensor)

    torch.manual_seed(42) # reproducibility

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    frame_size = torch.Size((4, 128, 128))
    joint_size = torch.Size((8,))

    # not setting device, as memory-pinned cpu dataset is pushed to gpu instead of loading it already in gpu
    train_dl, _ = get_original_dataloaders(mod_names=("frame", "joint"), device=device, batch_size=1)

    model = DMBN(frame_size, joint_size).to(device, dtype=torch.float32)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    # criterion = torch.nn.GaussianNLLLoss(reduction="mean")
    criterion = DMBNLoss()

    # print("############### MODEL PARAMETERS ###############")
    # print(list(model.named_parameters()))
    # for param_group in list(model.parameters()):
    #     print(param_group.size())
    # print("############### //////////////// ###############")


    observation, target, train_labels, observation_lens, target_lens = next(iter(train_dl))
    #observation = {k: v.to(device) for k, v in observation.items()}
    #target = {k: v.to(device) for k, v in target.items()}

    observation, target = obs_tgt_dict_to(observation, target, device)
    print(target["frame"].shape)
    #query_times = target["frame"][:,:,-1,0,0].squeeze()
    query_times = train_dl.dataset.get_time_instants(target).to(dtype=torch.float32, device=device)


    print(query_times)

    print(observation["frame"].type())
    print(observation["frame"].shape)
    print(observation["joint"].type())
    print(observation["joint"].shape)
    
    print("##############################")
    model.train()
    with torch.autograd.profiler.profile() as prof:
        with torch.autograd.detect_anomaly():

            y_hat = model(observation, observation_lens, query_times, target_lens)
            
            os.makedirs("graph_renders", exist_ok=True)
            make_dot(y_hat["frame"], params=dict(list(model.named_parameters()))).render("graph_renders/frame_torchviz", format="png")
            make_dot(y_hat["joint"], params=dict(list(model.named_parameters()))).render("graph_renders/joint_torchviz", format="png")

            print(y_hat["frame"].shape)
            print(y_hat["joint"].shape)
            ####
            
            optimizer.zero_grad()
            loss = criterion(y_hat, target)

            print(f"Loss: {loss} [{loss.shape}]")
            make_dot(loss, params=dict(list(model.named_parameters()))).render("graph_renders/loss", format="png")

            loss.backward()
            optimizer.step()

    print(prof.key_averages().table(sort_by="self_cpu_time_total"))

    ####
    plot_target_generated(y_hat["frame"].detach().clone(), target["frame"].detach().clone(), query_times.detach().clone())

    print(f"[DEBUG] mean value in frames: " + \
            f"TGT[{target['frame'].detach().clone().mean().item():.2f}] vs " + \
            f"GEN[{y_hat['frame'].detach().clone().mean().item():.2f}]"
        )
    print(f"[DEBUG] difference in joints {torch.dist(target['joint'].detach().clone()[:,:,:7], y_hat['joint'].detach().clone()[:,:,:7], p=1):.2f}")


    input("Press a key to exit: ")

    ### Observation and Target distribution ###
    # print("Checking the data distributions")
    # obs = torch.flatten(observation['frame'].detach().clone()[:,:,:3].permute(0,1,3,4,2), 0, 3)
    # tgt = torch.flatten(target['frame'].detach().clone()[:,:,:3].permute(0,1,3,4,2), 0, 3)
    # print(f"Observation [{obs.mean(dim=0)} {obs.std(dim=0)}]")
    # print(f"Target [{tgt.mean(dim=0)} {tgt.std(dim=0)}]")

    # print("################# FRAME #################")
    # print(y_hat["frame"][0].detach())
    # print(target["frame"][0].detach())
    # print("################# FRAME #################")
 
    # print("################# JOINT #################")
    # print(y_hat["joint"][0].detach())
    # print(target["joint"][0].detach())
    # print("################# JOINT #################")





if __name__=="__main__":
    main()