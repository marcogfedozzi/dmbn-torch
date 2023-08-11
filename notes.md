# Keeping track of what worked and what didn't

❌ **FFN:** the joint output analyzed with sequence_geration results jittery 

- [dmbn-attn-cir-ffn-resnet18-1_d](results/BAD/dmbn-attn-cir-ffn-resnet18-1_d)
- [dmbn-attn-cir-ffn-resnet18-10_d](results/BAD/dmbn-attn-cir-ffn-resnet18-10_d)
- [dmbn-attn-cir-ffn-resnet18-100_d](results/BAD/dmbn-attn-cir-ffn-resnet18-100_d)

❌ **Pretrain+Retrain:** does not seem to yield better results than keeping the AE frozen or training everything together 

- [dmbn-cir-ptrrtr_sub_d](results/BAD/dmbn-cir-ptrrtr_sub_d)

❌ **AE with l1 pretraining:** not generating the variance appears to make the representation learned by the AE uninformative for later finetuning

- [dmbn-cir-vm-lp-it-ptr-v2_d](results/BAD/dmbn-cir-vm-lp-it-ptr-v2_d)
- [dmbn-cir-vm-lp-it-ptr-v3](results/DIVERGED/dmbn-cir-vm-lp-it-ptr-v3)

❌ **Decreasing MMWS:** with attention net caused blurry reconstruction

- dmbn-attn-hn-mmws-a1000-0.0001-inc_d

❌ **AttnCNP with pretrained AE:** either diverges drastically or the variance loses significance

- dmbn-attn-hn-ptr-v1_d
- dmbn-attn-hn-ptr-v2_d

✅ **Full attentive net:** Reconstructions are somewhat blurry, but manages to aptly track joints even when [time freezes](notebook/model_exploration/dmbn-attn-vitb16-ppct-blur_d/dmbn-attn-vitb16-ppct-blur_d_frozen-40_ppc.png)

- [dmbn-attn-vitb16-ppct-blur_d](results/dmbn-attn-vitb16-ppct-blur_d)

❔ **Attention + Variational:** the results fund are blurry and with high percptual-loss noise, but not bad

- [mbn-attn-vmdp-pploss_d](results/dmbn-attn-vmdp-pploss_d)
- [mbn-attn-vmsh-pploss_d](results/dmbn-attn-vmsh-pploss_d)

❌ **Incremental learning with attention:** Extremely blurry

- [dmbn-ci-attn-incr-uni_d](results/dmbn-ci-attn-incr-uni_d)
- [dmbn-ci-attn-vmdeep-incr_d](results/dmbn-ci-attn-vmdeep-incr_d)
- [dmbn-ci-attn-vmdeep-vanill-incr_d](results/dmbn-ci-attn-vmdeep-vanilla-incr_d)

❌ **Invtime without pretraining or attention:** images are extremely blurry

- [dmbn-cir-mmws-a1-invtime](results/BAD/dmbn-cir-mmws-a1-invtime)

❔ **Shrinking/ Growing MMWS alpha:** Blurry images, but better fit joint trajectories when frozen

- [dmbn-cir-mmws-a1000-0.001-inc_d](results/dmbn-cir-mmws-a1000-0.001-inc_d)
- [dmbn-cir-mmws-a1000-0.0001-inc_d](results/dmbn-cir-mmws-a1000-0.001-inc_d)
- [dmbn-cir-mmws-a1000-0.0001-inc-resnet18_d](results/dmbn-cir-mmws-a1000-0.0001-inc-resnet18_d)

❌ **Learned Prior without pretrained AE:** extremely blurry

- [dmbn-cir-vm-lp-invtime_d](results/BAD/dmbn-cir-vm-lp-invtime_d)

# TODOs

    - pretrained AE with variance + deep variational model
    - pretrained AE with variance + attn hn ul + discrete time encoding
    - pretrained AE with variance + attn hn ul + FFN time encoding

