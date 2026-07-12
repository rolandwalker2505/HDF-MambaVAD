from .vmamba_conaskip_pseudo_anomaly_classifier_lite_resnet_iaff import VSSM
from torch import nn

class VQMaUet(nn.Module):
    def __init__(self, 
                 frame_channels=3, flow_channels=2, num_classes=1,
                 depths=[1, 1, 1, 1], depths_decoder=[1, 1, 1, 1], drop_path_rate=0.2,
                 dims=None, dims_decoder=None, num_embeddings=50, recon=False, attn_drop_rate=0.0):
        super().__init__()
        self.vqmau = VSSM(in_chans=frame_channels, flow_chans=flow_channels, num_classes=num_classes, depths=depths,
                           depths_decoder=depths_decoder, drop_path_rate=drop_path_rate, attn_drop_rate=attn_drop_rate,
                            dims=dims, dims_decoder=dims_decoder, num_embeddings=num_embeddings, recon=recon)
    
    # def forward(self, x):
    #     logits, z_loss = self.vqmau(x)
    #     return logits, z_loss

    def forward(self, x, return_class=False):
        if return_class:
            # Return 3 outputs when classification enabled
            logits, class_logits, z_loss = self.vqmau(x, return_class=True)
            return logits, class_logits, z_loss
        else:
            # Keep backward compatibility
            logits, z_loss = self.vqmau(x, return_class=False)
            return logits, z_loss

