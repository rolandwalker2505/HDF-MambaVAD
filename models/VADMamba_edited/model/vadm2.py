from torch import nn
from .VQMaUnet import VQMaU

class vadm2(nn.Module):
    def __init__(self, t_length=3, n_channel=3, motion_channel=2, num_classes=3,
                 depths=[1, 1, 1, 1], depths_decoder=[1, 1, 1, 1], num_embeddings=50,
                 drop_path_rate=0.2, recon=False, attn_drop_rate=0.0):
        super(vadm2, self).__init__()
        if len(depths) == 4:
            dim_en = [64, 128, 256, 512]
            dim_de = [512, 256, 128, 64]
        elif len(depths) == 3:
            dim_en = [64, 128, 256]
            dim_de = [256, 128, 64]
        elif len(depths) == 2:
            dim_en = [64, 128]
            dim_de = [128, 64]

        frame_in_dim = t_length * n_channel
        flow_in_dim = t_length * motion_channel

        self.model = VQMaU.VQMaUet(frame_channels=frame_in_dim, flow_channels=flow_in_dim, num_classes=num_classes, depths=depths,
            depths_decoder=depths_decoder, drop_path_rate=drop_path_rate, dims=dim_en, dims_decoder=dim_de, attn_drop_rate=attn_drop_rate,
                                   num_embeddings=num_embeddings, recon=recon)

        self.saved_tensors = {}

    # def forward(self, fx):
    #     out, z_loss = self.model(fx)
    #     self.saved_tensors = {
    #         'vq_loss': z_loss,
    #     }
    #
    #     return out

    def forward(self, fx, return_class=False):
        if return_class:
            # Get class_logits from model
            out, class_logits, z_loss = self.model(fx, return_class=True)
            self.saved_tensors = {
                'vq_loss': z_loss,
                'class_logits': class_logits  # NEW: Save class_logits
            }
            return out, class_logits, z_loss
        else:
            # Keep backward compatibility
            out, z_loss = self.model(fx, return_class=False)
            self.saved_tensors = {
                'vq_loss': z_loss,
            }
            return out, z_loss



