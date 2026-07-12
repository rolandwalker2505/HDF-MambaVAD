import torch
from torch import nn
from models.ml_memAE_sc_vq_dfe_strategy_a_v3_edited_2 import ML_MemAE_SC_VQ_DFE
from models.VADMamba_edited.model.vadm2 import vadm2


class HFVAD(nn.Module):
    """
    ML-MemAE-SC + CVAE
    """

    def __init__(self, num_hist, num_pred, config, features_root, num_slots, shrink_thres, skip_ops, mem_usage,
                 alpha_fusion, mag_threshold, mag_loss_weight, reduction, dropout_rate, drop_path_rate, attn_drop_rate,
                 finetune=False):
        super(HFVAD, self).__init__()

        self.num_hist = num_hist
        self.num_pred = num_pred
        self.features_root = features_root
        self.num_slots = num_slots
        self.shrink_thres = shrink_thres
        self.skip_ops = skip_ops
        self.mem_usage = mem_usage
        self.finetune = finetune

        self.alpha_fusion = alpha_fusion
        self.mag_threshold = mag_threshold
        self.mag_loss_weight = mag_loss_weight
        self.reduction = reduction
        self.dropout_rate = dropout_rate

        self.x_ch = 3  # num of RGB channels
        self.y_ch = 2  # num of optical flow channels

        self.memAE = ML_MemAE_SC_VQ_DFE(
            num_in_ch=self.y_ch,
            seq_len=1,
            features_root=self.features_root,
            num_slots=self.num_slots,
            shrink_thres=self.shrink_thres,
            mem_usage=self.mem_usage,
            skip_ops=self.skip_ops,
            alpha_fusion=self.alpha_fusion,
            mag_threshold=self.mag_threshold,
            mag_loss_weight=self.mag_loss_weight,
            reduction=self.reduction,
            dropout_rate=self.dropout_rate
        )

        self.vunet = vadm2(t_length=self.num_hist, n_channel=self.x_ch, motion_channel=self.y_ch, num_classes=3,
                           depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 2], num_embeddings=50, attn_drop_rate=attn_drop_rate,
                           drop_path_rate=drop_path_rate)

        # self.vunet = VUnet(config)

        self.mse_loss = nn.MSELoss()

    def forward(self, sample_frame, sample_of, mode="train", return_class=False):
        of_recon = torch.zeros_like(sample_of)
        loss_vq_total = torch.tensor(0.0, device=sample_of.device)
        loss_mag_total = torch.tensor(0.0, device=sample_of.device)
        perplexity_sum = 0.0
        unique_codes_sum = 0
        codebook_size = 512

        # reconstruct flows
        for j in range(self.num_hist):
            memAE_out = self.memAE(sample_of[:, 2 * j:2 * (j + 1), :, :])
            of_recon[:, 2 * j:2 * (j + 1), :, :] = memAE_out["recon"]
            perplexity_sum += memAE_out["perplexity"]
            unique_codes_sum += memAE_out["unique_codes"]
            codebook_size = memAE_out["codebook_size"]

            if self.finetune:
                loss_vq_total += memAE_out["loss_vq"]
                loss_mag_total += memAE_out["loss_mag"]

        perplexity_avg = perplexity_sum / self.num_hist
        unique_codes_avg = unique_codes_sum / self.num_hist  # ← thêm
        codebook_usage_pct = 100.0 * unique_codes_avg / codebook_size  # ← thêm

        if self.finetune:
            loss_vq_total = loss_vq_total / self.num_hist
            loss_mag_total = loss_mag_total / self.num_hist
            loss_recon = self.mse_loss(of_recon, sample_of)

        frame_in = sample_frame[:, :-self.x_ch * self.num_pred, :, :]
        frame_target = sample_frame[:, -self.x_ch * self.num_pred:, :, :]

        input_dict = dict(appearance=frame_in, motion=of_recon)

        if return_class:
            # Get frame_pred + class_logits + z_loss
            frame_pred, class_logits, _ = self.vunet(input_dict, return_class=True)
        else:
            # Standard forward (backward compatible)
            frame_pred, _ = self.vunet(input_dict, return_class=False)
            class_logits = None

        out = dict(frame_pred=frame_pred, frame_target=frame_target,
                   of_recon=of_recon, of_target=sample_of)
        out.update(self.vunet.saved_tensors)

        out.update(dict(
            perplexity=perplexity_avg,
            unique_codes=unique_codes_avg,
            codebook_size=codebook_size,
            codebook_usage_pct=codebook_usage_pct,
        ))

        if class_logits is not None:
            out['class_logits'] = class_logits

        if self.finetune:
            out.update(dict(
                loss_recon=loss_recon,
                loss_vq=loss_vq_total,
                loss_mag=loss_mag_total,
            ))

        return out
