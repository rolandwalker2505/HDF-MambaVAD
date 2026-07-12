import torch.nn as nn
import yaml
import shutil
from tqdm import tqdm
import os
import torch
from torch.utils.data import DataLoader
from torch import optim
from tensorboardX import SummaryWriter

from datasets.dataset import img_batch_tensor2numpy, Chunked_sample_dataset

from models.ml_memAE_sc_vq_dfe_strategy_a_v3_edited_2 import ML_MemAE_SC_VQ_DFE


from utils.initialization_utils import weights_init_kaiming
from utils.model_utils import loader, saver, only_model_saver
from utils.vis_utils import visualize_sequences
from logger import create_logger
import ml_memAE_sc_eval_edited


def train(config, training_chunked_samples_dir, testing_chunked_samples_file):
    paths = dict(log_dir="%s/%s" % (config["log_root"], config["exp_name"]),
                 ckpt_dir="%s/%s" % (config["ckpt_root"], config["exp_name"]))
    if not os.path.exists(paths["ckpt_dir"]):
        os.makedirs(paths["ckpt_dir"])
    if not os.path.exists(paths["log_dir"]):
        os.makedirs(paths["log_dir"])

    batch_size = config["batchsize"]
    epochs = config["num_epochs"]
    num_workers = config["num_workers"]
    device = config["device"]
    lambda_vq = config["lambda_vq"]

    logger = create_logger(output_dir=paths["log_dir"], name=f"{config['exp_name']}_train_logger")
    logger.info(f"Full config: {config}")

    training_chunk_samples_files = sorted(os.listdir(training_chunked_samples_dir))

    mse_loss = nn.MSELoss().to(device)

    model = ML_MemAE_SC_VQ_DFE(
        num_in_ch=config["model_paras"]["motion_channels"],
        seq_len=config["model_paras"]["num_flows"],
        features_root=config["model_paras"]["feature_root"],
        num_slots=config["model_paras"]["num_slots"],
        shrink_thres=config["model_paras"]["shrink_thres"],
        mem_usage=config["model_paras"]["mem_usage"],
        skip_ops=config["model_paras"]["skip_ops"],
        alpha_fusion=config["model_paras"]["alpha_fusion"],
        mag_threshold=config["model_paras"]["mag_threshold"],
        mag_loss_weight=config["model_paras"]["mag_loss_weight"],
        reduction=config["model_paras"]["reduction"],
        dropout_rate=config["model_paras"]["dropout_rate"]
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params / 1e6:.2f}M")

    optimizer = optim.Adam(model.parameters(), lr=config["lr"], eps=1e-7, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50], gamma=0.8)

    step = 0
    epoch_last = 0

    if not config["pretrained"]:
        model.apply(weights_init_kaiming)
    else:
        assert (config["pretrained"] is not None)
        model_state_dict, optimizer_state_dict, step = loader(config["pretrained"])
        model.load_state_dict(model_state_dict)
        optimizer.load_state_dict(optimizer_state_dict)

        epoch_last = int(config["pretrained"].split('-')[-1])
        print('pretrained models loaded!', epoch_last)

    writer = SummaryWriter(paths["log_dir"])
    # copy config file
    shutil.copyfile("./cfgs/ml_memAE_sc_cfg.yaml",
                    os.path.join(config["log_root"], config["exp_name"], "ml_memAE_sc_cfg.yaml"))

    # Training
    best_auc = -1
    for epoch in range(epoch_last, epochs + epoch_last):

        epoch_perplexity_sum = 0.0
        epoch_steps = 0

        for chunk_file_idx, chunk_file in enumerate(training_chunk_samples_files):
            dataset = Chunked_sample_dataset(os.path.join(training_chunked_samples_dir, chunk_file), last_flow=True)
            dataloader = DataLoader(dataset=dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
            for idx, train_data in tqdm(enumerate(dataloader),
                                        desc="Training Epoch %d, Chunk File %d" % (epoch + 1, chunk_file_idx),
                                        total=len(dataloader)):
                model.train()

                _, sample_ofs, _, _, _ = train_data
                sample_ofs = sample_ofs.to(device)

                out = model(sample_ofs)

                loss_recon = mse_loss(out["recon"], sample_ofs)

                # VQ loss addition
                loss_vq = out["loss_vq"]

                loss_mag = out["loss_mag"]


                loss_all = config["lam_recon"] * loss_recon + lambda_vq * loss_vq + config["model_paras"]["mag_loss_weight"] * loss_mag


                optimizer.zero_grad()
                loss_all.backward()
                optimizer.step()

                epoch_perplexity_sum += out['perplexity']
                epoch_steps += 1

                if step % config["logevery"] == config["logevery"] - 1:
                    print("[Step: {}/ Epoch: {}]: Loss: {:.4f} ".format(step + 1, epoch + 1, loss_all))
                    # logger.info(f"[Step: {step + 1}/ Epoch: {epoch + 1}]: Loss: {loss_all:.4f} ]")

                    logger.info(
                        f"[Step: {step + 1}/ Epoch: {epoch + 1}]: "
                        f"Loss: {loss_all:.4f} | "
                        f"Loss_recon: {loss_recon:.6f} | "
                        f"Loss_vq: {loss_vq:.6f} | "
                        f"Loss_mag: {loss_mag:.6f} | "
                        f"Perplexity: {out['perplexity']:.2f} | "
                        f"Unique_codes: {out['unique_codes']}/{out['codebook_size']}"
                    )

                    writer.add_scalar('loss_total/train', loss_all, global_step=step + 1)
                    writer.add_scalar('loss_recon/train', config["lam_recon"] * loss_recon, global_step=step + 1)


                    writer.add_scalar('loss/vq', loss_vq, step + 1)
                    writer.add_scalar('loss/mag', loss_mag, step + 1)

                    writer.add_scalar('metrics/perplexity_batch', out['perplexity'], step + 1)
                    writer.add_scalar('metrics/unique_codes', out['unique_codes'], step + 1)
                    writer.add_scalar('metrics/codebook_usage_pct',
                                      100.0 * out['unique_codes'] / out['codebook_size'],
                                      step + 1)

                    num_vis = 6
                    writer.add_figure("img/train_sample_ofs",
                                      visualize_sequences(
                                          img_batch_tensor2numpy(sample_ofs.cpu()[:num_vis, :, :, :]),
                                          seq_len=sample_ofs.size(1) // 2,
                                          return_fig=True),
                                      global_step=step + 1)
                    writer.add_figure("img/train_output",
                                      visualize_sequences(img_batch_tensor2numpy(
                                          out["recon"].detach().cpu()[:num_vis, :, :, :]),
                                          seq_len=out["recon"].size(1) // 2,
                                          return_fig=True),
                                      global_step=step + 1)
                    writer.add_scalar('learning_rate', scheduler.get_last_lr()[0], global_step=step + 1)

                step += 1
            del dataset

        scheduler.step()

        epoch_perplexity_avg = epoch_perplexity_sum / epoch_steps if epoch_steps > 0 else 0
        logger.info(f"[Epoch {epoch + 1}] Average Perplexity: {epoch_perplexity_avg:.2f}")
        writer.add_scalar('metrics/perplexity_epoch', epoch_perplexity_avg, global_step=epoch + 1)

        if epoch % config["saveevery"] == config["saveevery"] - 1:
            model_save_path = os.path.join(paths["ckpt_dir"], config["model_savename"])
            saver(model.state_dict(), optimizer.state_dict(), model_save_path, epoch + 1, step, max_to_save=5)

            # evaluation
            with torch.no_grad():
                auc = ml_memAE_sc_eval_edited.evaluate(config, model_save_path + "-%d" % (epoch + 1),
                                                testing_chunked_samples_file,
                                                suffix=str(epoch + 1))

                is_best = auc > best_auc
                if is_best:
                    best_auc = auc
                    only_model_saver(model.state_dict(), os.path.join(paths["ckpt_dir"], "best.pth"))

                writer.add_scalar("auc", auc, global_step=epoch + 1)
                print(f"Epoch: {epoch + 1} evaluation complete. AUC: {auc:.4f} | Best AUC: {best_auc:.4f} {'(New Best)' if is_best else ''}")
                logger.info(f"Epoch: {epoch + 1} evaluation complete. AUC: {auc:.4f} | Best AUC: {best_auc:.4f} {'(New Best)' if is_best else ''}")

    print("================ Best AUC %.4f ================" % best_auc)
    logger.info(f"================ Best AUC {best_auc:.4f}================")


if __name__ == '__main__':
    config = yaml.safe_load(open("./cfgs/ml_memAE_sc_cfg.yaml"))

    dataset_name = config["dataset_name"]
    dataset_base_dir = config["dataset_base_dir"]
    training_chunked_samples_dir = os.path.join(dataset_base_dir, dataset_name, "training/chunked_samples")
    testing_chunked_samples_file = os.path.join(dataset_base_dir, dataset_name,
                                                "testing/chunked_samples/chunked_samples_00.pkl")

    train(config, training_chunked_samples_dir, testing_chunked_samples_file)
