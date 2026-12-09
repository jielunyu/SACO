"""Offline identity reliability for OT-AIEL evidence slots.

Run after an OT warm-up checkpoint (Slot-SIBE disabled).  Each slot's
512-D feature is pooled over the training set, then

    R_k = S_B^k / (S_B^k + S_W^k)

with equal weight per identity (PID-equal), so high-frequency PIDs do not
dominate the estimate.  The result is frozen for the Slot-SIBE stage.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from config import cfg
from datasets.make_dataloader_clipreid import make_dataloader
from model.make_model_clipreid import make_model


def main():
    parser = argparse.ArgumentParser(description='OT-AIEL slot reliability')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=64)
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.MODEL.DIST_TRAIN = False
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.freeze()

    _, train_loader, _, _, num_classes, camera_num, view_num = make_dataloader(cfg)
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num,
                       view_num=view_num).cuda()
    model.load_param(args.weight)
    model.eval()

    k_slots = int(cfg.MODEL.AIEL_NUM_QUERIES)
    dim = model.in_planes_proj
    sum_f = torch.zeros(num_classes, k_slots, dim, device='cuda')
    sum_sq = torch.zeros_like(sum_f)
    count = torch.zeros(num_classes, k_slots, device='cuda')
    # State-evidence statistics for recalibrating the per-slot q gate.
    native_t = getattr(model, 'sibe_rc_walk_text', None)
    other_t = getattr(model, 'sibe_rc_ride_text', None)
    if native_t is not None and other_t is not None:
        native_t = F.normalize(native_t.float().reshape(-1), dim=0)
        other_t = F.normalize(other_t.float().reshape(-1), dim=0)
        diff_sum = torch.zeros(k_slots, device='cuda')
        diff_sq = torch.zeros(k_slots, device='cuda')
        diff_count = 0
    else:
        diff_sum = diff_sq = None

    with torch.no_grad():
        for n_iter, (img, vid, _, _) in enumerate(train_loader):
            img = img.cuda()
            vid = vid.cuda()
            with torch.cuda.amp.autocast(enabled=True):
                _, features, _ = model.image_encoder(img)
            # The slot-side dustbin needs per-patch reject logits from the
            # frozen teacher; without them the router refuses to build a
            # constant reject row.
            reject_logits = None
            q_enc = getattr(model, 'sibe_q_encoder', None)
            if (getattr(model, 'aiel_dustbin_mass', 0.0) > 0 and
                    q_enc is not None):
                with torch.no_grad():
                    _, _, q_proj = q_enc(img)
                _, reject_logits = model._frozen_patch_evidence(
                    q_proj.float())
            _, slots, _, _, _ = model._aiel_regions(
                features, reject_logits=reject_logits)
            slots = F.normalize(slots.float(), dim=-1)  # [B,K,D]
            if diff_sum is not None:
                diff = (slots * native_t).sum(-1) - (slots * other_t).sum(-1)
                diff_sum += diff.sum(dim=0)
                diff_sq += diff.pow(2).sum(dim=0)
                diff_count += diff.shape[0]
            sum_f.index_add_(0, vid, slots)
            sum_sq.index_add_(0, vid, slots.pow(2))
            count.index_add_(0, vid, torch.ones_like(
                slots[..., 0], device='cuda'))
            if (n_iter + 1) % 50 == 0:
                print('  batch {}/{}'.format(n_iter + 1, len(train_loader)))

    denom = count.clamp_min(1).unsqueeze(-1)
    mu = sum_f / denom
    var_w = (sum_sq / denom - mu.pow(2)).clamp_min(0).mean(dim=-1)
    S_W = var_w.mean(dim=0)
    mu_bar = mu.mean(dim=0)
    S_B = (mu - mu_bar).pow(2).mean(dim=0).mean(dim=-1)
    reliability = S_B / (S_B + S_W).clamp_min(1e-8)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    q_mu = q_tau = None
    if diff_sum is not None and diff_count > 0:
        q_mu = diff_sum / diff_count
        q_var = (diff_sq / diff_count - q_mu.pow(2)).clamp_min(0.0)
        q_tau = q_var.sqrt().clamp_min(1e-4)
    payload = {
        'reliability': reliability.cpu(),
        'within_class': S_W.cpu(),
        'between_class': S_B.cpu(),
        'num_slots': k_slots,
        'feat_space': 'aiel_slot_512',
        'feat_dim': int(dim),
        'weight': args.weight,
    }
    if q_mu is not None:
        payload['q_mu'] = q_mu.cpu()
        payload['q_tau'] = q_tau.cpu()
    torch.save(payload, args.output)

    print('slots        : {}'.format(k_slots))
    print('S_W          : {}'.format(['{:.5f}'.format(float(v)) for v in S_W]))
    print('S_B          : {}'.format(['{:.5f}'.format(float(v)) for v in S_B]))
    print('reliability  : {}'.format(['{:.4f}'.format(float(v)) for v in reliability]))
    if q_mu is not None:
        print('q_mu         : {}'.format(['{:.4f}'.format(float(v)) for v in q_mu]))
        print('q_tau        : {}'.format(['{:.4f}'.format(float(v)) for v in q_tau]))
    print('saved to     : {}'.format(args.output))


if __name__ == '__main__':
    main()