"""Diagnostics for the SCIEA operator.

For a trained checkpoint, compares clean and perturbed forward passes of the
same images and reports:
  D_feature = 1 - cos(z_clean, z_perturbed)
  dCE       = CE_perturbed - CE_clean
  dRank     = rank_perturbed - rank_clean
  delta_r   = ||E_r^perturbed - E_r^clean||_F / (||E_r^clean||_F + eps)

The per-sample switch is forced to 1 here so that the reported numbers measure
the operator itself, not the probability that it is applied.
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
    parser = argparse.ArgumentParser(description='SCIEА clean-vs-perturbed diagnostics')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--num_batches', type=int, default=10)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.DATALOADER.NUM_WORKERS = 4
    cfg.freeze()

    _, loader, _, _, num_classes, camera_num, view_num = make_dataloader(cfg)
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num).cuda()
    model.load_param(args.weight)
    model.eval()
    enc = model.image_encoder
    if not enc.scies_enabled:
        raise SystemExit("this checkpoint/config does not enable SCIES")

    split = enc.scies_region_split
    h_res, w_res = enc.h_resolution, enc.w_resolution
    eps = 1e-8
    totals = {'d_feat': 0.0, 'd_ce': 0.0, 'd_rank': 0.0}
    region_delta = [0.0] * len(split)
    n_batches = 0
    n_images = 0

    with torch.no_grad():
        for img, vid, _, _ in loader:
            img = img.cuda()
            vid = vid.cuda()

            enc.training = False
            enc.scies_enabled = False
            _, clean, _ = enc(img)

            enc.training = True
            enc.scies_enabled = True
            enc.scies_apply_prob = 1.0
            enc.scies_epoch = None
            torch.manual_seed(1234 + n_batches)
            _, pert, _ = enc(img)
            enc.training = False

            zc, zp = clean[:, 0].float(), pert[:, 0].float()
            cos = F.cosine_similarity(zc, zp, dim=-1)

            logits_c = model.classifier(model.bottleneck(zc))
            logits_p = model.classifier(model.bottleneck(zp))
            ce_c = F.cross_entropy(logits_c, vid)
            ce_p = F.cross_entropy(logits_p, vid)
            rank_c = (logits_c > logits_c.gather(1, vid[:, None])).sum(1).float() + 1
            rank_p = (logits_p > logits_p.gather(1, vid[:, None])).sum(1).float() + 1

            totals['d_feat'] += float((1.0 - cos).sum())
            totals['d_ce'] += float((ce_p - ce_c) * img.shape[0])
            totals['d_rank'] += float((rank_p - rank_c).sum())

            pc, pp = clean[:, 1:].float(), pert[:, 1:].float()
            gc = pc.reshape(pc.shape[0], h_res, w_res, -1)
            gp = pp.reshape(pp.shape[0], h_res, w_res, -1)
            start = 0
            for r, end in enumerate(split):
                dc = gc[:, start:end]
                dp = gp[:, start:end]
                delta = (dp - dc).flatten(1).norm(dim=1) / (dc.flatten(1).norm(dim=1) + eps)
                region_delta[r] += float(delta.sum())
                start = end

            n_batches += 1
            n_images += img.shape[0]
            if n_batches >= args.num_batches:
                break

    print('batches={} images={}'.format(n_batches, n_images))
    print('D_feature (1-cos) : {:.4f}'.format(totals['d_feat'] / n_images))
    print('dCE               : {:.4f}'.format(totals['d_ce'] / n_images))
    print('dRank             : {:.4f}'.format(totals['d_rank'] / n_images))
    for r, split_end in enumerate(split):
        print('delta_region_{}    : {:.4f}'.format(r, region_delta[r] / n_images))


if __name__ == '__main__':
    main()