"""Offline identity-evidence reliability per spatial region (diagnostic only).

This is an offline analysis tool, not part of the current SCIEA training path:
the v2 operator uses the state-sensitivity prior only.  The script is kept for
future reliability-aware variants and for measuring how identity evidence is
distributed across the coarse spatial partitions.

For each region r (upper / middle / lower spatial region), the frozen Stage-1
visual encoder produces a region-mean patch feature for every source training
image.  With mu_{c,r} the class mean and S_W^r / S_B^r the within-/between-class
variances, the reliability is

    R_r = S_B^r / (S_B^r + S_W^r)  in [0, 1].

R_r is computed once, offline, and is never differentiated through.

Example:
    python tools/compute_region_reliability.py \
        --config_file configs/person/vit_clipreid_baseline_market.yml \
        --weight output2/baseline_market/ViT-B-16_stage1_120.pth \
        --output output2/scies_reliability/market_region_reliability.pt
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
    parser = argparse.ArgumentParser(description='Compute SCIES region reliability')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--output', default='output2/scies_reliability/market_region_reliability.pt')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--weighting', choices=['count', 'pid'], default='count',
                        help='count: weight identities by image count (legacy); '
                             'pid: equal weight per identity')
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    # The visual encoder is identical with or without SCIES; switch it off so
    # this script does not need a reliability file to build the model.
    cfg.MODEL.SCIES = False
    cfg.freeze()

    _, train_loader, _, _, num_classes, camera_num, view_num = make_dataloader(cfg)
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num).cuda()
    model.load_param(args.weight)
    model.eval()

    encoder = model.image_encoder
    h_res, w_res = encoder.h_resolution, encoder.w_resolution
    split = [int(v) for v in cfg.MODEL.SCIES_REGION_SPLIT]
    if split[-1] != h_res:
        raise ValueError("SCIES_REGION_SPLIT must end at h_resolution={}, got {}".format(h_res, split))
    n_regions = len(split)
    dim = encoder.proj.shape[1]  # projected feature dimension (xproj)

    sum_f = torch.zeros(num_classes, n_regions, dim, device='cuda')
    sum_sq = torch.zeros_like(sum_f)
    count = torch.zeros(num_classes, n_regions, device='cuda')

    with torch.no_grad():
        for n_iter, (img, vid, _, _) in enumerate(train_loader):
            img = img.cuda()
            vid = vid.cuda()
            with torch.cuda.amp.autocast(enabled=True):
                _, _, xproj = encoder(img)
            patch = xproj[:, 1:].float()                   # CLS is excluded
            if patch.shape[1] != h_res * w_res:
                raise ValueError("expected {} patch tokens, got {}".format(
                    h_res * w_res, patch.shape[1]))
            grid = patch.reshape(patch.shape[0], h_res, w_res, dim)

            means = []
            start = 0
            for end in split:
                means.append(grid[:, start:end].mean(dim=(1, 2)))
                start = end
            means = F.normalize(torch.stack(means, dim=1), dim=-1)   # [B, R, D]

            sum_f.index_add_(0, vid, means)
            sum_sq.index_add_(0, vid, means.pow(2))
            count.index_add_(0, vid, torch.ones(means.shape[0], n_regions, device='cuda'))

            if (n_iter + 1) % 50 == 0:
                print('  batch {}/{}'.format(n_iter + 1, len(train_loader)))

    denom = count.clamp_min(1)
    mu = sum_f / denom.unsqueeze(-1)
    var_w = (sum_sq / denom.unsqueeze(-1) - mu.pow(2)).clamp_min(0).mean(dim=-1)  # [C, R]
    S_W = (var_w * count).sum(dim=0) / count.sum(dim=0)
    mu_bar = (mu * count.unsqueeze(-1)).sum(dim=0) / count.sum(dim=0).unsqueeze(-1)
    var_b = ((mu - mu_bar).pow(2) * count.unsqueeze(-1)).sum(dim=0) / count.sum(dim=0).unsqueeze(-1)
    S_B = var_b.mean(dim=-1)
    reliability = S_B / (S_B + S_W).clamp_min(1e-8)

    # Equal weight per identity: measures the average per-class discriminability
    # instead of letting high-frequency PIDs dominate the estimate.
    S_W_pid = var_w.mean(dim=0)
    mu_bar_pid = mu.mean(dim=0)
    S_B_pid = ((mu - mu_bar_pid).pow(2)).mean(dim=0).mean(dim=-1)
    reliability_pid = S_B_pid / (S_B_pid + S_W_pid).clamp_min(1e-8)

    selected = reliability if args.weighting == 'count' else reliability_pid

    def _rank(x):
        order = x.argsort()
        ranks = torch.empty_like(order, dtype=torch.float32)
        ranks[order] = torch.arange(len(x), dtype=torch.float32)
        return ranks

    rank_corr = torch.corrcoef(
        torch.stack([_rank(reliability), _rank(reliability_pid)]))[0, 1]

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    num_images = int(count[:, 0].sum().item())
    torch.save({
        'reliability': selected.cpu(),
        'reliability_count_weighted': reliability.cpu(),
        'reliability_pid_equal': reliability_pid.cpu(),
        'within_class': S_W.cpu(),
        'between_class': S_B.cpu(),
        'within_class_pid_equal': S_W_pid.cpu(),
        'between_class_pid_equal': S_B_pid.cpu(),
        'region_split': split,
        'num_images': num_images,
        'weight': args.weight,
        'feat_space': 'xproj',
        'feat_dim': int(dim),
        'weighting': args.weighting,
    }, args.output)

    print('region split : {}'.format(split))
    print('num images   : {}'.format(num_images))
    print('S_W          : {}'.format(['{:.5f}'.format(float(v)) for v in S_W]))
    print('S_B          : {}'.format(['{:.5f}'.format(float(v)) for v in S_B]))
    print('reliability  : {}'.format(['{:.4f}'.format(float(v)) for v in reliability]))
    print('R pid-equal  : {}'.format(['{:.4f}'.format(float(v)) for v in reliability_pid]))
    print('rank corr    : {:.4f}'.format(float(rank_corr)))
    print('selected     : {}'.format(args.weighting))
    print('saved to     : {}'.format(args.output))


if __name__ == '__main__':
    main()