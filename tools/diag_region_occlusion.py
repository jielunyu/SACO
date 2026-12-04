"""Region-occlusion diagnostic: Δ_r^{mAP} and single-region retrieval.

For each occlusion mode, the given pixel band is set to the normalized mean
colour (zero after Normalize), and mAP / Rank-1 are recomputed on the same
query+gallery subset.  No training split is scanned.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from config import cfg
import datasets.make_dataloader_clipreid as dl
from datasets.bases import ImageDataset
from model.make_model_clipreid import make_model
from utils.metrics import R1_mAP_eval


class RegionOcclusion:
    def __init__(self, rows, h_resolution=16):
        self.rows = rows
        self.h_resolution = h_resolution

    def __call__(self, x):
        if self.rows is None:
            return x
        h_pixels = x.shape[1]
        r0 = int(self.rows[0] * h_pixels / self.h_resolution)
        r1 = int(self.rows[1] * h_pixels / self.h_resolution)
        x = x.clone()
        x[:, r0:r1, :] = 0.0
        return x


def main():
    parser = argparse.ArgumentParser(description='Region occlusion diagnostic')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max_gallery', type=int, default=5000)
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.DATASETS.NAMES = args.dataset
    cfg.TEST.WEIGHT = args.weight
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.freeze()

    dataset_cls = dl.__factory[args.dataset]
    dataset = dataset_cls(root=cfg.DATASETS.ROOT_DIR, load_train=False)
    query = dataset.query
    gallery = list(dataset.gallery)
    rng = np.random.RandomState(1234)
    if len(gallery) > args.max_gallery:
        idx = rng.choice(len(gallery), args.max_gallery, replace=False)
        gallery = [gallery[i] for i in sorted(idx)]

    model = make_model(cfg, num_class=751, camera_num=8, view_num=1).cuda()
    model.load_param(args.weight)
    model.eval()

    modes = [
        ('full', None),
        ('wo_upper', (0, 2)),
        ('wo_middle', (2, 8)),
        ('wo_lower', (8, 16)),
        ('only_upper', (2, 16)),
        ('only_lower', (0, 8)),
    ]
    results = {'dataset': args.dataset, 'weight': args.weight,
               'num_query': len(query), 'num_gallery': len(gallery)}
    for name, rows in modes:
        transform = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RegionOcclusion(rows),
        ])
        val_set = ImageDataset(query + gallery, transform)
        loader = DataLoader(val_set, batch_size=cfg.TEST.IMS_PER_BATCH,
                            shuffle=False, num_workers=args.num_workers,
                            collate_fn=dl.val_collate_fn)
        evaluator = R1_mAP_eval(len(query), max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
        evaluator.reset()
        with torch.no_grad():
            for img, pid, camid, camids, viewid, path in loader:
                feat = model(img.cuda(), cam_label=None, view_label=None)
                evaluator.update((feat, pid, camid))
        cmc, mAP, _, _, _, _, _ = evaluator.compute()
        results[name] = {'mAP': float(mAP), 'Rank1': float(cmc[0])}
        print('{:12s} mAP={:.4f} R1={:.4f}'.format(name, mAP, cmc[0]))

    full = results['full']['mAP']
    for name in ('wo_upper', 'wo_middle', 'wo_lower'):
        results[name]['delta_mAP'] = full - results[name]['mAP']
        print('{:12s} delta_mAP={:.4f}'.format(name, results[name]['delta_mAP']))

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print('saved', args.output)


if __name__ == '__main__':
    main()