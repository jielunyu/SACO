"""Export PWC descriptors and state labels for a post-hoc state probe."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description='Export PWC descriptors for state probe')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--dataset', default='pwc')
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.DATASETS.NAMES = args.dataset
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.TEST.WEIGHT = args.weight
    cfg.freeze()

    dataset_cls = dl.__factory[args.dataset]
    dataset = dataset_cls(root=cfg.DATASETS.ROOT_DIR, load_train=False)
    transform = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    ])
    val_set = ImageDataset(dataset.query + dataset.gallery, transform)
    loader = DataLoader(val_set, batch_size=cfg.TEST.IMS_PER_BATCH,
                        shuffle=False, num_workers=args.num_workers,
                        collate_fn=dl.val_collate_fn)

    model = make_model(cfg, num_class=751, camera_num=8, view_num=1).cuda()
    model.load_param(args.weight)
    model.eval()

    feats, pids, camids, states, paths = [], [], [], [], []
    with torch.no_grad():
        for img, pid, camid, camids_batch, viewid, path in loader:
            feat = model(img.cuda(), cam_label=None, view_label=None)
            feats.append(feat.float().cpu().numpy())
            pids.append(np.asarray(pid))
            camids.append(np.asarray(camid))
            states.append(viewid.numpy())
            paths.extend(path)

    feats = np.concatenate(feats, 0)
    pids = np.concatenate(pids, 0)
    camids = np.concatenate(camids, 0)
    states = np.concatenate(states, 0)
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.savez(args.output, feat=feats, pid=pids, camid=camids, state=states,
             path=np.asarray(paths), weight=args.weight, config=args.config_file)
    print('saved {} | feat={} state counts={}'.format(
        args.output, feats.shape, np.bincount(states)))


if __name__ == '__main__':
    main()