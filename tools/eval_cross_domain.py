"""Fast cross-domain evaluation that skips the (large) training split.

The standard test path builds the full dataset, including bounding_box_train,
which can dominate wall-clock time on a contended disk.  This tool constructs
only query + gallery and reuses the model / metrics code.
"""
import argparse
import os
import sys

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from config import cfg
import datasets.make_dataloader_clipreid as dl
from datasets.bases import ImageDataset
from model.make_model_clipreid import make_model
from processor.processor_clipreid_stage2 import do_inference
from utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description='Fast cross-domain ReID evaluation')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_workers', type=int, default=8)
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.DATASETS.NAMES = args.dataset
    cfg.TEST.WEIGHT = args.weight
    cfg.OUTPUT_DIR = args.output
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.freeze()

    os.makedirs(args.output, exist_ok=True)
    logger = setup_logger("transreid", args.output, if_train=False)
    logger.info("Fast eval | dataset={} | weight={}".format(args.dataset, args.weight))

    dataset_cls = dl.__factory[args.dataset]
    dataset = dataset_cls(root=cfg.DATASETS.ROOT_DIR, load_train=False)

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    ])
    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)
    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False,
        num_workers=args.num_workers, collate_fn=dl.val_collate_fn)

    model = make_model(cfg, num_class=751, camera_num=8, view_num=1).cuda()
    model.load_param(args.weight)
    do_inference(cfg, model, val_loader, len(dataset.query))


if __name__ == '__main__':
    main()