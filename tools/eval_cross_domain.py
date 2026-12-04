"""Fast cross-domain evaluation that skips the (large) training split.

The standard test path builds the full dataset, including bounding_box_train,
which can dominate wall-clock time on a contended disk.  This tool constructs
only query + gallery and reuses the model / metrics code.

Decoding and resizing the query+gallery images is by far the dominant cost on
this machine (Duke: ~27 ms/image, CS-H: ~70-100 ms/image, i.e. 8-25 minutes of
single-core work per split).  The optional image cache stores the resized
uint8 RGB arrays once and reuses them across checkpoints, so repeated
evaluations only pay the ViT forward pass.

Example:
    python tools/eval_cross_domain.py \
        --config_file configs/person/vit_clipreid_rc_sibe.yml \
        --weight output2/rc_sibe/ViT-B-16_30.pth \
        --dataset dukemtmc --output output2/rc_sibe/epoch30_duke_fast
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

from config import cfg
import datasets.make_dataloader_clipreid as dl
from datasets.bases import read_image
from model.make_model_clipreid import make_model
from processor.processor_clipreid_stage2 import do_inference
from utils.logger import setup_logger

_DEFAULT_CACHE_DIR = '/dev/shm/saco_eval_cache'

# Filled by the pool initializer (fork inherits it).
_WORKER_SIZE = None


def _resize_one(path):
    img = read_image(path)
    img = img.resize((_WORKER_SIZE[1], _WORKER_SIZE[0]), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _pool_init(height, width):
    global _WORKER_SIZE
    _WORKER_SIZE = (height, width)


def _paths_digest(paths):
    h = hashlib.sha1()
    for p in paths:
        h.update(p.encode('utf-8'))
        h.update(b'\0')
    return h.hexdigest()


def _cache_paths(cache_dir, dataset_name, size, digest):
    stem = '{}_{}x{}_{}'.format(dataset_name, size[0], size[1], digest[:12])
    return (os.path.join(cache_dir, stem + '.npy'),
            os.path.join(cache_dir, stem + '.meta.npz'))


def build_cache(items, size, cache_dir, dataset_name, num_workers, logger):
    """Decode+resize every image once into a uint8 memmap on tmpfs."""
    paths = [it[0] for it in items]
    digest = _paths_digest(paths)
    npy_path, meta_path = _cache_paths(cache_dir, dataset_name, size, digest)
    if os.path.exists(npy_path) and os.path.exists(meta_path):
        logger.info('Image cache hit: {}'.format(npy_path))
        return npy_path, meta_path

    os.makedirs(cache_dir, exist_ok=True)
    h, w = size
    arr = np.lib.format.open_memmap(
        npy_path, mode='w+', dtype=np.uint8, shape=(len(paths), h, w, 3))
    logger.info('Building image cache {} ({:.2f} GB, {} images, {} workers)'.format(
        npy_path, len(paths) * h * w * 3 / 1e9, len(paths), num_workers))

    import multiprocessing as mp
    ctx = mp.get_context('fork')
    with ctx.Pool(num_workers, initializer=_pool_init, initargs=(h, w)) as pool:
        for i, patch in enumerate(pool.imap(_resize_one, paths, chunksize=32)):
            arr[i] = patch
            if (i + 1) % 2000 == 0:
                logger.info('  cached {}/{}'.format(i + 1, len(paths)))
    arr.flush()
    del arr

    pids = np.asarray([it[1] for it in items], dtype=np.int64)
    camids = np.asarray([it[2] for it in items], dtype=np.int64)
    viewids = np.asarray([it[3] for it in items], dtype=np.int64)
    np.savez(meta_path, pids=pids, camids=camids, viewids=viewids,
             paths=np.asarray(paths), digest=digest,
             height=h, width=w, dataset=dataset_name)
    logger.info('Image cache ready: {}'.format(npy_path))
    return npy_path, meta_path


class CachedImageDataset(Dataset):
    """Serves resized uint8 images from a memmap; same items as ImageDataset."""

    def __init__(self, npy_path, meta_path, mean, std):
        self.npy_path = npy_path
        meta = np.load(meta_path, allow_pickle=False)
        self.pids = meta['pids']
        self.camids = meta['camids']
        self.viewids = meta['viewids']
        self.paths = meta['paths']
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self._arr = None

    def _array(self):
        if self._arr is None:
            self._arr = np.load(self.npy_path, mmap_mode='r')
        return self._arr

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, index):
        img = torch.from_numpy(np.array(self._array()[index], copy=True))
        img = img.permute(2, 0, 1).float().div(255)
        img = (img - self.mean) / self.std
        img_path = str(self.paths[index])
        return (img, int(self.pids[index]), int(self.camids[index]),
                int(self.viewids[index]), img_path.split('/')[-1])


def main():
    parser = argparse.ArgumentParser(description='Fast cross-domain ReID evaluation')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--cache_dir', default=_DEFAULT_CACHE_DIR,
                        help='tmpfs directory for resized-image caches; empty string disables')
    parser.add_argument('--cache_workers', type=int, default=12)
    parser.add_argument('--rebuild_cache', action='store_true')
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
    items = dataset.query + dataset.gallery

    size = tuple(int(v) for v in cfg.INPUT.SIZE_TEST)
    val_set = None
    if args.cache_dir:
        npy_path, meta_path = _cache_paths(
            args.cache_dir, args.dataset, size, _paths_digest([it[0] for it in items]))
        if args.rebuild_cache:
            for p in (npy_path, meta_path):
                if os.path.exists(p):
                    os.remove(p)
        npy_path, meta_path = build_cache(
            items, size, args.cache_dir, args.dataset, args.cache_workers, logger)
        val_set = CachedImageDataset(npy_path, meta_path,
                                     cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD)
    else:
        val_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TEST),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
        ])
        from datasets.bases import ImageDataset
        val_set = ImageDataset(items, val_transforms)

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False,
        num_workers=args.num_workers, collate_fn=dl.val_collate_fn)

    model = make_model(cfg, num_class=751, camera_num=8, view_num=1).cuda()
    model.load_param(args.weight)
    do_inference(cfg, model, val_loader, len(dataset.query))


if __name__ == '__main__':
    main()