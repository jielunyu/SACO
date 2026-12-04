import random

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode # [修正] 导入 InterpolationMode 解决满屏警告
from torch.utils.data import DataLoader

# [修正] 导入带有 subgroup 的 Dataset
from .bases import ImageDataset, ImageDatasetWithSubgroup, TwoViewImageDataset 
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler
from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501
from .msmt17 import MSMT17
from .sampler_ddp import RandomIdentitySampler_DDP
import torch.distributed as dist
from .occ_duke import OCC_DukeMTMCreID
from .vehicleid import VehicleID
from .veri import VeRi
from .new_BikeReID import new_BikeReID
from .cu_market_bike_train import CU_Market_Bike_Train
from .pwc import PWC
from .BikeReID import BikeReID
__factory = {
    'market1501': Market1501,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'occ_duke': OCC_DukeMTMCreID,
    'veri': VeRi,
    'VehicleID': VehicleID,
    'new_BikeReID': new_BikeReID,
    'BikeReID': BikeReID,
    'cu_market_bike_train': CU_Market_Bike_Train,
    'pwc':PWC,
}

def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids , _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids,

def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths


def train_collate_fn_two_view(batch):
    strong, weak, pids, camids, viewids, _ = zip(*batch)
    return (torch.stack(strong, dim=0), torch.stack(weak, dim=0),
            torch.tensor(pids, dtype=torch.int64),
            torch.tensor(camids, dtype=torch.int64),
            torch.tensor(viewids, dtype=torch.int64))


class SharedGeometryTwoView:
    """Strong/weak views with identical flip and crop parameters.

    The weak view (used by the frozen q teacher) omits Random Erasing so the
    state evidence is estimated on the same spatial support as the
    reliability statistics; the strong view keeps the standard augmentation.
    """

    def __init__(self, cfg):
        self.size = cfg.INPUT.SIZE_TRAIN
        self.p = cfg.INPUT.PROB
        self.padding = cfg.INPUT.PADDING
        self.resize = T.Resize(self.size, interpolation=3)
        self.pad = T.Pad(self.padding)
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean=cfg.INPUT.PIXEL_MEAN,
                                     std=cfg.INPUT.PIXEL_STD)
        self.erasing = RandomErasing(probability=cfg.INPUT.RE_PROB,
                                     mode='pixel', max_count=1, device='cpu')

    def _finish(self, img):
        return self.normalize(self.to_tensor(img))

    def __call__(self, img):
        img = self.resize(img)
        if random.random() < self.p:
            img = TF.hflip(img)
        img = self.pad(img)
        top, left, height, width = T.RandomCrop.get_params(img, self.size)
        img = TF.crop(img, top, left, height, width)
        weak = self._finish(img)
        strong = self._finish(img)
        strong = self.erasing(strong)
        return strong, weak

def make_dataloader(cfg):
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
            # RandomErasing(probability=cfg.INPUT.RE_PROB, mean=cfg.INPUT.PIXEL_MEAN)
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)
    
    train_set = ImageDataset(dataset.train, train_transforms)
    train_set_normal = ImageDataset(dataset.train, val_transforms)
    if cfg.MODEL.SIBE_WEAK_VIEW:
        stage2_set = TwoViewImageDataset(dataset.train, SharedGeometryTwoView(cfg))
        stage2_collate = train_collate_fn_two_view
    else:
        stage2_set = train_set
        stage2_collate = train_collate_fn
    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    view_num = dataset.num_train_vids

    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            mini_batch_size = cfg.SOLVER.STAGE2.IMS_PER_BATCH // dist.get_world_size()
            data_sampler = RandomIdentitySampler_DDP(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
            batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
            train_loader_stage2 = torch.utils.data.DataLoader(
                stage2_set,
                num_workers=num_workers,
                batch_sampler=batch_sampler,
                collate_fn=stage2_collate,
                pin_memory=True,
            )
        else:
            train_loader_stage2 = DataLoader(
                stage2_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                sampler=RandomIdentitySampler(dataset.train, cfg.SOLVER.STAGE2.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE),
                num_workers=num_workers, collate_fn=stage2_collate
            )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader_stage2 = DataLoader(
            stage2_set, batch_size=cfg.SOLVER.STAGE2.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=stage2_collate
        )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    val_set = ImageDataset(dataset.query + dataset.gallery, val_transforms)

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    train_loader_stage1 = DataLoader(
        train_set_normal, batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
        collate_fn=train_collate_fn
    )
    return train_loader_stage2, train_loader_stage1, val_loader, len(dataset.query), num_classes, cam_num, view_num
