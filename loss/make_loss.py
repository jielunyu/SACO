# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch
import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth, LabelSmoothingCrossEntropy
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss


def perturb_kl_loss(logits_clean, logits_perturb, temp):
    """KL(sg(P_clean) || P_perturb) with the clean distribution detached."""
    if temp <= 0:
        raise ValueError("MODEL.PERTURB_KL_TEMP must be > 0, got {}".format(temp))
    prob_clean = F.softmax(logits_clean.detach().float() / temp, dim=1)
    log_prob_perturb = F.log_softmax(logits_perturb.float() / temp, dim=1)
    return F.kl_div(log_prob_perturb, prob_clean, reduction='batchmean')


def sibe_loss(logits_pure, logits_bias, weights, temp):
    """q-weighted KL(sg(P_pure) || P_bias) on the I2T head."""
    if temp <= 0:
        raise ValueError("MODEL.SIBE_TEMP must be > 0, got {}".format(temp))
    prob_pure = F.softmax(logits_pure.detach().float() / temp, dim=1)
    log_prob_bias = F.log_softmax(logits_bias.float() / temp, dim=1)
    kl = F.kl_div(log_prob_bias, prob_pure, reduction='none').sum(dim=1)
    if weights is None:
        return kl.mean()
    w = weights.detach().float()
    return (kl * w).sum() / (w.sum() + 1e-6)


def make_loss(cfg, num_classes):    # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    feat_dim = 2048
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss
    if 'triplet' in cfg.MODEL.METRIC_LOSS_TYPE:
        if cfg.MODEL.NO_MARGIN:
            triplet = TripletLoss()
            print("using soft triplet loss for training")
        else:
            triplet = TripletLoss(cfg.SOLVER.MARGIN)  # triplet loss
            print("using triplet loss with margin:{}".format(cfg.SOLVER.MARGIN))
    else:
        print('expected METRIC_LOSS_TYPE should be triplet'
              'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
        print("label smooth on, numclasses:", num_classes)
    else:
        xent = F.cross_entropy

    def _scni_loss(logits_id, logits_src):
        """KL(sg(P_id) || P_src): the ID-only prediction is the target, and
        only the source-bias branch receives gradient."""
        temp = float(getattr(cfg.MODEL, 'SCNI_TEMP', 1.0))
        if temp <= 0:
            raise ValueError("MODEL.SCNI_TEMP must be > 0, got {}".format(temp))
        prob_id = F.softmax(logits_id.detach() / temp, dim=1)
        log_prob_src = F.log_softmax(logits_src / temp, dim=1)
        return F.kl_div(log_prob_src, prob_id, reduction='batchmean')

    if sampler == 'softmax':
        def loss_func(score, feat, target):
            return xent(score, target)

    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score, feat, target, target_cam, i2tscore=None, i2tscore_src=None,
                      perturb_score=None, sibe_weights=None):
            # ``i2tscore``     : image-text logits with the ID-only anchor
            # ``i2tscore_src`` : image-text logits with the source-bias anchor
            if isinstance(score, list):
                ID_LOSS = sum(xent(scor, target) for scor in score)
            else:
                ID_LOSS = xent(score, target)

            if isinstance(feat, list):
                TRI_LOSS = sum(triplet(feats, target)[0] for feats in feat)
            else:
                TRI_LOSS = triplet(feat, target)[0]

            loss = cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS

            I2TLOSS = None
            if i2tscore is not None:
                I2TLOSS = xent(i2tscore, target)
                loss = cfg.MODEL.I2T_LOSS_WEIGHT * I2TLOSS + loss

            SIBE_LOSS = None
            SCNI_LOSS = None
            if i2tscore_src is not None:
                if getattr(cfg.MODEL, 'SIBE', False):
                    SIBE_LOSS = sibe_loss(i2tscore, i2tscore_src, sibe_weights,
                                          cfg.MODEL.SIBE_TEMP)
                    loss = cfg.MODEL.SIBE_LOSS_WEIGHT * SIBE_LOSS + loss
                elif getattr(cfg.MODEL, 'SCNI', False):
                    SCNI_LOSS = _scni_loss(i2tscore, i2tscore_src)
                    loss = cfg.MODEL.SCNI_LOSS_WEIGHT * SCNI_LOSS + loss

            PERTURB_KL_LOSS = None
            if perturb_score is not None:
                temp = float(getattr(cfg.MODEL, 'PERTURB_KL_TEMP', 1.0))
                if temp <= 0:
                    raise ValueError("MODEL.PERTURB_KL_TEMP must be > 0, got {}".format(temp))
                # Prefer the image-text (retrieval) head: it is far more
                # sensitive to the visual perturbation than the classifier head.
                if i2tscore is not None:
                    clean_score = i2tscore
                elif isinstance(score, list):
                    clean_score = score[0]
                else:
                    clean_score = score
                clean_score = clean_score.float()
                perturb_score = perturb_score.float()
                PERTURB_KL_LOSS = perturb_kl_loss(clean_score, perturb_score, temp)
                loss = cfg.MODEL.PERTURB_KL_WEIGHT * PERTURB_KL_LOSS + loss

            loss_func.last_losses = {
                'id': float(ID_LOSS.detach()),
                'triplet': float(TRI_LOSS.detach()),
                'i2t': None if I2TLOSS is None else float(I2TLOSS.detach()),
                'scni': None if SCNI_LOSS is None else float(SCNI_LOSS.detach()),
                'sibe': None if SIBE_LOSS is None else float(SIBE_LOSS.detach()),
                'sibe_q': None if sibe_weights is None else float(sibe_weights.detach().mean()),
                'perturb_kl': None if PERTURB_KL_LOSS is None else float(PERTURB_KL_LOSS.detach()),
            }

            return loss
    else:
        print('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func, center_criterion