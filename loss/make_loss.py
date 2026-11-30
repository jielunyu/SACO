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

    def _domain_orth_loss(orth):
        """Squared cosine between the identity feature and the domain component
        (both in the same 768-d vision space).  No state term: the motion state
        is debiased by the counterfactual text alignment instead."""
        v_id, v_domain = orth[0], orth[1]

        def _cos2(a, b):
            a = F.normalize(a.float(), dim=1)
            b = F.normalize(b.float(), dim=1)
            return (a * b).sum(dim=1).pow(2).mean()

        return _cos2(v_id, v_domain)

    def _cf_invariance_loss(logits_real, logits_cf, cf_weights=None):
        """KL(P_real || P_cf) per sample, with P_real stop-gradiented.

        The visual feature is not asked to *become* the counterfactual state;
        it is asked to keep the same identity prediction whether or not the
        state text is present."""
        prob_real = F.softmax(logits_real.detach(), dim=1)
        log_prob_cf = F.log_softmax(logits_cf, dim=1)
        kl = F.kl_div(log_prob_cf, prob_real, reduction='none').sum(dim=1)
        if cf_weights is None:
            return kl.mean()
        w = cf_weights.detach()
        if getattr(cfg.MODEL, 'CF_Q_POLARIZE', False):
            w = torch.softmax(w / cfg.MODEL.CF_Q_POL_TEMP, dim=0) * w.numel()
        return (kl * w).mean()

    if sampler == 'softmax':
        def loss_func(score, feat, target):
            return F.cross_entropy(score, target)

    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score, feat, target, target_cam, i2tscore = None, i2tscore_cf = None,
                      i2tscore_cfd = None, orth = None, anchor = None, cf_weights = None,
                      null_terms = None):
            # ``i2tscore``     : image-text logits with the native state text
            # ``i2tscore_cf``  : image-text logits with the opposite (counterfactual)
            #                    state text; used by the causal intervention
            # ``i2tscore_cfd`` : image-text logits with the counterfactual DOMAIN text
            # ``orth``         : optional (identity, domain) parts (ablation variant)
            # ``anchor``       : (student_feat, frozen_teacher_feat) identity oracle
            # ``cf_weights``   : per-sample adaptive counterfactual weights q_i
            if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
                if cfg.MODEL.IF_LABELSMOOTH == 'on':
                    if isinstance(score, list):
                        ID_LOSS = [xent(scor, target) for scor in score[0:]]
                        ID_LOSS = sum(ID_LOSS)
                    else:
                        ID_LOSS = xent(score, target)

                    if isinstance(feat, list):
                        TRI_LOSS = [triplet(feats, target)[0] for feats in feat[0:]]
                        TRI_LOSS = sum(TRI_LOSS)
                    else:
                        TRI_LOSS = triplet(feat, target)[0]

                    loss = cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS

                    I2TLOSS = None
                    I2T_CF_LOSS = None
                    if i2tscore != None:
                        I2TLOSS = xent(i2tscore, target)
                        loss = cfg.MODEL.I2T_LOSS_WEIGHT * I2TLOSS + loss

                    if i2tscore_cf is not None:
                        if getattr(cfg.MODEL, 'CF_INVARIANCE', False) and i2tscore is not None:
                            I2T_CF_LOSS = _cf_invariance_loss(i2tscore, i2tscore_cf, cf_weights)
                            loss = cfg.MODEL.INVARIANCE_LOSS_WEIGHT * I2T_CF_LOSS + loss
                        else:
                            if cf_weights is not None:
                                _ce = F.cross_entropy(i2tscore_cf, target, reduction='none')
                                _w = cf_weights.detach()
                                if getattr(cfg.MODEL, 'CF_Q_POLARIZE', False):
                                    # Validity-guided causal curriculum: polarise q so
                                    # high-quality samples dominate the batch
                                    _w = torch.softmax(_w / cfg.MODEL.CF_Q_POL_TEMP, dim=0) * _w.numel()
                                I2T_CF_LOSS = (_w * _ce).sum() / (_w.sum() + 1e-6)
                            else:
                                I2T_CF_LOSS = xent(i2tscore_cf, target)
                            loss = cfg.MODEL.I2T_CF_LOSS_WEIGHT * I2T_CF_LOSS + loss

                    I2T_CFD_LOSS = None
                    if i2tscore_cfd is not None:
                        I2T_CFD_LOSS = xent(i2tscore_cfd, target)
                        loss = cfg.MODEL.I2T_CF_DOMAIN_LOSS_WEIGHT * I2T_CFD_LOSS + loss

                    ORTH_LOSS = None
                    if orth is not None:
                        ORTH_LOSS = _domain_orth_loss(orth)
                        loss = cfg.MODEL.ORTH_LOSS_WEIGHT * ORTH_LOSS + loss

                    ANCHOR_LOSS = None
                    if anchor is not None:
                        v_student, v_teacher = anchor
                        ANCHOR_LOSS = (1.0 - F.cosine_similarity(
                            v_student.float(), v_teacher.detach().float(), dim=1)).mean()
                        loss = cfg.MODEL.ANCHOR_LOSS_WEIGHT * ANCHOR_LOSS + loss

                    NULL_LOSS = None
                    if null_terms is not None:
                        if cf_weights is not None:
                            NULL_LOSS = (null_terms * cf_weights.detach()).mean()
                        else:
                            NULL_LOSS = null_terms.mean()
                        loss = cfg.MODEL.NULLSPACE_LOSS_WEIGHT * NULL_LOSS + loss

                    loss_func.last_losses = {
                        'id': float(ID_LOSS.detach()),
                        'triplet': float(TRI_LOSS.detach()),
                        'i2t': None if I2TLOSS is None else float(I2TLOSS.detach()),
                        'i2t_cf': None if I2T_CF_LOSS is None else float(I2T_CF_LOSS.detach()),
                        'i2t_cf_domain': None if I2T_CFD_LOSS is None else float(I2T_CFD_LOSS.detach()),
                        'orth': None if ORTH_LOSS is None else float(ORTH_LOSS.detach()),
                        'orth_domain': None if ORTH_LOSS is None else float(ORTH_LOSS.detach()),
                        'anchor': None if ANCHOR_LOSS is None else float(ANCHOR_LOSS.detach()),
                        'cf_q': None if cf_weights is None else float(cf_weights.detach().mean()),
                        'null': None if NULL_LOSS is None else float(NULL_LOSS.detach()),
                    }

                    return loss
                else:
                    if isinstance(score, list):
                        ID_LOSS = [F.cross_entropy(scor, target) for scor in score[0:]]
                        ID_LOSS = sum(ID_LOSS)
                    else:
                        ID_LOSS = F.cross_entropy(score, target)

                    if isinstance(feat, list):
                            TRI_LOSS = [triplet(feats, target)[0] for feats in feat[0:]]
                            TRI_LOSS = sum(TRI_LOSS)
                    else:
                            TRI_LOSS = triplet(feat, target)[0]

                    loss = cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS

                    I2TLOSS = None
                    I2T_CF_LOSS = None
                    if i2tscore != None:
                        I2TLOSS = F.cross_entropy(i2tscore, target)
                        loss = cfg.MODEL.I2T_LOSS_WEIGHT * I2TLOSS + loss

                    if i2tscore_cf is not None:
                        if getattr(cfg.MODEL, 'CF_INVARIANCE', False) and i2tscore is not None:
                            I2T_CF_LOSS = _cf_invariance_loss(i2tscore, i2tscore_cf, cf_weights)
                            loss = cfg.MODEL.INVARIANCE_LOSS_WEIGHT * I2T_CF_LOSS + loss
                        else:
                            if cf_weights is not None:
                                _ce = F.cross_entropy(i2tscore_cf, target, reduction='none')
                                _w = cf_weights.detach()
                                if getattr(cfg.MODEL, 'CF_Q_POLARIZE', False):
                                    # Validity-guided causal curriculum: polarise q so
                                    # high-quality samples dominate the batch
                                    _w = torch.softmax(_w / cfg.MODEL.CF_Q_POL_TEMP, dim=0) * _w.numel()
                                I2T_CF_LOSS = (_w * _ce).sum() / (_w.sum() + 1e-6)
                            else:
                                I2T_CF_LOSS = F.cross_entropy(i2tscore_cf, target)
                            loss = cfg.MODEL.I2T_CF_LOSS_WEIGHT * I2T_CF_LOSS + loss

                    I2T_CFD_LOSS = None
                    if i2tscore_cfd is not None:
                        I2T_CFD_LOSS = F.cross_entropy(i2tscore_cfd, target)
                        loss = cfg.MODEL.I2T_CF_DOMAIN_LOSS_WEIGHT * I2T_CFD_LOSS + loss

                    ORTH_LOSS = None
                    if orth is not None:
                        ORTH_LOSS = _domain_orth_loss(orth)
                        loss = cfg.MODEL.ORTH_LOSS_WEIGHT * ORTH_LOSS + loss

                    ANCHOR_LOSS = None
                    if anchor is not None:
                        v_student, v_teacher = anchor
                        ANCHOR_LOSS = (1.0 - F.cosine_similarity(
                            v_student.float(), v_teacher.detach().float(), dim=1)).mean()
                        loss = cfg.MODEL.ANCHOR_LOSS_WEIGHT * ANCHOR_LOSS + loss

                    NULL_LOSS = None
                    if null_terms is not None:
                        if cf_weights is not None:
                            NULL_LOSS = (null_terms * cf_weights.detach()).mean()
                        else:
                            NULL_LOSS = null_terms.mean()
                        loss = cfg.MODEL.NULLSPACE_LOSS_WEIGHT * NULL_LOSS + loss

                    loss_func.last_losses = {
                        'id': float(ID_LOSS.detach()),
                        'triplet': float(TRI_LOSS.detach()),
                        'i2t': None if I2TLOSS is None else float(I2TLOSS.detach()),
                        'i2t_cf': None if I2T_CF_LOSS is None else float(I2T_CF_LOSS.detach()),
                        'i2t_cf_domain': None if I2T_CFD_LOSS is None else float(I2T_CFD_LOSS.detach()),
                        'orth': None if ORTH_LOSS is None else float(ORTH_LOSS.detach()),
                        'orth_domain': None if ORTH_LOSS is None else float(ORTH_LOSS.detach()),
                        'anchor': None if ANCHOR_LOSS is None else float(ANCHOR_LOSS.detach()),
                        'cf_q': None if cf_weights is None else float(cf_weights.detach().mean()),
                        'null': None if NULL_LOSS is None else float(NULL_LOSS.detach()),
                    }

                    return loss
            else:
                print('expected METRIC_LOSS_TYPE should be triplet'
                      'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    else:
        print('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func, center_criterion


