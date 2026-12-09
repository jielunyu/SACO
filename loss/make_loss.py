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
    # Sample-wise weighted mean: a batch of low-q samples contributes less
    # total SIBE pressure, as intended by the contamination gate.
    return (kl * w).mean()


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
                      perturb_score=None, sibe_weights=None, i2tscore_domain=None,
                      region_logits=None, aiel=None):
            # ``i2tscore``     : image-text logits with the ID-only anchor
            # ``i2tscore_src`` : image-text logits with the source-bias anchor
            loss_func._diag_step = getattr(loss_func, '_diag_step', 0) + 1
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
            # Snapshot of the pure ReID objective, used by the gradient
            # diagnostic below (before any auxiliary term is added).
            BASE_REID_LOSS = loss

            SIBE_LOSS = None
            SIBE_STATE_LOSS = None
            SIBE_DOMAIN_LOSS = None
            SCNI_LOSS = None
            q_state = None
            q_domain = None
            q_regions = None
            if isinstance(sibe_weights, tuple):
                q_state = sibe_weights[0]
                q_domain = sibe_weights[1] if len(sibe_weights) > 1 else None
                q_regions = sibe_weights[2] if len(sibe_weights) > 2 else None
            else:
                q_state = sibe_weights
            if i2tscore_src is not None:
                if getattr(cfg.MODEL, 'SIBE', False):
                    if getattr(cfg.MODEL, 'SIBE_FACTORIZED', False) and i2tscore_domain is not None:
                        SIBE_STATE_LOSS = sibe_loss(
                            i2tscore, i2tscore_src, q_state, cfg.MODEL.SIBE_TEMP)
                        SIBE_DOMAIN_LOSS = sibe_loss(
                            i2tscore, i2tscore_domain, q_domain, cfg.MODEL.SIBE_TEMP)
                        loss = (cfg.MODEL.SIBE_STATE_WEIGHT * SIBE_STATE_LOSS +
                                cfg.MODEL.SIBE_DOMAIN_WEIGHT * SIBE_DOMAIN_LOSS + loss)
                        SIBE_LOSS = SIBE_STATE_LOSS + SIBE_DOMAIN_LOSS
                    else:
                        SIBE_LOSS = sibe_loss(i2tscore, i2tscore_src, q_state,
                                              cfg.MODEL.SIBE_TEMP)
                        loss = cfg.MODEL.SIBE_LOSS_WEIGHT * SIBE_LOSS + loss
                elif getattr(cfg.MODEL, 'SCNI', False):
                    SCNI_LOSS = _scni_loss(i2tscore, i2tscore_src)
                    loss = cfg.MODEL.SCNI_LOSS_WEIGHT * SCNI_LOSS + loss

            SIBE_REGION_LOSS = None
            SIBE_REGION_STATE = None
            SIBE_REGION_DOMAIN = None
            SIBE_REGION_STATE_PARTS = None
            SIBE_REGION_Q = None
            SIBE_REGION_ID = None
            SIBE_REGION_ID_PARTS = None
            SIBE_REGION_RAW_KL = None
            SIBE_REGION_ID_ENTROPY = None
            SIBE_REGION_STATE_ENTROPY = None
            SIBE_REGION_LOGIT_STD = None
            SIBE_REGION_FEAT_NORM = None
            SIBE_ANCHOR_COS = None
            if region_logits is not None and getattr(cfg.MODEL, 'SIBE_REGION_LOSS', False):
                region_w_domain = None
                region_diag = None
                if len(region_logits) >= 7:
                    (lid_r, lsrc_r, ldom_r, region_w, region_rel,
                     region_w_domain, region_diag) = region_logits[:7]
                elif len(region_logits) == 5:
                    lid_r, lsrc_r, ldom_r, region_w, region_rel = region_logits
                else:
                    lid_r, lsrc_r, ldom_r, region_w = region_logits[:4]
                    region_rel = None
                temp = float(cfg.MODEL.SIBE_TEMP)
                if temp <= 0:
                    raise ValueError("MODEL.SIBE_TEMP must be > 0, got {}".format(temp))
                p_id = F.softmax(lid_r.detach().float() / temp, dim=-1)
                kl_s = F.kl_div(F.log_softmax(lsrc_r.float() / temp, dim=-1),
                                p_id, reduction='none').sum(dim=-1)
                # Normalise the region prior to mean 1, then apply the
                # per-sample, per-region state evidence q_regions.  The old
                # implementation broadcast a single global q_state, which
                # erased the differences in state evidence between regions.
                base_w = region_w.detach().float().view(1, -1)
                base_w = base_w / base_w.mean().clamp_min(1e-6)
                if q_regions is not None:
                    q_r = q_regions.detach().float()
                    SIBE_REGION_Q = q_r.mean(dim=0)
                elif q_state is not None:
                    q_r = q_state.detach().float().unsqueeze(1).expand_as(kl_s)
                else:
                    q_r = torch.ones_like(kl_s)
                w_s = base_w * q_r
                weighted_s = kl_s * w_s
                SIBE_REGION_STATE = weighted_s.mean()
                SIBE_REGION_STATE_PARTS = weighted_s.mean(dim=0).detach()
                state_weight = float(getattr(cfg.MODEL, 'SIBE_REGION_STATE_WEIGHT', 1.0))
                domain_weight = float(getattr(cfg.MODEL, 'SIBE_REGION_DOMAIN_WEIGHT', 0.0))
                SIBE_REGION_LOSS = state_weight * SIBE_REGION_STATE
                if (ldom_r is not None and
                        getattr(cfg.MODEL, 'SIBE_REGION_DOMAIN_LOSS', False)):
                    kl_d = F.kl_div(F.log_softmax(ldom_r.float() / temp, dim=-1),
                                    p_id, reduction='none').sum(dim=-1)
                    if region_w_domain is not None:
                        base_w_d = region_w_domain.detach().float().view(1, -1)
                        base_w_d = base_w_d / base_w_d.mean().clamp_min(1e-6)
                    else:
                        base_w_d = base_w
                    if q_domain is not None:
                        q_d = q_domain.detach().float().unsqueeze(1).expand_as(kl_d)
                    else:
                        q_d = torch.ones_like(kl_d)
                    SIBE_REGION_DOMAIN = (kl_d * base_w_d * q_d).mean()
                    SIBE_REGION_LOSS = SIBE_REGION_LOSS + domain_weight * SIBE_REGION_DOMAIN
                if getattr(cfg.MODEL, 'SIBE_REGION_ID_LOSS', False):
                    # Direct identity supervision prevents the region KL from
                    # being satisfied by uniformly uninformative region
                    # predictions.  Regions with higher identity reliability
                    # carry more of the classification loss.
                    n_regions = lid_r.shape[1]
                    target_r = target.view(-1, 1).expand(-1, n_regions)
                    log_prob = F.log_softmax(lid_r.float(), dim=-1)
                    nll = -log_prob.gather(
                        -1, target_r.unsqueeze(-1)).squeeze(-1)
                    if cfg.MODEL.IF_LABELSMOOTH == 'on':
                        part_ce = 0.9 * nll - 0.1 * log_prob.mean(dim=-1)
                    else:
                        part_ce = nll
                    if region_rel is not None:
                        rel = region_rel.detach().float()
                    else:
                        rel = torch.ones(n_regions, device=part_ce.device)
                    beta = (rel + 1e-6) / (rel.sum() + n_regions * 1e-6)
                    SIBE_REGION_ID = (part_ce * beta.unsqueeze(0)).sum(dim=1).mean()
                    SIBE_REGION_ID_PARTS = part_ce.detach().mean(dim=0)
                    loss = (cfg.MODEL.SIBE_REGION_ID_WEIGHT * SIBE_REGION_ID + loss)

                # Diagnostics: low KL is only meaningful together with the
                # identity/state prediction entropies and the region feature
                # scale.  Text-anchor similarity is computed in the model.
                with torch.no_grad():
                    SIBE_REGION_RAW_KL = kl_s.mean(dim=0).detach()
                    SIBE_REGION_ID_ENTROPY = -(
                        p_id * p_id.clamp_min(1e-8).log()).sum(dim=-1).mean(dim=0)
                    p_state = F.softmax(lsrc_r.detach().float() / temp, dim=-1)
                    SIBE_REGION_STATE_ENTROPY = -(
                        p_state * p_state.clamp_min(1e-8).log()).sum(dim=-1).mean(dim=0)
                    SIBE_REGION_LOGIT_STD = lid_r.detach().float().std(dim=-1).mean(dim=0)
                    if region_diag is not None:
                        SIBE_REGION_FEAT_NORM = region_diag.get('feat_norm')
                        SIBE_ANCHOR_COS = region_diag.get('anchor_cos')
                loss = cfg.MODEL.SIBE_REGION_WEIGHT * SIBE_REGION_LOSS + loss

            AIEL_RC = None
            AIEL_RC_DOMAIN = None
            AIEL_DIV = None
            AIEL_Q = None
            AIEL_NULL = None
            AIEL_RID = None
            AIEL_RID_PARTS = None
            AIEL_Q_STD = None
            AIEL_ALIGN = None
            AIEL_ORTH = None
            AIEL_STATE_CLS = None
            AIEL_STATE_DIR_STD = None
            if aiel is not None and getattr(cfg.MODEL, 'AIEL', False):
                if len(aiel) >= 10:
                    (lid_k, lsrc_k, ldom_k, q_k, rel_k, attn_k,
                     slots_norm, walk_probe, ride_probe, rid_logits) = aiel[:10]
                else:
                    lid_k, lsrc_k, ldom_k, q_k, rel_k, attn_k = aiel[:6]
                    slots_norm = walk_probe = ride_probe = rid_logits = None
                z_global = aiel[11] if len(aiel) >= 12 else None
                transport = aiel[12] if len(aiel) >= 13 else None
                slot_rel = aiel[13] if len(aiel) >= 14 else rel_k
                domain_sens = aiel[14] if len(aiel) >= 15 else None
                slot_roles = list(getattr(cfg.MODEL, 'AIEL_SLOT_ROLES', []))
                role_mask_id = None
                role_mask_state = None
                if slot_roles:
                    if q_k is None:
                        raise ValueError(
                            "AIEL_SLOT_ROLES requires AIEL query slots")
                    if len(slot_roles) != q_k.shape[1]:
                        raise ValueError(
                            "AIEL_SLOT_ROLES has {} entries, expected {}".format(
                                len(slot_roles), q_k.shape[1]))
                    if any(r not in ('id', 'state', 'null') for r in slot_roles):
                        raise ValueError(
                            "AIEL_SLOT_ROLES entries must be id/state/null")
                    role_mask_id = torch.tensor(
                        [1.0 if r == 'id' else 0.0 for r in slot_roles],
                        device=q_k.device)
                    role_mask_state = torch.tensor(
                        [1.0 if r == 'state' else 0.0 for r in slot_roles],
                        device=q_k.device)
                AIEL_ORTH = None
                AIEL_SLOT_STATE = None
                AIEL_SLOT_DOMAIN = None
                AIEL_OT_ROW = None
                AIEL_OT_COL = None
                AIEL_OT_ENT = None
                AIEL_OT_KEEP = None
                AIEL_OT_EFF = None
                AIEL_GRAD_RATIO = None
                AIEL_STATE_DIR_STD = None
                if len(aiel) >= 17 and aiel[16] is not None:
                    AIEL_STATE_DIR_STD = aiel[16].detach()
                temp_a = float(getattr(cfg.MODEL, 'SIBE_TEMP', 1.0))
                if temp_a <= 0:
                    raise ValueError("MODEL.SIBE_TEMP must be > 0, got {}".format(temp_a))
                p_id_k = F.softmax(lid_k.detach().float() / temp_a, dim=-1)
                kl_s_k = F.kl_div(
                    F.log_softmax(lsrc_k.float() / temp_a, dim=-1),
                    p_id_k, reduction='none').sum(dim=-1)
                if q_k is not None:
                    w_k = q_k.detach().float()
                    AIEL_Q = w_k.mean(dim=0)
                else:
                    w_k = torch.ones_like(kl_s_k)
                # Query-wise reliability calibration: q_k * (1 - R_k).
                w_k = w_k * (1.0 - rel_k.detach().float().view(1, -1))
                w_k = w_k / w_k.mean().clamp_min(1e-6)
                AIEL_RC = (kl_s_k * w_k).mean()
                loss = cfg.MODEL.AIEL_RC_WEIGHT * AIEL_RC + loss
                if (ldom_k is not None and
                        float(getattr(cfg.MODEL, 'AIEL_DOMAIN_WEIGHT', 0.0)) > 0):
                    kl_d_k = F.kl_div(
                        F.log_softmax(ldom_k.float() / temp_a, dim=-1),
                        p_id_k, reduction='none').sum(dim=-1)
                    w_dk = q_k.detach().float() if q_k is not None else torch.ones_like(kl_d_k)
                    w_dk = w_dk * (1.0 - rel_k.detach().float().view(1, -1))
                    w_dk = w_dk / w_dk.mean().clamp_min(1e-6)
                    AIEL_RC_DOMAIN = (kl_d_k * w_dk).mean()
                    loss = cfg.MODEL.AIEL_DOMAIN_WEIGHT * AIEL_RC_DOMAIN + loss
                if (float(getattr(cfg.MODEL, 'AIEL_DIVERSITY_WEIGHT', 0.0)) > 0 and
                        attn_k is not None):
                    attn_n = attn_k.float()
                    attn_n = attn_n / attn_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    sim = attn_n @ attn_n.transpose(1, 2)
                    n_q = sim.shape[-1]
                    eye = torch.eye(n_q, device=sim.device).unsqueeze(0)
                    margin = float(getattr(cfg.MODEL, 'AIEL_DIV_MARGIN', 0.3))
                    overlap = (sim - margin).clamp_min(0.0) * (1.0 - eye)
                    AIEL_DIV = (overlap ** 2).sum() / (
                        sim.shape[0] * n_q * max(n_q - 1, 1))
                    loss = cfg.MODEL.AIEL_DIVERSITY_WEIGHT * AIEL_DIV + loss

                # Semantic null-space projection on the pure state probes:
                # cos^2(R_k, T_walk) + cos^2(R_k, T_ride), weighted by q_k.
                # This path is differentiable through R_k (q_k is detached),
                # so the gradient reaches the query cross-attention.
                null_weight = float(getattr(cfg.MODEL, 'AIEL_NULL_WEIGHT', 0.0))
                if (null_weight > 0 and slots_norm is not None and
                        walk_probe is not None and ride_probe is not None):
                    cos_w = (slots_norm * walk_probe).sum(dim=-1)
                    cos_r = (slots_norm * ride_probe).sum(dim=-1)
                    if q_k is not None:
                        w_null = q_k.detach().float()
                    else:
                        w_null = torch.ones_like(cos_w)
                    if role_mask_state is not None:
                        # Only state-role slots should be pushed away from the
                        # walk/ride semantics; identity slots must keep the
                        # body-shape and clothing cues they need.
                        w_null = w_null * role_mask_state.view(1, -1)
                    w_null = w_null / w_null.mean().clamp_min(1e-6)
                    AIEL_NULL = (w_null * (cos_w.pow(2) + cos_r.pow(2))).mean()
                    loss = null_weight * AIEL_NULL + loss

                # Lightweight per-query identity supervision.
                rid_weight = float(getattr(cfg.MODEL, 'AIEL_REGION_ID_WEIGHT', 0.0))
                if rid_weight > 0 and rid_logits is not None:
                    n_b, n_k, n_c = rid_logits.shape
                    target_k = target.view(-1, 1).expand(-1, n_k).reshape(-1)
                    logp = F.log_softmax(rid_logits.float(), dim=-1).reshape(
                        n_b * n_k, n_c)
                    nll = -logp.gather(
                        -1, target_k.unsqueeze(-1)).squeeze(-1)
                    if cfg.MODEL.IF_LABELSMOOTH == 'on':
                        ce_k = 0.9 * nll - 0.1 * logp.mean(dim=-1)
                    else:
                        ce_k = nll
                    if role_mask_id is not None:
                        # Identity supervision only on identity-role slots.
                        ce_k2 = ce_k.view(n_b, n_k)
                        m = role_mask_id.view(1, -1)
                        AIEL_RID = (ce_k2 * m).sum(dim=-1).mean() / max(
                            float(role_mask_id.sum()), 1.0)
                    else:
                        AIEL_RID = ce_k.mean()
                    AIEL_RID_PARTS = ce_k.view(n_b, n_k).mean(dim=0).detach()
                    loss = rid_weight * AIEL_RID + loss

                if q_k is not None:
                    AIEL_Q_STD = q_k.detach().std(dim=1).mean()

                align_weight = float(getattr(cfg.MODEL, 'AIEL_ALIGN_WEIGHT', 0.0))
                if (align_weight > 0 and slots_norm is not None and
                        z_global is not None):
                    cos_align = (slots_norm * z_global.unsqueeze(1)).sum(dim=-1)
                    if role_mask_id is not None:
                        sel = role_mask_id.bool()
                        if bool(sel.any()):
                            cos_align = cos_align[:, sel]
                            AIEL_ALIGN = (1.0 - cos_align).mean()
                            loss = align_weight * AIEL_ALIGN + loss
                    else:
                        AIEL_ALIGN = (1.0 - cos_align).mean()
                        loss = align_weight * AIEL_ALIGN + loss

                # Decorrelate identity-role and state-role evidence so the
                # state slot cannot leak its content into the identity slots.
                orth_weight = float(getattr(cfg.MODEL, 'AIEL_ORTH_WEIGHT', 0.0))
                if (orth_weight > 0 and slots_norm is not None and
                        role_mask_id is not None and
                        float(role_mask_id.sum()) > 0 and
                        float(role_mask_state.sum()) > 0):
                    z_id = slots_norm[:, role_mask_id.bool()]
                    z_st = slots_norm[:, role_mask_state.bool()]
                    gram = torch.einsum('bid,bjd->bij', z_id, z_st)
                    AIEL_ORTH = (gram ** 2).mean()
                    loss = orth_weight * AIEL_ORTH + loss

                # State-role slots model the native state semantics, so the
                # identity slots do not have to encode them.
                AIEL_STATE_CLS = None
                state_cls_weight = float(
                    getattr(cfg.MODEL, 'AIEL_STATE_SLOT_WEIGHT', 0.0))
                if (state_cls_weight > 0 and slots_norm is not None and
                        role_mask_state is not None and
                        float(role_mask_state.sum()) > 0 and
                        walk_probe is not None and ride_probe is not None):
                    temp_sc = float(getattr(
                        cfg.MODEL, 'AIEL_STATE_SLOT_TEMP', 0.07))
                    if temp_sc <= 0:
                        raise ValueError(
                            "MODEL.AIEL_STATE_SLOT_TEMP must be > 0")
                    # walk_probe / ride_probe: [1,1,D] normalised.
                    logit_walk = (slots_norm * walk_probe).sum(dim=-1) / temp_sc
                    logit_ride = (slots_norm * ride_probe).sum(dim=-1) / temp_sc
                    logits_state = torch.stack([logit_walk, logit_ride], dim=-1)
                    native_idx = 0 if cfg.MODEL.NATIVE_STATE == 'walk' else 1
                    n_b, n_k = logits_state.shape[:2]
                    target_sc = torch.full(
                        (n_b, n_k), native_idx, dtype=torch.long,
                        device=logits_state.device)
                    ce_sc = F.cross_entropy(
                        logits_state.reshape(n_b * n_k, 2),
                        target_sc.reshape(-1), reduction='none').view(n_b, n_k)
                    m = role_mask_state.view(1, -1)
                    AIEL_STATE_CLS = (ce_sc * m).sum(dim=-1).mean() / max(
                        float(role_mask_state.sum()), 1.0)
                    loss = state_cls_weight * AIEL_STATE_CLS + loss

                # Slot-wise RC-SIBE: state evidence is slot-specific, domain
                # evidence is sample-level (never the state q).
                slot_sibe = bool(getattr(cfg.MODEL, 'AIEL_SLOT_SIBE', False))
                if slot_sibe and q_k is not None:
                    # Slot-level temperature is decoupled from MODEL.SIBE_TEMP:
                    # the base RC-SIBE term stays at its original scale while
                    # tau_s sharpens only the slot-level identity target.
                    temp_s = float(getattr(cfg.MODEL, 'AIEL_SLOT_TEMP', temp_a))
                    if temp_s <= 0:
                        raise ValueError(
                            "MODEL.AIEL_SLOT_TEMP must be > 0, got {}".format(temp_s))
                    if temp_s == temp_a:
                        p_id_s, kl_s_s = p_id_k, kl_s_k
                    else:
                        p_id_s = F.softmax(lid_k.detach().float() / temp_s, dim=-1)
                        kl_s_s = F.kl_div(
                            F.log_softmax(lsrc_k.float() / temp_s, dim=-1),
                            p_id_s, reduction='none').sum(dim=-1)
                    rel_s = slot_rel.detach().float().view(1, -1)
                    prior_s = 1.0 - rel_s
                    prior_s = prior_s / prior_s.mean().clamp_min(1e-6)
                    # Keep the absolute level of the state gate q: batches
                    # with weak state evidence should receive a weaker
                    # constraint, which normalising the full product erased.
                    w_s = q_k.detach().float() * prior_s
                    AIEL_SLOT_STATE = (kl_s_s * w_s).mean()
                    loss = (float(cfg.MODEL.AIEL_SLOT_STATE_WEIGHT) *
                            AIEL_SLOT_STATE + loss)
                    if ldom_k is not None:
                        kl_d_k = F.kl_div(
                            F.log_softmax(ldom_k.float() / temp_s, dim=-1),
                            p_id_s, reduction='none').sum(dim=-1)
                        if q_domain is not None:
                            qd = q_domain.detach().float().unsqueeze(1)
                        else:
                            qd = torch.ones_like(kl_d_k)
                        ds = (domain_sens.detach().float().view(1, -1)
                              if domain_sens is not None else 1.0)
                        prior_d = ds * (1.0 - rel_s)
                        prior_d = prior_d / prior_d.mean().clamp_min(1e-6)
                        w_d = qd * prior_d
                        AIEL_SLOT_DOMAIN = (kl_d_k * w_d).mean()
                        loss = (float(cfg.MODEL.AIEL_SLOT_DOMAIN_WEIGHT) *
                                AIEL_SLOT_DOMAIN + loss)

                if transport is not None:
                    n_rows = transport.shape[1]
                    n_patch = transport.shape[-1]
                    dust = float(getattr(
                        cfg.MODEL, 'AIEL_DUSTBIN_MASS', 0.0))
                    k_slots = int(getattr(
                        cfg.MODEL, 'AIEL_NUM_QUERIES', n_rows))
                    # Slot-side dustbin: the transport has K+1 rows, with the
                    # reject row carrying rho and every evidence row
                    # (1-rho)/K.  Without a dustbin every row carries 1/K.
                    if dust > 0 and n_rows == k_slots + 1:
                        row_target = torch.cat([
                            torch.full((k_slots,), (1.0 - dust) / k_slots,
                                       device=transport.device,
                                       dtype=transport.dtype),
                            transport.new_tensor([dust])])
                    else:
                        row_target = torch.full(
                            (n_rows,), 1.0 / n_rows,
                            device=transport.device,
                            dtype=transport.dtype)
                    col_target = torch.full(
                        (n_patch,), 1.0 / n_patch,
                        device=transport.device, dtype=transport.dtype)
                    row_err = (transport.sum(dim=-1) - row_target).abs().mean()
                    col_err = (transport.sum(dim=-2) - col_target).abs().mean()
                    p_valid = transport[:, :k_slots]
                    AIEL_OT_KEEP = p_valid.sum(dim=-1).mean()
                    a_norm = p_valid / p_valid.sum(
                        dim=-1, keepdim=True).clamp_min(1e-6)
                    # Inverse participation ratio: how many patches each slot
                    # effectively uses (128 = uniform, 1 = one patch).
                    AIEL_OT_EFF = (1.0 / a_norm.pow(2).sum(dim=-1).clamp_min(1e-12)
                                   ).mean()
                    p_safe = transport.clamp_min(1e-12)
                    AIEL_OT_ROW = row_err.detach()
                    AIEL_OT_COL = col_err.detach()
                    AIEL_OT_ENT = (-(p_safe * p_safe.log()).sum(dim=-1)
                                   ).mean().detach()

                # Gradient diagnostic: is Slot-SIBE actually influencing the
                # shared trunk compared with the ReID objective?  Computed on
                # the shared ViT token output, every AIEL_GRAD_DIAG_PERIOD
                # iterations (0 disables it), never on every step.
                AIEL_GRAD_RATIO = None
                grad_period = int(getattr(
                    cfg.MODEL, 'AIEL_GRAD_DIAG_PERIOD', 0))
                if (grad_period > 0 and AIEL_SLOT_STATE is not None and
                        aiel is not None and len(aiel) >= 16):
                    if loss_func._diag_step % grad_period == 0:
                        raw_tokens = aiel[15]
                        try:
                            sst_term = (float(cfg.MODEL.AIEL_SLOT_STATE_WEIGHT) *
                                        AIEL_SLOT_STATE)
                            g_sst = torch.autograd.grad(
                                sst_term, raw_tokens, retain_graph=True,
                                allow_unused=True)[0]
                            g_reid = torch.autograd.grad(
                                BASE_REID_LOSS, raw_tokens, retain_graph=True,
                                allow_unused=True)[0]
                            if g_sst is not None and g_reid is not None:
                                AIEL_GRAD_RATIO = float(
                                    g_sst.norm() /
                                    (g_reid.norm() + 1e-8))
                        except RuntimeError:
                            AIEL_GRAD_RATIO = None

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
                'sibe_state': None if SIBE_STATE_LOSS is None else float(SIBE_STATE_LOSS.detach()),
                'sibe_domain': None if SIBE_DOMAIN_LOSS is None else float(SIBE_DOMAIN_LOSS.detach()),
                'sibe_q': None if q_state is None else float(q_state.detach().mean()),
                'sibe_qd': None if q_domain is None else float(q_domain.detach().mean()),
                'sibe_region': None if SIBE_REGION_LOSS is None else float(SIBE_REGION_LOSS.detach()),
                'sibe_region_state': None if SIBE_REGION_STATE is None else float(SIBE_REGION_STATE.detach()),
                'sibe_region_domain': None if SIBE_REGION_DOMAIN is None else float(SIBE_REGION_DOMAIN.detach()),
                'sibe_region_id': None if SIBE_REGION_ID is None else float(SIBE_REGION_ID.detach()),
                'perturb_kl': None if PERTURB_KL_LOSS is None else float(PERTURB_KL_LOSS.detach()),
                'aiel_rc': None if AIEL_RC is None else float(AIEL_RC.detach()),
                'aiel_rc_domain': None if AIEL_RC_DOMAIN is None else float(AIEL_RC_DOMAIN.detach()),
                'aiel_div': None if AIEL_DIV is None else float(AIEL_DIV.detach()),
                'aiel_null': None if AIEL_NULL is None else float(AIEL_NULL.detach()),
                'aiel_rid': None if AIEL_RID is None else float(AIEL_RID.detach()),
                'aiel_q_std': None if AIEL_Q_STD is None else float(AIEL_Q_STD),
                'aiel_align': None if AIEL_ALIGN is None else float(AIEL_ALIGN.detach()),
                'aiel_orth': None if AIEL_ORTH is None else float(AIEL_ORTH.detach()),
                'aiel_state_cls': None if AIEL_STATE_CLS is None else float(AIEL_STATE_CLS.detach()),
                'aiel_slot_state': None if AIEL_SLOT_STATE is None else float(AIEL_SLOT_STATE.detach()),
                'aiel_slot_domain': None if AIEL_SLOT_DOMAIN is None else float(AIEL_SLOT_DOMAIN.detach()),
                'ot_row_err': None if AIEL_OT_ROW is None else float(AIEL_OT_ROW),
                'ot_col_err': None if AIEL_OT_COL is None else float(AIEL_OT_COL),
                'ot_entropy': None if AIEL_OT_ENT is None else float(AIEL_OT_ENT),
                'ot_keep': None if AIEL_OT_KEEP is None else float(AIEL_OT_KEEP),
                'ot_eff': None if AIEL_OT_EFF is None else float(AIEL_OT_EFF),
                'aiel_grad_ratio': (None if AIEL_GRAD_RATIO is None
                                    else float(AIEL_GRAD_RATIO)),
                'aiel_state_dir_std': (None if AIEL_STATE_DIR_STD is None
                                       else float(AIEL_STATE_DIR_STD)),
            }
            if AIEL_RID_PARTS is not None:
                for k, val in enumerate(AIEL_RID_PARTS.tolist()):
                    loss_func.last_losses['aiel_rid_k{}'.format(k)] = val
            if AIEL_Q is not None:
                for k, val in enumerate(AIEL_Q.tolist()):
                    loss_func.last_losses['aiel_q_k{}'.format(k)] = val
            if SIBE_REGION_ID_PARTS is not None:
                for r, val in enumerate(SIBE_REGION_ID_PARTS.tolist()):
                    loss_func.last_losses['sibe_id_r{}'.format(r)] = val
            region_series = (
                ('sibe_rawkl_r', SIBE_REGION_RAW_KL),
                ('sibe_ident_r', SIBE_REGION_ID_ENTROPY),
                ('sibe_stent_r', SIBE_REGION_STATE_ENTROPY),
                ('sibe_logitstd_r', SIBE_REGION_LOGIT_STD),
                ('sibe_norm_r', SIBE_REGION_FEAT_NORM),
            )
            for name, values in region_series:
                if values is not None:
                    for r, val in enumerate(values.tolist()):
                        loss_func.last_losses['{}{}'.format(name, r)] = val
            if SIBE_ANCHOR_COS is not None:
                loss_func.last_losses['sibe_anchor_cos'] = float(SIBE_ANCHOR_COS)
            if SIBE_REGION_Q is not None:
                for r, val in enumerate(SIBE_REGION_Q.tolist()):
                    loss_func.last_losses['sibe_q_r{}'.format(r)] = val
            if SIBE_REGION_STATE_PARTS is not None:
                for r, val in enumerate(SIBE_REGION_STATE_PARTS.tolist()):
                    loss_func.last_losses['sibe_reg_r{}'.format(r)] = val

            return loss
    else:
        print('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func, center_criterion