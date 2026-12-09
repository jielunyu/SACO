import logging
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
from torch.nn import functional as F
from loss.make_loss import perturb_kl_loss

def do_train_stage2(cfg,
             model,
             center_criterion,
             train_loader_stage2,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_query, local_rank):
    log_period = cfg.SOLVER.STAGE2.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.STAGE2.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.STAGE2.EVAL_PERIOD
    instance = cfg.DATALOADER.NUM_INSTANCE

    device = "cuda"
    epochs = cfg.SOLVER.STAGE2.MAX_EPOCHS

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()
    
    # train
    import time
    from datetime import timedelta
    all_start_time = time.monotonic()

    # The model pre-computes the frozen ID-only (and, when enabled, the
    # source-bias) text anchors once before the epoch loop.
    core_model = model.module if hasattr(model, 'module') else model
    core_model.cache_text_features()
    anchor_diag = getattr(core_model, 'anchor_diag', None)
    if anchor_diag:
        # If variation_ratio is close to zero the ID->source text shift is a
        # common direction across identities and the slot KL cannot see
        # state bias even when the visual feature is strongly state-dependent.
        logger.info(
            "ANCHOR DIAG | variation_ratio={:.4f} | id_src_cosine={:.4f} | "
            "centered_delta_norm={:.4f}".format(
                anchor_diag['variation_ratio'], anchor_diag['cosine'],
                anchor_diag['centered_delta_norm']))
    if cfg.MODEL.AIEL and getattr(cfg.MODEL, 'AIEL_DATA_INIT', False):
        # Skip the data-dependent init only when Stage 2 resumes from a
        # checkpoint: that checkpoint already contains the trained queries.
        # A fresh Stage 2 (run right after Stage 1) must still initialise
        # them, which is why the default START_EPOCH=1 cannot be used here.
        resume_weight = str(getattr(
            cfg.SOLVER.STAGE2, 'RESUME_WEIGHT', '') or '')
        force_init = bool(getattr(cfg.MODEL, 'AIEL_DATA_INIT_FORCE', False))
        if resume_weight and not force_init:
            logger.info(
                "Skipping AIEL query data-init: Stage 2 resumes from {} "
                "(set MODEL.AIEL_DATA_INIT_FORCE=True to override)"
                .format(resume_weight))
        else:
            core_model.init_aiel_queries_from_loader(
                train_loader_stage2, device,
                int(getattr(cfg.MODEL, 'AIEL_DATA_INIT_BATCHES', 4)))
            logger.info("AIEL queries initialised from {} training batches "
                        "(mode={})".format(
                            int(getattr(cfg.MODEL, 'AIEL_DATA_INIT_BATCHES', 4)),
                            getattr(cfg.MODEL, 'AIEL_DATA_INIT_MODE', 'bands')))
    if cfg.MODEL.SCNI:
        logger.info(
            "SCNI ON | native={} | source text='{}' | lambda_scni={} | temp={}".format(
                cfg.MODEL.NATIVE_STATE,
                cfg.MODEL.STATE_WALK_TEXT if cfg.MODEL.NATIVE_STATE == 'walk' else cfg.MODEL.STATE_RIDE_TEXT,
                cfg.MODEL.SCNI_LOSS_WEIGHT, cfg.MODEL.SCNI_TEMP))
    if cfg.MODEL.SCIES:
        s = core_model.image_encoder.scies_summary()
        logger.info(
            "SCIEA ON | mode={} | p_max={} | strength={} | apply_prob={} | "
            "warmup={} | ramp={} | mean_prob={:.4f} | by_region={} | "
            "state_sensitivity={}".format(
                s['mode'], s['p_max'], s['strength'], s['apply_prob'],
                s['warmup_epochs'], s['ramp_epochs'], s['mean_prob'],
                ['{:.3f}'.format(v) for v in s['prob_by_region']],
                ['{:.3f}'.format(v) for v in s['state_sensitivity']]))
    if cfg.MODEL.PERTURB_STREAM:
        logger.info(
            "PSAC ON | twin-stream | lambda_kl={} | kl_temp={}".format(
                cfg.MODEL.PERTURB_KL_WEIGHT, cfg.MODEL.PERTURB_KL_TEMP))
    if cfg.MODEL.SIBE:
        logger.info(
            "SIBE ON | lambda_sibe={} | temp={} | domain='{}' | use_q={} | "
            "q_center={} | q_temp={} | factorized={} | state_w={} | domain_w={} | "
            "patch_shuffle={} | shuffle_th={}".format(
                cfg.MODEL.SIBE_LOSS_WEIGHT, cfg.MODEL.SIBE_TEMP,
                cfg.MODEL.SIBE_DOMAIN_TEXT, cfg.MODEL.SIBE_USE_Q,
                cfg.MODEL.SIBE_Q_CENTER, cfg.MODEL.SIBE_Q_TEMP,
                cfg.MODEL.SIBE_FACTORIZED, cfg.MODEL.SIBE_STATE_WEIGHT,
                cfg.MODEL.SIBE_DOMAIN_WEIGHT, cfg.MODEL.SIBE_PATCH_SHUFFLE,
                cfg.MODEL.SIBE_SHUFFLE_Q_THRESHOLD))

    start_epoch = int(getattr(cfg.SOLVER.STAGE2, 'START_EPOCH', 1))
    if start_epoch > 1:
        # advance the LR schedule as if the skipped epochs had run
        for _ in range(start_epoch - 1):
            scheduler.step()
        logger.info("Resuming Stage 2 at epoch {} (scheduler advanced {} steps)".format(
            start_epoch, start_epoch - 1))

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()

        scheduler.step()

        if cfg.MODEL.SCIES:
            core_model.image_encoder.set_scies_epoch(epoch)

        model.train()
        for n_iter, batch in enumerate(train_loader_stage2):
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            if len(batch) == 5:
                img, img_weak, vid, target_cam, target_view = batch
            else:
                img, vid, target_cam, target_view = batch
                img_weak = None
            img = img.to(device)
            if img_weak is not None:
                img_weak = img_weak.to(device)
            target = vid.to(device)
            if cfg.MODEL.SIE_CAMERA:
                target_cam = target_cam.to(device)
            else: 
                target_cam = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            if cfg.MODEL.PERTURB_STREAM:
                with amp.autocast(enabled=True):
                    score, feat, image_features, logits_id, logits_src, _, _, _, _ = model(
                        x=img, label=target, cam_label=target_cam,
                        view_label=target_view, perturb=False, x_weak=img_weak)
                    logits = logits_id
                    loss = loss_fn(score, feat, target, target_cam, logits_id, logits_src)
                # Back-propagate the clean objective first so its graph is freed
                # before the perturbed stream allocates a second forward graph.
                scaler.scale(loss).backward()

                with amp.autocast(enabled=True):
                    _, _, _, logits_perturb, _, _, _, _, _ = model(
                        x=img, label=target, cam_label=target_cam,
                        view_label=target_view, perturb=True, x_weak=img_weak)
                kl_loss = perturb_kl_loss(logits_id, logits_perturb,
                                          cfg.MODEL.PERTURB_KL_TEMP)
                loss_fn.last_losses['perturb_kl'] = float(kl_loss.detach())
                scaler.scale(cfg.MODEL.PERTURB_KL_WEIGHT * kl_loss).backward()
            else:
                with amp.autocast(enabled=True):
                    score, feat, image_features, logits_id, logits_src, logits_domain, sibe_weights, region_logits, aiel = model(
                        x=img, label=target, cam_label=target_cam,
                        view_label=target_view, x_weak=img_weak)
                    logits = logits_id
                    loss = loss_fn(score, feat, target, target_cam, logits_id, logits_src,
                                   None, sibe_weights, logits_domain, region_logits, aiel)
                scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()

            acc = (logits.max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img.shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                parts = getattr(loss_fn, 'last_losses', {})
                def _fmt(key):
                    val = parts.get(key, None)
                    return 'n/a' if val is None else '{:.3f}'.format(val)
                def _fmt6(key):
                    val = parts.get(key, None)
                    return 'n/a' if val is None else '{:.6f}'.format(val)
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, "
                            "L_id: {}, L_tri: {}, L_i2t: {}, L_scni: {}, L_sibe: {}, "
                            "L_sibes: {}, L_sibed: {}, L_reg: {}, "
                            "L_reg_r: {}/{}/{}, L_regid: {}, id_r: {}/{}/{}, "
                            "L_aiel: {}, L_adiv: {}, L_anull: {}, L_aalign: {}, L_aorth: {}, L_ascls: {}, L_arid: {}, q_std: {}, "
                            "L_sst: {}, L_sdm: {}, ot_r/c/k/H: {:.4f}/{:.4f}/{:.3f}/{:.3f}, "
                            "ot_eff: {}, G_sst: {}, S_dir: {}, "
                            "q_k: {}/{}/{}/{}, "
                            "q: {}, q_r: {}/{}/{}, qd: {}, "
                            "L_kl: {}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader_stage2),
                                    loss_meter.avg, acc_meter.avg,
                                    _fmt('id'), _fmt('triplet'), _fmt('i2t'), _fmt('scni'),
                                    _fmt('sibe'), _fmt('sibe_state'), _fmt('sibe_domain'),
                                    _fmt('sibe_region'),
                                    _fmt('sibe_reg_r0'), _fmt('sibe_reg_r1'), _fmt('sibe_reg_r2'),
                                    _fmt('sibe_region_id'),
                                    _fmt('sibe_id_r0'), _fmt('sibe_id_r1'), _fmt('sibe_id_r2'),
                                    _fmt('aiel_rc'), _fmt('aiel_div'),
                                    _fmt('aiel_null'), _fmt('aiel_align'),
                                    _fmt('aiel_orth'),
                                    _fmt('aiel_state_cls'),
                                    _fmt('aiel_rid'), _fmt('aiel_q_std'),
                                    _fmt('aiel_slot_state'),
                                    _fmt('aiel_slot_domain'),
                                    (parts.get('ot_row_err') or 0.0),
                                    (parts.get('ot_col_err') or 0.0),
                                    (parts.get('ot_keep') or 0.0),
                                    (parts.get('ot_entropy') or 0.0),
                                    _fmt('ot_eff'), _fmt6('aiel_grad_ratio'),
                                    _fmt6('aiel_state_dir_std'),
                                    _fmt('aiel_q_k0'), _fmt('aiel_q_k1'),
                                    _fmt('aiel_q_k2'), _fmt('aiel_q_k3'),
                                    _fmt('sibe_q'),
                                    _fmt('sibe_q_r0'), _fmt('sibe_q_r1'), _fmt('sibe_q_r2'),
                                    _fmt('sibe_qd'),
                                    _fmt('perturb_kl'), scheduler.get_lr()[0]))
                logger.info(
                    "REGION DIAG | raw_kl: {}/{}/{} | w_kl: {}/{}/{} | "
                    "id_H: {}/{}/{} | st_H: {}/{}/{} | "
                    "logit_std: {}/{}/{} | feat_norm: {}/{}/{} | anchor_cos: {}"
                    .format(
                        _fmt6('sibe_rawkl_r0'), _fmt6('sibe_rawkl_r1'), _fmt6('sibe_rawkl_r2'),
                        _fmt6('sibe_reg_r0'), _fmt6('sibe_reg_r1'), _fmt6('sibe_reg_r2'),
                        _fmt6('sibe_ident_r0'), _fmt6('sibe_ident_r1'), _fmt6('sibe_ident_r2'),
                        _fmt6('sibe_stent_r0'), _fmt6('sibe_stent_r1'), _fmt6('sibe_stent_r2'),
                        _fmt6('sibe_logitstd_r0'), _fmt6('sibe_logitstd_r1'), _fmt6('sibe_logitstd_r2'),
                        _fmt6('sibe_norm_r0'), _fmt6('sibe_norm_r1'), _fmt6('sibe_norm_r2'),
                        _fmt6('sibe_anchor_cos')))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader_stage2.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                        with torch.no_grad():
                            img = img.to(device)
                            if cfg.MODEL.SIE_CAMERA:
                                camids = camids.to(device)
                            else: 
                                camids = None
                            if cfg.MODEL.SIE_VIEW:
                                target_view = target_view.to(device)
                            else: 
                                target_view = None
                            feat = model(img, cam_label=camids, view_label=target_view)
                            evaluator.update((feat, vid, camid))
                    cmc, mAP, _, _, _, _, _ = evaluator.compute()
                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    torch.cuda.empty_cache()
            else:
                model.eval()
                for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                    with torch.no_grad():
                        img = img.to(device)
                        if cfg.MODEL.SIE_CAMERA:
                            camids = camids.to(device)
                        else: 
                            camids = None
                        if cfg.MODEL.SIE_VIEW:
                            target_view = target_view.to(device)
                        else: 
                            target_view = None
                        feat = model(img, cam_label=camids, view_label=target_view)
                        evaluator.update((feat, vid, camid))
                cmc, mAP, _, _, _, _, _ = evaluator.compute()
                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("mAP: {:.1%}".format(mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                torch.cuda.empty_cache()

    all_end_time = time.monotonic()
    total_time = timedelta(seconds=all_end_time - all_start_time)
    logger.info("Total running time: {}".format(total_time))
    print(cfg.OUTPUT_DIR)

def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)

    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []

    for n_iter, (img, pid, camid, camids, target_view, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            img = img.to(device)
            if cfg.MODEL.SIE_CAMERA:
                camids = camids.to(device)
            else: 
                camids = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            feat = model(img, cam_label=camids, view_label=target_view)
            evaluator.update((feat, pid, camid))
            img_path_list.extend(imgpath)


    cmc, mAP, _, _, _, _, _ = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    return cmc[0], cmc[4]