"""Diagnostics for the twin-stream PSAC objective.

Loads a checkpoint, runs one clean and one perturbed forward on the same batch,
and reports:
  - KL(sg(P_clean) || P_perturb) at several temperatures
  - top-1 agreement between the two streams
  - clean/perturbed CE and feature cosine
  - gradient norm of the KL w.r.t. the image encoder, relative to the clean CE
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
from loss.make_loss import make_loss


def main():
    parser = argparse.ArgumentParser(description='PSAC twin-stream diagnostics')
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--num_batches', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.defrost()
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.freeze()

    loader, _, _, _, num_classes, camera_num, view_num = make_dataloader(cfg)
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num,
                       view_num=view_num).cuda()
    model.load_param(args.weight)
    model.train()
    enc = model.image_encoder
    enc.set_scies_epoch(10 ** 6)   # force the post-warm-up schedule

    img, vid, _, _ = next(iter(loader))
    img = img[:args.batch_size].cuda()
    vid = vid[:args.batch_size].cuda()

    with torch.cuda.amp.autocast(enabled=True):
        score_c, feat_c, z_c, lid_c, _ = model(x=img, label=vid, perturb=False)
        score_p, feat_p, z_p, lid_p, _ = model(x=img, label=vid, perturb=True)

    # The training objective uses the image-text (retrieval) head, which is
    # much more sensitive to the visual perturbation than the classifier head.
    logits_c = lid_c.float()
    logits_p = lid_p.float()
    top1 = (logits_c.argmax(1) == logits_p.argmax(1)).float().mean().item()
    cos = F.cosine_similarity(z_c.float(), z_p.float(), dim=-1)

    print('top1 agreement        : {:.4f}'.format(top1))
    print('clean/perturb feat cos: {:.4f}'.format(cos.mean().item()))
    print('CE clean              : {:.4f}'.format(F.cross_entropy(logits_c, vid).item()))
    print('CE perturb            : {:.4f}'.format(F.cross_entropy(logits_p, vid).item()))
    print('')
    print('%6s %12s %12s %12s' % ('T', 'KL mean', 'KL median', 'KL<1e-4 %'))
    for T in (1.0, 2.0, 5.0, 10.0, 20.0):
        p = F.softmax(logits_c.detach() / T, 1)
        logq = F.log_softmax(logits_p / T, 1)
        kl = F.kl_div(logq, p, reduction='none').sum(1)
        print('%6.1f %12.4e %12.4e %12.1f' % (
            T, kl.mean(), kl.median(), 100 * (kl < 1e-4).float().mean()))

    # Gradient drive of the KL on the shared image encoder, relative to the
    # clean classifier CE.
    T = float(cfg.MODEL.PERTURB_KL_TEMP)
    p_clean = F.softmax(logits_c.detach() / T, 1)
    L_kl = F.kl_div(F.log_softmax(logits_p / T, 1), p_clean, reduction='batchmean')
    loss_fn, _ = make_loss(cfg, num_classes=num_classes)
    L_clean = loss_fn([s.float() for s in score_c], [f.float() for f in feat_c],
                      vid, None, lid_c.float(), None)
    params = [p for p in enc.parameters() if p.requires_grad]
    g_clean = torch.autograd.grad(L_clean, params, retain_graph=True, allow_unused=True)
    g_kl = torch.autograd.grad(L_kl, params, retain_graph=True, allow_unused=True)

    def norm(gs):
        return float(sum(g.norm().item() ** 2 for g in gs if g is not None) ** 0.5)

    n_clean, n_kl = norm(g_clean), norm(g_kl)
    print('')
    print('lambda_kl={} temp={}'.format(cfg.MODEL.PERTURB_KL_WEIGHT, T))
    print('||dL_clean/dtheta||   : {:.4f}'.format(n_clean))
    print('||dL_kl/dtheta||      : {:.4f}'.format(n_kl))
    print('ratio kl/clean        : {:.4f}'.format(n_kl / (n_clean + 1e-8)))


if __name__ == '__main__':
    main()