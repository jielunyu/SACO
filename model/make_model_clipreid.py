import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # eot_token is the highest token id in each sequence
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x


class AielAttention(nn.Module):
    """Multi-head cross-attention with a learnable spatial-prior bias.

    The final ViT patch tokens are heavily context-mixed, so plain
    cross-attention from K queries collapses to the same near-uniform map.
    A per-query, per-patch bias initialised as horizontal bands breaks that
    symmetry and remains learnable.
    """

    def __init__(self, dim, num_heads, num_queries, num_patches,
                 h_resolution, w_resolution):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.num_queries = num_queries
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)
        bias = torch.zeros(num_queries, num_patches)
        band = h_resolution // num_queries
        if band * num_queries != h_resolution:
            raise ValueError("h_resolution must be divisible by K for the band prior")
        for k in range(num_queries):
            rows = torch.arange(k * band, (k + 1) * band)
            cols = torch.arange(w_resolution)
            idx = (rows[:, None] * w_resolution + cols[None, :]).reshape(-1)
            bias[k, idx] = 2.0
        self.pos_bias = nn.Parameter(bias)

    def forward(self, queries, patch):
        b, n, _ = patch.shape
        q = self.q_proj(queries).view(
            b, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(patch).view(
            b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(patch).view(
            b, n, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        scores = scores + self.pos_bias.view(
            1, 1, self.num_queries, n).to(scores.dtype)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, self.num_queries, self.dim)
        return self.out_proj(out), attn.mean(dim=1)


def _sinkhorn_log(scores, a, b, eps, num_iters):
    """Log-domain Sinkhorn for max <P, scores> + eps H(P)."""
    k, n = a.numel(), b.numel()
    log_a = torch.log(a).view(1, k, 1)
    log_b = torch.log(b).view(1, 1, n)
    f = torch.zeros(scores.shape[0], k, 1, device=scores.device,
                    dtype=scores.dtype)
    g = torch.zeros(scores.shape[0], 1, n, device=scores.device,
                    dtype=scores.dtype)
    for _ in range(num_iters):
        f = eps * log_a - eps * torch.logsumexp(
            (scores + g) / eps, dim=2, keepdim=True)
        g = eps * log_b - eps * torch.logsumexp(
            (scores + f) / eps, dim=1, keepdim=True)
    return torch.exp((scores + f + g) / eps)


class OTEvidenceRouter(nn.Module):
    """Optimal-transport assignment of patch tokens to evidence slots.

    Replaces softmax cross-attention; each slot receives exactly 1/K of the
    total transport mass and every patch sends exactly 1/N, so slots cannot
    all collapse onto the same patches.
    """

    def __init__(self, dim, num_heads, num_queries, num_patches,
                 h_resolution, w_resolution, eps=0.07, num_iters=7,
                 dustbin_mass=0.0, use_pos_bias=True,
                 pos_bias_strength=2.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.num_queries = num_queries
        self.num_patches = num_patches
        self.head_dim = dim // num_heads
        self.eps = float(eps)
        self.num_iters = int(num_iters)
        self.dustbin_mass = float(dustbin_mass)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)
        self.pos_bias = None
        if use_pos_bias:
            band = h_resolution // num_queries
            if band * num_queries != h_resolution:
                raise ValueError(
                    "h_resolution must be divisible by K for the band prior")
            bias = torch.zeros(num_queries, num_patches)
            for k in range(num_queries):
                rows = torch.arange(k * band, (k + 1) * band)
                cols = torch.arange(w_resolution)
                idx = (rows[:, None] * w_resolution + cols[None, :]).reshape(-1)
                bias[k, idx] = float(pos_bias_strength)
            self.pos_bias = nn.Parameter(bias)
        # No constant dustbin parameter: the reject row is driven by per-patch
        # evidence (see forward).  Old checkpoints containing this key are
        # loaded with the key skipped.
        self.dustbin_score = None

    def forward(self, queries, patch, reject_logits=None):
        b, n, _ = patch.shape
        k_slots = self.num_queries
        q = self.q_proj(queries).reshape(
            b, k_slots, self.num_heads, self.head_dim).transpose(1, 2).float()
        k = self.k_proj(patch).reshape(
            b, n, self.num_heads, self.head_dim).transpose(1, 2).float()
        v = self.v_proj(patch).reshape(
            b, n, self.num_heads, self.head_dim).transpose(1, 2).float()
        q = nn.functional.normalize(q, dim=-1)
        k = nn.functional.normalize(k, dim=-1)
        scores = torch.einsum('bhkd,bhnd->bhkn', q, k).mean(dim=1)
        if self.pos_bias is not None:
            scores = scores + self.pos_bias.view(1, k_slots, n)

        # Slot-side dustbin: an extra *row* competes with the K evidence slots
        # for every patch.  A patch-side dustbin (the previous implementation)
        # only gave every slot a content-free virtual input and, with a shared
        # scalar score, could not change the optimal assignment at all.
        if self.dustbin_mass > 0:
            if reject_logits is None:
                raise ValueError(
                    "AIEL_DUSTBIN_MASS > 0 requires per-patch reject logits; "
                    "set AIEL_REJECT_MODE='text' or disable the dustbin")
            reject_logits = reject_logits.to(scores.dtype)
            scores_aug = torch.cat([scores, reject_logits.unsqueeze(1)], dim=1)
            a_marg = torch.cat([
                torch.full((k_slots,), (1.0 - self.dustbin_mass) / k_slots,
                           device=scores.device, dtype=scores.dtype),
                scores.new_tensor([self.dustbin_mass]),
            ])
            b_marg = torch.full((n,), 1.0 / n, device=scores.device,
                                dtype=scores.dtype)
        else:
            scores_aug = scores
            a_marg = torch.full((k_slots,), 1.0 / k_slots, device=scores.device,
                                dtype=scores.dtype)
            b_marg = torch.full((n,), 1.0 / n, device=scores.device,
                                dtype=scores.dtype)
        transport = _sinkhorn_log(scores_aug, a_marg, b_marg,
                                  self.eps, self.num_iters)
        # Drop the reject row; every accepted row is normalised by its own
        # retained mass so the feature scale is independent of how much the
        # slot rejects.
        p_valid = transport[:, :k_slots, :]
        assignment = p_valid / p_valid.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        # out is [B, H, K, D]; normalise each slot by its retained mass.
        mass = assignment.sum(dim=-1).clamp_min(1e-6).unsqueeze(1).unsqueeze(-1)
        out = torch.einsum('bkn,bhnd->bhkd', assignment, v) / mass
        out = out.transpose(1, 2).reshape(b, k_slots, self.dim)
        return self.out_proj(out.to(patch.dtype)), assignment, transport


class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, cfg):
        super(build_transformer, self).__init__()
        self.model_name = cfg.MODEL.NAME
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.camera_num = camera_num
        self.view_num = view_num
        self.sie_coe = cfg.MODEL.SIE_COE

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.classifier_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        self.h_resolution = int((cfg.INPUT.SIZE_TRAIN[0] - 16) // cfg.MODEL.STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT.SIZE_TRAIN[1] - 16) // cfg.MODEL.STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL.STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution,
                                      self.vision_stride_size)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual

        # SCIES: state-conditioned patch-token intervention during Stage 2.
        # Disabled by default and inactive at inference.
        self.use_scies = bool(getattr(cfg.MODEL, 'SCIES', False))
        self.perturb_stream = bool(getattr(cfg.MODEL, 'PERTURB_STREAM', False))
        if self.perturb_stream and not self.use_scies:
            raise ValueError("MODEL.PERTURB_STREAM requires MODEL.SCIES")
        if self.use_scies:
            if self.model_name != 'ViT-B-16':
                raise ValueError("SCIES is implemented for ViT-B-16 only")
            self.image_encoder.configure_scies(
                mode=cfg.MODEL.SCIES_MODE,
                p_max=cfg.MODEL.SCIES_P_MAX,
                strength=cfg.MODEL.SCIES_STRENGTH,
                apply_prob=cfg.MODEL.SCIES_APPLY_PROB,
                region_split=cfg.MODEL.SCIES_REGION_SPLIT,
                walk_sens=cfg.MODEL.SCIES_WALK_SENS,
                ride_sens=cfg.MODEL.SCIES_RIDE_SENS,
                warmup_epochs=cfg.MODEL.SCIES_WARMUP_EPOCHS,
                ramp_epochs=cfg.MODEL.SCIES_RAMP_EPOCHS,
                native_state=cfg.MODEL.NATIVE_STATE)

        if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num * view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_CAMERA:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('view number is : {}'.format(view_num))

        dataset_name = cfg.DATASETS.NAMES
        self.prompt_learner = PromptLearner(num_classes, dataset_name, clip_model.dtype,
                                            clip_model.token_embedding, cfg)
        self.text_encoder = TextEncoder(clip_model)

        # SCNI text anchors: ID-only and source-bias.  Both are frozen in
        # Stage 2; ``cache_text_features`` fills them once before training.
        self.use_scni = bool(getattr(cfg.MODEL, 'SCNI', False))
        self.use_sibe = bool(getattr(cfg.MODEL, 'SIBE', False))
        self.use_sibe_factorized = (self.use_sibe and
                                    bool(getattr(cfg.MODEL, 'SIBE_FACTORIZED', False)))
        self.use_sibe_q = self.use_sibe and bool(getattr(cfg.MODEL, 'SIBE_USE_Q', False))
        self.use_sibe_q_domain = (self.use_sibe_factorized and
                                  bool(getattr(cfg.MODEL, 'SIBE_Q_DOMAIN', False)))
        self.use_patch_shuffle = (self.use_sibe and
                                  bool(getattr(cfg.MODEL, 'SIBE_PATCH_SHUFFLE', False)))
        self.use_sibe_rc = (self.use_sibe_factorized and
                            bool(getattr(cfg.MODEL, 'SIBE_RC', False)))
        self.use_sibe_region_loss = (self.use_sibe_factorized and
                                     bool(getattr(cfg.MODEL, 'SIBE_REGION_LOSS', False)))
        self.patch_shuffle_threshold = float(
            getattr(cfg.MODEL, 'SIBE_SHUFFLE_Q_THRESHOLD', 0.55))
        self.patch_shuffle_rows = (getattr(self.image_encoder, 'h_resolution', 1) // 2,
                                   getattr(self.image_encoder, 'h_resolution', 1))

        # ------------------------------------------------------------------
        # AIEL: posterior region-query decoder.  K learnable queries
        # cross-attend to the final ViT patch tokens; 768-D slots carry
        # identity discrimination and are projected to the 512-D CLIP space
        # for state/domain semantic matching.
        # ------------------------------------------------------------------
        self.use_aiel = bool(getattr(cfg.MODEL, 'AIEL', False))
        self.aiel_data_init_mode = str(
            getattr(cfg.MODEL, 'AIEL_DATA_INIT_MODE', 'bands'))
        if self.use_aiel:
            if self.model_name != 'ViT-B-16':
                raise ValueError("AIEL currently supports ViT-B-16 only")
            k_queries = int(cfg.MODEL.AIEL_NUM_QUERIES)
            n_heads = int(cfg.MODEL.AIEL_NUM_HEADS)
            if self.in_planes % n_heads != 0:
                raise ValueError(
                    "AIEL_NUM_HEADS must divide {}".format(self.in_planes))
            self.aiel_num_queries = k_queries
            self.aiel_queries = nn.Parameter(torch.empty(k_queries, self.in_planes))
            trunc_normal_(self.aiel_queries, std=0.02)
            self.aiel_ot = bool(getattr(cfg.MODEL, 'AIEL_OT', False))
            self.aiel_dustbin_mass = float(
                getattr(cfg.MODEL, 'AIEL_DUSTBIN_MASS', 0.0))
            self.aiel_reject_mode = str(
                getattr(cfg.MODEL, 'AIEL_REJECT_MODE', 'none')).lower()
            if self.aiel_ot and self.aiel_dustbin_mass > 0:
                if self.aiel_reject_mode != 'text':
                    raise ValueError(
                        "AIEL_DUSTBIN_MASS > 0 requires AIEL_REJECT_MODE='text' "
                        "(a constant dustbin score cannot change the OT plan)")
                with torch.no_grad():
                    reject_ids = clip.tokenize(
                        list(cfg.MODEL.AIEL_REJECT_TEXTS)).cuda()
                    reject_feat = clip_model.encode_text(reject_ids)
                self.register_buffer(
                    'aiel_reject_text', reject_feat.float().detach(),
                    persistent=False)
            if self.aiel_ot:
                self.aiel_attn = OTEvidenceRouter(
                    self.in_planes, n_heads, k_queries,
                    self.h_resolution * self.w_resolution,
                    self.h_resolution, self.w_resolution,
                    eps=cfg.MODEL.AIEL_OT_EPS,
                    num_iters=cfg.MODEL.AIEL_OT_ITERS,
                    dustbin_mass=self.aiel_dustbin_mass,
                    use_pos_bias=bool(cfg.MODEL.AIEL_OT_POS_BIAS),
                    pos_bias_strength=getattr(
                        cfg.MODEL, 'AIEL_OT_POS_BIAS_STRENGTH', 2.0))
            else:
                self.aiel_attn = AielAttention(
                    self.in_planes, n_heads, k_queries,
                    self.h_resolution * self.w_resolution,
                    self.h_resolution, self.w_resolution)
            self.aiel_reject_center = float(
                getattr(cfg.MODEL, 'AIEL_REJECT_CENTER', 0.22))
            self.aiel_reject_temp = float(
                getattr(cfg.MODEL, 'AIEL_REJECT_TEMP', 0.05))
            if self.aiel_reject_temp <= 0:
                raise ValueError("MODEL.AIEL_REJECT_TEMP must be > 0")
            self.aiel_patch_state_center = float(
                getattr(cfg.MODEL, 'AIEL_PATCH_STATE_CENTER', 0.0))
            self.aiel_patch_state_temp = float(
                getattr(cfg.MODEL, 'AIEL_PATCH_STATE_TEMP', 0.05))
            if self.aiel_patch_state_temp <= 0:
                raise ValueError("MODEL.AIEL_PATCH_STATE_TEMP must be > 0")
            self.aiel_slot_q_source = str(
                getattr(cfg.MODEL, 'AIEL_SLOT_Q_SOURCE', 'teacher')).lower()
            self.aiel_norm1 = nn.LayerNorm(self.in_planes)
            self.aiel_norm2 = nn.LayerNorm(self.in_planes)
            self.aiel_ffn = nn.Sequential(
                nn.Linear(self.in_planes, self.in_planes * 4),
                nn.GELU(),
                nn.Linear(self.in_planes * 4, self.in_planes))

            def _query_vector(name):
                raw = getattr(cfg.MODEL, name)
                if name == 'AIEL_SLOT_RELIABILITY':
                    rel_file = getattr(cfg.MODEL, 'AIEL_SLOT_RELIABILITY_FILE', '')
                    if rel_file:
                        raw = rel_file
                if isinstance(raw, str) and raw:
                    ckpt = torch.load(raw, map_location='cpu')
                    raw = ckpt['reliability'] if isinstance(ckpt, dict) else ckpt
                vec = torch.as_tensor(raw, dtype=torch.float32).reshape(-1)
                if vec.numel() == 1:
                    vec = vec.expand(k_queries).clone()
                if vec.numel() != k_queries:
                    raise ValueError(
                        "{} must have {} entries".format(name, k_queries))
                return vec

            self.register_buffer(
                'aiel_query_reliability',
                _query_vector('AIEL_QUERY_RELIABILITY'), persistent=False)
            self.register_buffer(
                'aiel_q_mu', _query_vector('AIEL_Q_MU'), persistent=False)
            self.register_buffer(
                'aiel_q_tau', _query_vector('AIEL_Q_TAU'), persistent=False)
            self.register_buffer(
                'aiel_slot_reliability',
                _query_vector('AIEL_SLOT_RELIABILITY'), persistent=False)
            self.register_buffer(
                'aiel_domain_sens',
                _query_vector('AIEL_DOMAIN_SENS'), persistent=False)
            self.aiel_slot_sibe = bool(
                getattr(cfg.MODEL, 'AIEL_SLOT_SIBE', False))
            self.aiel_fusion_loss = bool(cfg.MODEL.AIEL_FUSION_LOSS)
            self.aiel_retrieval = bool(cfg.MODEL.AIEL_RETRIEVAL)
            self.aiel_retrieval_mode = str(
                getattr(cfg.MODEL, 'AIEL_RETRIEVAL_MODE', 'fused'))
            # Zero-initialised residual that lets the OT slots enter the
            # retrieval descriptor even when all auxiliary slot losses are off.
            # At initialisation the model is bit-identical to the global
            # descriptor, so the branch can only help once it is trained.
            self.aiel_slot_residual = bool(
                getattr(cfg.MODEL, 'AIEL_SLOT_RESIDUAL', False))
            # Always construct the residual so that enabling it does not shift
            # the RNG stream of the remaining parameter initialisation (which
            # would confound the ablation with a different initial model).
            self.aiel_res_proj = nn.Linear(
                self.in_planes_proj, self.in_planes_proj)
            # Zero projection + non-zero gate: the residual is exactly
            # zero at initialisation (the descriptor is unchanged), but the
            # projection immediately receives a non-zero gradient through
            # the gate.  With both at zero the branch can never start.
            nn.init.zeros_(self.aiel_res_proj.weight)
            nn.init.zeros_(self.aiel_res_proj.bias)
            self.aiel_res_scale = nn.Parameter(torch.tensor(
                float(getattr(cfg.MODEL, 'AIEL_SLOT_RESIDUAL_INIT', 0.1))))
            if self.aiel_fusion_loss:
                self.aiel_fusion_proj = nn.Linear(
                    self.in_planes_proj * (k_queries + 1), self.in_planes_proj)
                self.aiel_fusion_proj.apply(weights_init_kaiming)
                self.classifier_aiel = nn.Linear(
                    self.in_planes_proj, num_classes, bias=False)
                self.classifier_aiel.apply(weights_init_classifier)

            # Pure state probes without the identity prompt, used by the
            # semantic null-space projection.
            self.aiel_null_weight = float(getattr(cfg.MODEL, 'AIEL_NULL_WEIGHT', 0.0))
            self.aiel_slot_sibe = bool(
                getattr(cfg.MODEL, 'AIEL_SLOT_SIBE', False))
            if (self.aiel_null_weight > 0 or self.aiel_slot_sibe or
                    (self.aiel_ot and self.aiel_dustbin_mass > 0)):
                with torch.no_grad():
                    walk_ids = clip.tokenize(cfg.MODEL.AIEL_NULL_WALK_TEXT).cuda()
                    ride_ids = clip.tokenize(cfg.MODEL.AIEL_NULL_RIDE_TEXT).cuda()
                    walk_feat = clip_model.encode_text(walk_ids)
                    ride_feat = clip_model.encode_text(ride_ids)
                self.register_buffer(
                    'aiel_walk_probe', walk_feat.float().detach(), persistent=False)
                self.register_buffer(
                    'aiel_ride_probe', ride_feat.float().detach(), persistent=False)

            # Spatial prior initialisation: query k starts as the mean
            # positional embedding of its horizontal band.
            self.aiel_pos_init = bool(getattr(cfg.MODEL, 'AIEL_POS_INIT', False))
            if self.aiel_pos_init:
                if self.h_resolution % k_queries != 0:
                    raise ValueError(
                        "AIEL_POS_INIT requires h_resolution {} divisible by K={}".format(
                            self.h_resolution, k_queries))
                with torch.no_grad():
                    pos = self.image_encoder.positional_embedding
                    patch_pos = pos[1:].reshape(
                        self.h_resolution, self.w_resolution, -1)
                    bands = torch.chunk(patch_pos, k_queries, dim=0)
                    prior = torch.stack([b.mean(dim=(0, 1)) for b in bands])
                    prior = prior + 0.02 * torch.randn_like(prior)
                    self.aiel_queries.data.copy_(prior)

            self.aiel_region_id_weight = float(
                getattr(cfg.MODEL, 'AIEL_REGION_ID_WEIGHT', 0.0))
            if self.aiel_region_id_weight > 0:
                self.aiel_region_classifiers = nn.ModuleList([
                    nn.Linear(self.in_planes_proj, num_classes, bias=False)
                    for _ in range(k_queries)])
                for clf in self.aiel_region_classifiers:
                    clf.apply(weights_init_classifier)

        self.sibe_q_split = [int(v) for v in cfg.MODEL.SCIES_REGION_SPLIT]
        region_domain_sens = torch.as_tensor(
            cfg.MODEL.SIBE_REGION_DOMAIN_SENS, dtype=torch.float32).reshape(-1)
        if region_domain_sens.numel() != len(self.sibe_q_split):
            raise ValueError(
                "SIBE_REGION_DOMAIN_SENS must have {} entries".format(
                    len(self.sibe_q_split)))
        self.register_buffer('sibe_region_domain_sens', region_domain_sens,
                             persistent=False)
        self.register_buffer("text_features_id", torch.zeros(num_classes, self.in_planes_proj))
        self.register_buffer("text_features_src", torch.zeros(num_classes, self.in_planes_proj))
        self.register_buffer("text_features_domain", torch.zeros(num_classes, self.in_planes_proj))
        self._text_features_ready = False
        self.aiel_anchor_diag = bool(
            getattr(cfg.MODEL, 'AIEL_ANCHOR_DIAG', True))

        need_teacher = (
            self.use_sibe_q or
            (self.use_aiel and self.aiel_ot and self.aiel_dustbin_mass > 0) or
            (self.use_aiel and self.aiel_slot_sibe and
             self.aiel_slot_q_source == 'teacher'))
        if need_teacher:
            # q / patch evidence must come from the frozen Stage-1/CLIP
            # encoder, not from the student encoder being adapted.
            import copy as _copy
            q_enc = _copy.deepcopy(self.image_encoder)
            for p in q_enc.parameters():
                p.requires_grad_(False)
            q_enc.eval()
            # Register the frozen teacher as a real submodule so it follows
            # .cuda()/.to() and DataParallel/DDP replication.  It is excluded
            # from state_dict to keep checkpoints the same size as before.
            self.sibe_q_encoder = q_enc
            self._register_state_dict_hook(self._strip_q_encoder_state)
        if self.use_sibe_q:
            with torch.no_grad():
                q_text = clip_model.encode_text(
                    clip.tokenize(cfg.MODEL.SIBE_Q_TEXT).cuda())
            self.register_buffer("sibe_q_text", q_text.type(clip_model.dtype).detach())
            self.sibe_q_center = float(cfg.MODEL.SIBE_Q_CENTER)
            self.sibe_q_temp = float(cfg.MODEL.SIBE_Q_TEMP)
        if self.use_sibe_q_domain:
            with torch.no_grad():
                qd_text = clip_model.encode_text(
                    clip.tokenize(cfg.MODEL.SIBE_Q_DOMAIN_TEXT).cuda())
            self.register_buffer("sibe_q_domain_text", qd_text.type(clip_model.dtype).detach())
            self.sibe_q_domain_center = float(cfg.MODEL.SIBE_Q_DOMAIN_CENTER)
            self.sibe_q_domain_temp = float(cfg.MODEL.SIBE_Q_DOMAIN_TEMP)

        if self.use_sibe_rc:
            if not self.use_sibe_q:
                raise ValueError("MODEL.SIBE_RC requires MODEL.SIBE_USE_Q")
            rel_path = cfg.MODEL.SIBE_RC_RELIABILITY
            if not rel_path:
                raise ValueError(
                    "MODEL.SIBE_RC_RELIABILITY is empty; run "
                    "tools/compute_region_reliability.py first")
            ckpt = torch.load(rel_path, map_location='cpu')
            reliability = ckpt['reliability'] if isinstance(ckpt, dict) else ckpt
            reliability = torch.as_tensor(reliability, dtype=torch.float32).reshape(-1)
            n_regions = len(self.sibe_q_split)
            if isinstance(ckpt, dict):
                saved_split = ckpt.get('region_split')
                if saved_split is not None and [int(v) for v in saved_split] != list(self.sibe_q_split):
                    raise ValueError(
                        "SIBE_RC_RELIABILITY region_split {} does not match {}".format(
                            saved_split, self.sibe_q_split))
                saved_dim = ckpt.get('feat_dim')
                if saved_dim is not None and int(saved_dim) != self.in_planes_proj:
                    raise ValueError(
                        "SIBE_RC_RELIABILITY feat_dim {} does not match {}".format(
                            saved_dim, self.in_planes_proj))
                saved_space = ckpt.get('feat_space')
                if saved_space is not None and saved_space != 'xproj':
                    raise ValueError(
                        "SIBE_RC_RELIABILITY feat_space '{}' is not 'xproj'".format(
                            saved_space))
                expect_stage1 = getattr(cfg.MODEL, 'SIBE_RC_EXPECT_STAGE1', '')
                saved_weight = ckpt.get('weight')
                if expect_stage1 and saved_weight is not None:
                    if expect_stage1 not in str(saved_weight):
                        raise ValueError(
                            "SIBE_RC_RELIABILITY was computed from '{}', expected "
                            "a checkpoint containing '{}'".format(
                                saved_weight, expect_stage1))
            if reliability.numel() != n_regions:
                raise ValueError(
                    "SIBE_RC_RELIABILITY has {} regions, expected {}".format(
                        reliability.numel(), n_regions))
            sens = (cfg.MODEL.SCIES_WALK_SENS if cfg.MODEL.NATIVE_STATE == 'walk'
                    else cfg.MODEL.SCIES_RIDE_SENS)
            sens = torch.as_tensor(sens, dtype=torch.float32).reshape(-1)
            mu = torch.as_tensor(cfg.MODEL.SIBE_RC_MU, dtype=torch.float32).reshape(-1)
            tau = torch.as_tensor(cfg.MODEL.SIBE_RC_TAU, dtype=torch.float32).reshape(-1)
            if sens.numel() != n_regions or mu.numel() != n_regions or tau.numel() != n_regions:
                raise ValueError("SIBE_RC region arrays must have {} entries".format(n_regions))
            self.register_buffer('sibe_rc_reliability', reliability, persistent=False)
            self.register_buffer('sibe_rc_sens', sens, persistent=False)
            self.register_buffer('sibe_rc_mu', mu, persistent=False)
            self.register_buffer('sibe_rc_tau', tau, persistent=False)
            self.sibe_rc_native = cfg.MODEL.NATIVE_STATE
            with torch.no_grad():
                w_text = clip_model.encode_text(
                    clip.tokenize(cfg.MODEL.STATE_WALK_TEXT).cuda())
                r_text = clip_model.encode_text(
                    clip.tokenize(cfg.MODEL.STATE_RIDE_TEXT).cuda())
            self.register_buffer('sibe_rc_walk_text',
                                 w_text.type(clip_model.dtype).detach())
            self.register_buffer('sibe_rc_ride_text',
                                 r_text.type(clip_model.dtype).detach())

    def _strip_q_encoder_state(self, module, state_dict, prefix, local_metadata):
        """Keep the frozen teacher out of checkpoints (it is re-created)."""
        teacher = prefix + 'sibe_q_encoder.'
        for key in [k for k in state_dict if k.startswith(teacher)]:
            del state_dict[key]

    def train(self, mode=True):
        super().train(mode)
        teacher = getattr(self, 'sibe_q_encoder', None)
        if teacher is not None:
            teacher.eval()
        return self

    def _aiel_regions(self, image_features, reject_logits=None,
                      patch_state=None):
        """K query slots aggregated from the final ViT patch tokens."""
        patch = image_features[:, 1:]
        queries = self.aiel_queries.to(patch.dtype).unsqueeze(0).expand(
            patch.shape[0], -1, -1)
        if self.aiel_ot:
            attn_out, attn_w, transport = self.aiel_attn(
                queries, patch, reject_logits=reject_logits)
        else:
            attn_out, attn_w = self.aiel_attn(queries, patch)
            transport = None
        hidden = self.aiel_norm1(queries + attn_out)
        hidden = self.aiel_norm2(hidden + self.aiel_ffn(hidden))
        region_proj = hidden @ self.image_encoder.proj.to(hidden.dtype)
        # Slot-level state evidence aggregated through the OT plan:
        # q_k = sum_i P_ki p_i / sum_i P_ki, with p_i produced by the frozen
        # teacher.  This keeps the risk estimator independent of the student
        # slot features.
        slot_q = None
        if transport is not None and patch_state is not None:
            with torch.no_grad():
                p_i = patch_state.detach().float()
                w = attn_w.detach().float()
                slot_q = ((w * p_i.unsqueeze(1)).sum(dim=-1) /
                          w.sum(dim=-1).clamp_min(1e-6))
        return hidden, region_proj, attn_w, transport, slot_q

    @torch.no_grad()
    def init_aiel_queries_from_loader(self, loader, device, n_batches=4):
        """Initialise the K evidence queries from real patch statistics.

        mode='bands'  : mean patch feature of each horizontal band (positional)
        mode='kmeans' : K-means prototypes of patch features (position-free)
        mode='global' : the global patch mean for every query (position-free)
        """
        if not self.use_aiel or n_batches <= 0:
            return
        mode = str(getattr(self, 'aiel_data_init_mode', 'bands'))
        was_training = self.training
        self.image_encoder.eval()
        collected = []
        for step, batch in enumerate(loader):
            if step >= n_batches:
                break
            img = batch[1].to(device) if len(batch) >= 2 else batch[0].to(device)
            _, features, _ = self.image_encoder(img)
            patch = features[:, 1:].float()
            if mode == 'bands':
                grid = patch.reshape(
                    patch.shape[0], self.image_encoder.h_resolution,
                    self.image_encoder.w_resolution, patch.shape[-1])
                bands = torch.chunk(grid, self.aiel_num_queries, dim=1)
                means = torch.stack([b.mean(dim=(0, 1, 2)) for b in bands])
                collected.append(means)
            else:
                collected.append(patch.reshape(-1, patch.shape[-1]))
        if not collected:
            self.train(was_training)
            return
        if mode == 'bands':
            prior = torch.stack(collected).mean(dim=0)
        else:
            samples = torch.cat(collected, dim=0)
            if mode == 'global':
                prior = samples.mean(dim=0, keepdim=True).expand(
                    self.aiel_num_queries, -1).clone()
            elif mode == 'kmeans':
                prior = self._kmeans_prototypes(samples, self.aiel_num_queries)
            else:
                raise ValueError(
                    "Unknown AIEL_DATA_INIT_MODE '{}'".format(mode))
        noise = 0.05 * prior.std() * torch.randn_like(prior)
        self.aiel_queries.data.copy_(prior + noise)
        self.train(was_training)

    @staticmethod
    @torch.no_grad()
    def _kmeans_prototypes(samples, k, iters=20, max_samples=32768):
        """Plain K-means over patch features (used for position-free init)."""
        if samples.shape[0] > max_samples:
            idx = torch.randperm(samples.shape[0], device=samples.device)[:max_samples]
            samples = samples[idx]
        centers = samples[torch.randperm(samples.shape[0], device=samples.device)[:k]].clone()
        for _ in range(iters):
            dist = torch.cdist(samples, centers)
            assign = dist.argmin(dim=1)
            new_centers = centers.clone()
            for j in range(k):
                sel = assign == j
                if bool(sel.any()):
                    new_centers[j] = samples[sel].mean(dim=0)
                else:
                    new_centers[j] = samples[
                        torch.randint(samples.shape[0], (1,),
                                      device=samples.device)].squeeze(0)
            if torch.allclose(new_centers, centers, atol=1e-5):
                centers = new_centers
                break
            centers = new_centers
        return centers

    def encode_text(self, label, mode='id'):
        """Text features for ``label`` under the ID-only or source-bias prompt."""
        prompts = self.prompt_learner(label, mode=mode)
        return self.text_encoder(prompts, self.prompt_learner.get_tokenized(mode))

    @torch.no_grad()
    def cache_text_features(self, chunk_size=256):
        """Pre-compute and freeze both identity anchors for Stage-2 training."""
        device = self.classifier.weight.device
        labels = torch.arange(self.num_classes, device=device)
        was_training = self.training
        self.eval()

        def encode_all(mode):
            return torch.cat(
                [self.encode_text(labels[i:i + chunk_size], mode=mode)
                 for i in range(0, self.num_classes, chunk_size)], dim=0)

        with torch.cuda.amp.autocast(enabled=True):
            feats_id = encode_all('id')
            if self.use_sibe_factorized:
                feats_src = encode_all('source')
                feats_domain = encode_all('domain')
            elif self.use_sibe:
                feats_src = encode_all('bias')
                feats_domain = feats_id
            elif self.use_scni:
                feats_src = encode_all('source')
                feats_domain = feats_id
            else:
                feats_src = feats_id
                feats_domain = feats_id
        self.text_features_id = feats_id.float()
        self.text_features_src = feats_src.float()
        self.text_features_domain = feats_domain.float()
        self._text_features_ready = True
        # Diagnostic for the Slot-SIBE blind spot: if the ID->source text shift
        # is nearly the same for every identity, softmax(z^T t_src) and
        # softmax(z^T t_id) differ only by a class-independent constant and the
        # KL is ~0 even when z is strongly state-biased.
        if bool(getattr(self, 'aiel_anchor_diag', True)):
            with torch.no_grad():
                t_id = self.text_features_id.float()
                t_src = self.text_features_src.float()
                delta = t_src - t_id
                delta_mean = delta.mean(dim=0, keepdim=True)
                delta_centered = delta - delta_mean
                ratio = (delta_centered.norm() /
                         delta.norm().clamp_min(1e-8))
                cos = nn.functional.cosine_similarity(
                    t_id, t_src, dim=-1).mean()
                self.anchor_diag = {
                    'variation_ratio': float(ratio),
                    'cosine': float(cos),
                    'centered_delta_norm': float(
                        delta_centered.norm(dim=-1).mean()),
                }
        if was_training:
            self.train()

    @torch.no_grad()
    def _frozen_teacher_proj(self, x):
        """Frozen-teacher patch/text-space features for the current batch."""
        q_enc = getattr(self, 'sibe_q_encoder', None)
        if q_enc is None:
            return None
        _, _, q_proj = q_enc(x)
        return q_proj.float()

    @torch.no_grad()
    def _frozen_patch_evidence(self, q_proj):
        """Per-patch state sensitivity and dustbin reject logits.

        Both come from the frozen teacher, so neither the slot state risk nor
        the dustbin decision depends on the student branch it is meant to
        regularise.
        """
        patch = nn.functional.normalize(q_proj[:, 1:].float(), dim=-1)
        walk_t = getattr(self, 'sibe_rc_walk_text', None)
        ride_t = getattr(self, 'sibe_rc_ride_text', None)
        if walk_t is None:
            walk_t = getattr(self, 'aiel_walk_probe', None)
            ride_t = getattr(self, 'aiel_ride_probe', None)
        p_state = None
        if walk_t is not None and ride_t is not None:
            walk_t = nn.functional.normalize(
                walk_t.float().reshape(-1), dim=-1)
            ride_t = nn.functional.normalize(
                ride_t.float().reshape(-1), dim=-1)
            if getattr(self, 'sibe_rc_native', 'walk') == 'walk':
                native_t, other_t = walk_t, ride_t
            else:
                native_t, other_t = ride_t, walk_t
            diff = ((patch * native_t).sum(-1) -
                    (patch * other_t).sum(-1))
            p_state = torch.sigmoid(
                (diff - self.aiel_patch_state_center) /
                self.aiel_patch_state_temp)
        reject = None
        reject_text = getattr(self, 'aiel_reject_text', None)
        if reject_text is not None:
            concepts = nn.functional.normalize(
                reject_text.float(), dim=-1)
            cos = torch.einsum('bnd,rd->bnr', patch, concepts).max(
                dim=-1).values
            reject = (cos - self.aiel_reject_center) / self.aiel_reject_temp
        return p_state, reject

    @torch.no_grad()
    def _sibe_q(self, x=None, q_proj=None):
        """Per-sample state and domain evidence from the frozen encoder."""
        if q_proj is None:
            q_proj = self._frozen_teacher_proj(x)
        if q_proj is None:
            return None, None, None
        patch = q_proj[:, 1:].float()
        h, w = self.image_encoder.h_resolution, self.image_encoder.w_resolution
        grid = patch.reshape(patch.shape[0], h, w, patch.shape[-1])
        q_regions = None

        if self.use_sibe_rc:
            if self.sibe_rc_native == 'walk':
                native_t, other_t = self.sibe_rc_walk_text, self.sibe_rc_ride_text
            else:
                native_t, other_t = self.sibe_rc_ride_text, self.sibe_rc_walk_text
            native_t = nn.functional.normalize(native_t.float().reshape(-1), dim=-1)
            other_t = nn.functional.normalize(other_t.float().reshape(-1), dim=-1)
            rel = self.sibe_rc_reliability.float()
            sens = self.sibe_rc_sens.float()
            mu = self.sibe_rc_mu.float()
            tau = self.sibe_rc_tau.float()
            q_regions = []
            start = 0
            for r, end in enumerate(self.sibe_q_split):
                v = nn.functional.normalize(
                    grid[:, start:end].mean(dim=(1, 2)), dim=-1)
                diff = (v * native_t).sum(-1) - (v * other_t).sum(-1)
                q_regions.append(torch.sigmoid((diff - mu[r]) / tau[r]))
                start = end
            q_regions = torch.stack(q_regions, dim=1)
            region_w = sens * (1.0 - rel)
            q_state = (q_regions * region_w).sum(1) / region_w.sum().clamp_min(1e-6)
        else:
            lo, hi = self.sibe_q_split[-2], self.sibe_q_split[-1]
            lower = grid[:, lo:hi].mean(dim=(1, 2))
            lower = nn.functional.normalize(lower, dim=-1)
            probe = nn.functional.normalize(self.sibe_q_text.float().reshape(-1), dim=-1)
            cos = (lower * probe).sum(dim=-1)
            q_state = torch.sigmoid((cos - self.sibe_q_center) / self.sibe_q_temp)

        q_domain = None
        if self.use_sibe_q_domain:
            global_feat = nn.functional.normalize(q_proj[:, 0].float(), dim=-1)
            probe_d = nn.functional.normalize(
                self.sibe_q_domain_text.float().reshape(-1), dim=-1)
            cos_d = (global_feat * probe_d).sum(dim=-1)
            q_domain = torch.sigmoid(
                (cos_d - self.sibe_q_domain_center) / self.sibe_q_domain_temp)
        return q_state, q_domain, q_regions

    def forward(self, x=None, label=None, get_image=False, get_text=False,
                cam_label=None, view_label=None, perturb=None, x_weak=None):
        if get_text == True:
            return self.encode_text(label, mode='id')

        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16':
                return image_features_proj[:, 0]

        if self.training:
            if self.perturb_stream and perturb is None:
                raise ValueError(
                    "PERTURB_STREAM requires an explicit perturb=True/False on each "
                    "training forward")
            if self.use_scies:
                # The clean stream disables the operator; the perturbed stream
                # enables it.  A single-stream SCIES config uses perturb=None and
                # therefore applies the operator as before.
                self.image_encoder.scies_apply_now = True if perturb is None else bool(perturb)
            if perturb is True:
                # The perturbed stream must not update the BatchNorm running
                # statistics (the clean stream is the one that does).
                self.bottleneck.eval()
                self.bottleneck_proj.eval()
            else:
                self.bottleneck.train()
                self.bottleneck_proj.train()

        # q is computed from the frozen encoder before the student forward, so
        # it can also gate the optional local patch permutation.  The same
        # teacher forward also provides the per-patch state evidence and the
        # dustbin reject logits (never the student's own slots).
        sibe_weights = None
        shuffle_mask = None
        teacher_proj = None
        patch_state = None
        reject_logits = None
        need_teacher = (
            (self.use_aiel and self.aiel_ot and self.aiel_dustbin_mass > 0) or
            (self.use_aiel and self.aiel_slot_sibe and
             self.aiel_slot_q_source == 'teacher') or
            (self.training and self.use_sibe_q))
        if need_teacher and x is not None:
            teacher_proj = self._frozen_teacher_proj(
                x_weak if x_weak is not None else x)
            if teacher_proj is not None:
                patch_state, reject_logits = self._frozen_patch_evidence(
                    teacher_proj)
        if self.training and self.use_sibe_q:
            q_state, q_domain, q_regions = self._sibe_q(q_proj=teacher_proj)
            sibe_weights = (q_state, q_domain, q_regions)
            if self.use_patch_shuffle and self.training and q_state is not None:
                shuffle_mask = (q_state > self.patch_shuffle_threshold).float()

        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            img_feature_last = nn.functional.avg_pool2d(
                image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1)
            img_feature = nn.functional.avg_pool2d(
                image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            if cam_label is not None and view_label is not None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
            elif cam_label is not None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label]
            elif view_label is not None:
                cv_embed = self.sie_coe * self.cv_embed[view_label]
            else:
                cv_embed = None
            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed, shuffle_mask)
            img_feature_last = image_features_last[:, 0]
            img_feature = image_features[:, 0]
            img_feature_proj = image_features_proj[:, 0]

        aiel_768 = None
        aiel_512 = None
        aiel_attn = None
        aiel_transport = None
        aiel_slot_q = None
        if self.use_aiel:
            aiel_768, aiel_512, aiel_attn, aiel_transport, aiel_slot_q = \
                self._aiel_regions(
                    image_features, reject_logits=reject_logits,
                    patch_state=patch_state)
            if self.aiel_slot_residual:
                slot_pool = nn.functional.normalize(
                    aiel_512.float(), dim=-1).mean(dim=1)
                delta = self.aiel_res_proj(slot_pool.to(
                    self.aiel_res_proj.weight.dtype))
                img_feature_proj = img_feature_proj + (
                    self.aiel_res_scale.to(delta.dtype) * delta).to(
                        img_feature_proj.dtype)

        feat = self.bottleneck(img_feature)
        feat_proj = self.bottleneck_proj(img_feature_proj)
        aiel_fused = None
        if self.use_aiel and self.aiel_fusion_loss:
            z_g = nn.functional.normalize(img_feature_proj.float(), dim=-1)
            slots_f = nn.functional.normalize(
                aiel_512.float(), dim=-1).reshape(
                    img_feature_proj.shape[0], -1)
            aiel_fused = self.aiel_fusion_proj(torch.cat([z_g, slots_f], dim=1))

        if self.training:
            if not self._text_features_ready:
                # The Stage-2 processor normally caches these once before the
                # epoch loop; this only fires on direct usage.
                self.cache_text_features()
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)

            # Both anchors are scored against the same visual feature, so the
            # only difference between the two predictions is the text condition.
            tf_id = self.text_features_id.to(img_feature_proj.dtype)
            logits_id = img_feature_proj @ tf_id.t()
            logits_src = None
            if self.use_scni or self.use_sibe:
                tf_src = self.text_features_src.to(img_feature_proj.dtype)
                logits_src = img_feature_proj @ tf_src.t()

            logits_domain = None
            if self.use_sibe_factorized:
                tf_domain = self.text_features_domain.to(img_feature_proj.dtype)
                logits_domain = img_feature_proj @ tf_domain.t()

            aiel_out = None
            if self.use_aiel:
                tf_id_a = self.text_features_id.to(aiel_512.dtype)
                tf_src_a = self.text_features_src.to(aiel_512.dtype)
                aiel_lid = torch.einsum('bkd,cd->bkc', aiel_512, tf_id_a)
                aiel_lsrc = torch.einsum('bkd,cd->bkc', aiel_512, tf_src_a)
                aiel_ldom = None
                if self.use_sibe_factorized:
                    tf_dom_a = self.text_features_domain.to(aiel_512.dtype)
                    aiel_ldom = torch.einsum('bkd,cd->bkc', aiel_512, tf_dom_a)
                # Std_c[z^T (t_src - t_id)]: if the state direction only adds a
                # class-independent constant to the logits, this is ~0 and the
                # slot KL is blind to state bias by construction.
                state_dir_std = None
                if self.use_sibe:
                    delta_a = (self.text_features_src.float() -
                               self.text_features_id.float())
                    z_a = nn.functional.normalize(
                        img_feature_proj.float(), dim=-1)
                    state_dir_std = (z_a @ delta_a.t()).std(dim=1).mean()
                aiel_q = None
                if self.use_sibe_rc:
                    if (self.aiel_slot_q_source == 'teacher' and
                            aiel_slot_q is not None):
                        # Independent teacher evidence, aggregated through the
                        # OT plan: q_k = sum_i P_ki p_i / sum_i P_ki.
                        aiel_q = aiel_slot_q
                    else:
                        if self.sibe_rc_native == 'walk':
                            native_t, other_t = self.sibe_rc_walk_text, self.sibe_rc_ride_text
                        else:
                            native_t, other_t = self.sibe_rc_ride_text, self.sibe_rc_walk_text
                        native_t = nn.functional.normalize(
                            native_t.float().reshape(-1), dim=-1)
                        other_t = nn.functional.normalize(
                            other_t.float().reshape(-1), dim=-1)
                        slots = nn.functional.normalize(
                            aiel_512.detach().float(), dim=-1)
                        diff = ((slots * native_t).sum(-1) -
                                (slots * other_t).sum(-1))
                        aiel_q = torch.sigmoid(
                            (diff - self.aiel_q_mu) / self.aiel_q_tau)
                aiel_out = (aiel_lid, aiel_lsrc, aiel_ldom, aiel_q,
                            self.aiel_query_reliability, aiel_attn)
                slots_norm = nn.functional.normalize(
                    aiel_512.float(), dim=-1)
                walk_probe = None
                ride_probe = None
                if hasattr(self, 'aiel_walk_probe'):
                    walk_probe = nn.functional.normalize(
                        self.aiel_walk_probe.float(), dim=-1).reshape(1, 1, -1)
                    ride_probe = nn.functional.normalize(
                        self.aiel_ride_probe.float(), dim=-1).reshape(1, 1, -1)
                rid_logits = None
                if self.aiel_region_id_weight > 0:
                    rid_logits = torch.stack(
                        [self.aiel_region_classifiers[k](
                            aiel_512[:, k].float())
                         for k in range(self.aiel_num_queries)], dim=1)
                aiel_out = aiel_out + (slots_norm, walk_probe, ride_probe,
                                       rid_logits,
                                       nn.functional.normalize(
                                           aiel_768.float(), dim=-1),
                                       nn.functional.normalize(
                                           img_feature_proj.float(), dim=-1),
                                       aiel_transport,
                                       self.aiel_slot_reliability,
                                       self.aiel_domain_sens,
                                       image_features,
                                       state_dir_std)
                if self.aiel_fusion_loss:
                    cls_score = [cls_score, cls_score_proj,
                                 self.classifier_aiel(aiel_fused)]
                    feat = [img_feature_last, img_feature,
                            img_feature_proj, aiel_fused]

            region_logits = None
            if self.use_sibe_region_loss:
                patch = image_features_proj[:, 1:]
                h, w = self.image_encoder.h_resolution, self.image_encoder.w_resolution
                grid = patch.reshape(patch.shape[0], h, w, patch.shape[-1])
                feats = []
                start = 0
                for end in self.sibe_q_split:
                    feats.append(grid[:, start:end].mean(dim=(1, 2)))
                    start = end
                feats = torch.stack(feats, dim=1)
                tf_id = self.text_features_id.to(feats.dtype)
                tf_src = self.text_features_src.to(feats.dtype)
                lid_r = torch.einsum('brd,cd->brc', feats, tf_id)
                lsrc_r = torch.einsum('brd,cd->brc', feats, tf_src)
                ldom_r = None
                if self.use_sibe_factorized:
                    tf_dom = self.text_features_domain.to(feats.dtype)
                    ldom_r = torch.einsum('brd,cd->brc', feats, tf_dom)
                if self.use_sibe_rc:
                    region_w = self.sibe_rc_sens * (1.0 - self.sibe_rc_reliability)
                    # Domain risk uses its own prior A_r^D; reusing the state
                    # sensitivity A_r^S would not be a domain-weighted KL.
                    region_w_domain = (self.sibe_region_domain_sens *
                                       (1.0 - self.sibe_rc_reliability))
                    region_rel = self.sibe_rc_reliability
                else:
                    region_w = torch.ones(len(self.sibe_q_split), device=feats.device)
                    region_w_domain = region_w
                    region_rel = None
                with torch.no_grad():
                    feat_norm = feats.norm(dim=-1).mean(dim=0)
                    id_dir = nn.functional.normalize(tf_id.float(), dim=-1)
                    src_dir = nn.functional.normalize(tf_src.float(), dim=-1)
                    anchor_cos = (id_dir * src_dir).sum(dim=-1).mean()
                    region_diag = {'feat_norm': feat_norm,
                                   'anchor_cos': anchor_cos}
                region_logits = (lid_r, lsrc_r, ldom_r, region_w, region_rel,
                                 region_w_domain, region_diag)

            if isinstance(cls_score, list):
                score_out = cls_score
            else:
                score_out = [cls_score, cls_score_proj]
            if isinstance(feat, list):
                feat_out = feat
            else:
                feat_out = [img_feature_last, img_feature, img_feature_proj]
            return (score_out, feat_out,
                    img_feature_proj, logits_id, logits_src, logits_domain,
                    sibe_weights, region_logits, aiel_out)

        if self.use_aiel and self.aiel_retrieval:
            if self.aiel_retrieval_mode == 'global':
                return torch.cat([img_feature, img_feature_proj], dim=1)
            if self.aiel_retrieval_mode == 'concat':
                slots_out = nn.functional.normalize(
                    aiel_512.float(), dim=-1).reshape(
                        img_feature.shape[0], -1)
                return torch.cat([
                    nn.functional.normalize(img_feature_proj.float(), dim=-1),
                    slots_out], dim=1)
            if aiel_fused is not None:
                return aiel_fused
        if self.neck_feat == 'after':
            return torch.cat([feat, feat_proj], dim=1)
        return torch.cat([img_feature, img_feature_proj], dim=1)

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        own = self.state_dict()
        skipped = []
        for i in param_dict:
            key = i.replace('module.', '')
            # cached anchors are rebuilt at Stage-2 start
            if key not in own or own[key].shape != param_dict[i].shape:
                skipped.append(key)
                continue
            own[key].copy_(param_dict[i])
        if skipped:
            print('Skipped {} non-matching key(s): {}'.format(len(skipped), skipped[:8]))
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


def make_model(cfg, num_class, camera_num, view_num):
    model = build_transformer(num_class, camera_num, view_num, cfg)
    return model


from .clip import clip


def load_clip_to_cpu(backbone_name, h_resolution, w_resolution, vision_stride_size):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution,
                             vision_stride_size)
    return model


class PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding, cfg=None):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx:, :])
        self.num_class = num_class
        self.n_ctx = n_ctx
        self.n_cls_ctx = n_cls_ctx
        self.context_length = tokenized_prompts.shape[1]

        # ------------------------------------------------------------------
        # SCNI: a fixed source-state block is inserted before "." to form the
        # source-bias prompt.  The learnable identity context (``cls_ctx``) and
        # every token before the insertion are shared with the ID-only prompt.
        # ------------------------------------------------------------------
        self.use_sibe = bool(cfg is not None and getattr(cfg.MODEL, 'SIBE', False))
        self.use_state = bool(cfg is not None and
                              (getattr(cfg.MODEL, 'SCNI', False) or self.use_sibe))
        native_state = cfg.MODEL.NATIVE_STATE if cfg is not None else 'walk'
        walk_text = cfg.MODEL.STATE_WALK_TEXT if cfg is not None else 'walking on foot'
        ride_text = cfg.MODEL.STATE_RIDE_TEXT if cfg is not None else 'riding a bicycle'
        if native_state not in ('walk', 'ride'):
            raise ValueError(
                "MODEL.NATIVE_STATE must be 'walk' or 'ride', got {!r}".format(native_state))
        self.native_state = native_state
        self.state_texts = {'walk': walk_text, 'ride': ride_text}

        state_embs = {}
        for key in ('walk', 'ride'):
            ids = clip.tokenize(self.state_texts[key]).cuda()
            eot = int(ids.argmax(dim=-1)[0].item())
            with torch.no_grad():
                emb = token_embedding(ids).type(dtype)
            # keep only the words between [SOS] and [EOS]
            state_embs[key] = emb[0, 1:eot, :].unsqueeze(0).contiguous()

        n_walk = state_embs['walk'].shape[1]
        n_ride = state_embs['ride'].shape[1]
        if n_walk != n_ride:
            raise ValueError(
                "STATE_WALK_TEXT ({!r}) and STATE_RIDE_TEXT ({!r}) must tokenize to the "
                "same number of CLIP tokens, got {} and {}.".format(
                    walk_text, ride_text, n_walk, n_ride))
        self.n_state = n_walk

        self.register_buffer("state_walk", state_embs['walk'])
        self.register_buffer("state_ride", state_embs['ride'])

        # Fixed source-domain block for the SIBE bias anchor.
        if cfg is not None:
            domain_text = cfg.MODEL.SIBE_DOMAIN_TEXT
        else:
            domain_text = 'in a market environment'
        domain_ids = clip.tokenize(domain_text).cuda()
        domain_eot = int(domain_ids.argmax(dim=-1)[0].item())
        with torch.no_grad():
            domain_emb = token_embedding(domain_ids).type(dtype)
        domain_tokens = domain_emb[0, 1:domain_eot, :].unsqueeze(0).contiguous()
        self.n_domain = domain_tokens.shape[1]
        self.register_buffer("domain_tokens", domain_tokens)

        # Prompt layout:
        #   ID-only : [SOS] "A photo of a" | ID ctx | "person" "." [EOS] pad
        #   source  : ... | "person" STATE "." [EOS] pad
        #   bias    : ... | "person" STATE DOMAIN "." [EOS] pad
        head_start = n_ctx + 1 + n_cls_ctx          # 9  -> "person"
        tail_start = head_start + 1                 # 10 -> "."
        tail_len_src = self.context_length - (tail_start + self.n_state)
        tail_len_domain = self.context_length - (tail_start + self.n_domain)
        tail_len_bias = self.context_length - (tail_start + self.n_state + self.n_domain)
        self.register_buffer("token_suffix_head", embedding[:, head_start:head_start + 1, :])
        self.register_buffer("token_suffix_tail", embedding[:, tail_start:tail_start + tail_len_src, :])
        self.register_buffer("token_suffix_tail_domain",
                             embedding[:, tail_start:tail_start + tail_len_domain, :])
        self.register_buffer("token_suffix_tail_bias", embedding[:, tail_start:tail_start + tail_len_bias, :])

        dummy_src = tokenized_prompts.new_full((1, self.n_state), 1)
        tokenized_prompts_src = torch.cat(
            [tokenized_prompts[:, :tail_start], dummy_src,
             tokenized_prompts[:, tail_start:tail_start + tail_len_src]], dim=1)
        dummy_domain = tokenized_prompts.new_full((1, self.n_domain), 1)
        tokenized_prompts_domain = torch.cat(
            [tokenized_prompts[:, :tail_start], dummy_domain,
             tokenized_prompts[:, tail_start:tail_start + tail_len_domain]], dim=1)
        dummy_bias = tokenized_prompts.new_full((1, self.n_state + self.n_domain), 1)
        tokenized_prompts_bias = torch.cat(
            [tokenized_prompts[:, :tail_start], dummy_bias,
             tokenized_prompts[:, tail_start:tail_start + tail_len_bias]], dim=1)

        self.tokenized_prompts_id = tokenized_prompts
        self.tokenized_prompts_src = tokenized_prompts_src
        self.tokenized_prompts_domain = tokenized_prompts_domain
        self.tokenized_prompts_bias = tokenized_prompts_bias
        self.eot_idx = tail_start + self.n_state + 1
        self.eot_idx_domain = tail_start + self.n_domain + 1
        self.eot_idx_bias = tail_start + self.n_state + self.n_domain + 1

        assert tokenized_prompts.shape[1] == self.context_length
        assert tokenized_prompts_src.shape[1] == self.context_length
        assert tokenized_prompts_domain.shape[1] == self.context_length
        assert tokenized_prompts_bias.shape[1] == self.context_length
        assert int(tokenized_prompts_src.argmax(dim=-1)[0].item()) == self.eot_idx
        assert int(tokenized_prompts_domain.argmax(dim=-1)[0].item()) == self.eot_idx_domain
        assert int(tokenized_prompts_bias.argmax(dim=-1)[0].item()) == self.eot_idx_bias

    def get_tokenized(self, mode):
        if mode == 'bias' and self.use_sibe:
            return self.tokenized_prompts_bias
        if mode == 'domain' and self.use_state:
            return self.tokenized_prompts_domain
        if mode == 'source' and self.use_state:
            return self.tokenized_prompts_src
        return self.tokenized_prompts_id

    def forward(self, label, mode='id'):
        """Build prompts for the ID-only, state, domain or bias condition."""
        if mode not in ('id', 'source', 'domain', 'bias'):
            raise ValueError("Unknown prompt mode {!r}".format(mode))
        if mode == 'bias' and not self.use_sibe:
            raise ValueError("bias prompt requires MODEL.SIBE=True")

        cls_ctx = self.cls_ctx[label]
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)

        if mode == 'id' or not self.use_state:
            suffix = self.token_suffix.expand(b, -1, -1)
            return torch.cat([prefix, cls_ctx, suffix], dim=1)

        if mode == 'domain':
            return torch.cat([
                prefix,
                cls_ctx,
                self.token_suffix_head.expand(b, -1, -1),      # "person"
                self.domain_tokens.expand(b, -1, -1),          # fixed domain words
                self.token_suffix_tail_domain.expand(b, -1, -1),
            ], dim=1)

        state = self.state_walk if self.native_state == 'walk' else self.state_ride
        if mode == 'bias':
            return torch.cat([
                prefix,
                cls_ctx,
                self.token_suffix_head.expand(b, -1, -1),    # "person"
                state.expand(b, -1, -1),                     # fixed state words
                self.domain_tokens.expand(b, -1, -1),        # fixed domain words
                self.token_suffix_tail_bias.expand(b, -1, -1),
            ], dim=1)

        return torch.cat([
            prefix,
            cls_ctx,
            self.token_suffix_head.expand(b, -1, -1),   # "person"
            state.expand(b, -1, -1),                    # fixed source-state words
            self.token_suffix_tail.expand(b, -1, -1),   # "." + [EOS] + padding
        ], dim=1)