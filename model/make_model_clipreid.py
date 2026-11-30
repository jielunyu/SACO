import torch
import torch.nn as nn
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
_tokenizer = _Tokenizer()
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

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

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection 
        return x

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

        self.h_resolution = int((cfg.INPUT.SIZE_TRAIN[0]-16)//cfg.MODEL.STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT.SIZE_TRAIN[1]-16)//cfg.MODEL.STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL.STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual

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
            print('camera number is : {}'.format(view_num))

        dataset_name = cfg.DATASETS.NAMES
        self.prompt_learner = PromptLearner(num_classes, dataset_name, clip_model.dtype, clip_model.token_embedding, cfg, clip_model)
        self.text_encoder = TextEncoder(clip_model)

        # Asymmetric decoupling (identity vs. domain).  TRIPLE_ADDRESSING is a
        # deprecated alias for older configs.
        self.use_asym = bool(getattr(cfg.MODEL, 'ASYMMETRIC_DECOUPLING', False) or
                             getattr(cfg.MODEL, 'TRIPLE_ADDRESSING', False))
        self.use_triple = self.use_asym
        # hard geometric removal at inference is opt-in and off by default:
        # it removes structural priors along with the domain/state signal
        self.eval_purify = bool(getattr(cfg.MODEL, 'EVAL_PURIFY', False))
        self.probe_temp = float(getattr(cfg.MODEL, 'PROBE_TEMP', 0.05))

        # Bounded-intervention helpers (all opt-in, SACO v1 compatible)
        self.use_oracle = bool(getattr(cfg.MODEL, 'IDENTITY_ORACLE', False))
        self.use_adaptive_cf = bool(getattr(cfg.MODEL, 'ADAPTIVE_CF', False))
        self.cf_q_center = float(getattr(cfg.MODEL, 'CF_Q_CENTER', 0.24))
        self.cf_q_temp = float(getattr(cfg.MODEL, 'CF_Q_TEMP', 0.02))

        if self.use_oracle:
            # Self-evolving identity oracle: an EMA copy of the visual encoder.
            # Kept out of the module registry so it is not saved in checkpoints.
            # Stored in fp32 so the small EMA increments are not lost to fp16.
            import copy as _copy
            teacher = _copy.deepcopy(self.image_encoder).float()
            for p in teacher.parameters():
                p.requires_grad_(False)
            teacher.eval()
            self.__dict__['_teacher_encoder'] = teacher
        self.ema_momentum = float(getattr(cfg.MODEL, 'EMA_MOMENTUM', 0.0))

        if self.use_adaptive_cf:
            with torch.no_grad():
                region = clip_model.encode_text(
                    clip.tokenize(cfg.MODEL.CF_REGION_TEXT).cuda()).type(clip_model.dtype).detach().reshape(1, -1)
            self.register_buffer("cf_region_text", region)
            # q must be evaluated by a FROZEN CLIP encoder: the student feature
            # drifts during Stage-2, which would make a fixed-centre sigmoid
            # silently collapse to zero.
            import copy as _copy
            q_enc = _copy.deepcopy(self.image_encoder)
            for p in q_enc.parameters():
                p.requires_grad_(False)
            q_enc.eval()
            self.__dict__['_q_encoder'] = q_enc
        else:
            self.register_buffer("cf_region_text", torch.zeros(1, self.in_planes_proj))

        # Text-driven semantic null-space: pure confounder text concepts
        self.use_nullspace = bool(getattr(cfg.MODEL, 'NULL_SPACE', False))
        if self.use_nullspace:
            with torch.no_grad():
                null_texts = (cfg.MODEL.NULL_DOMAIN_TEXT,
                              cfg.MODEL.NULL_RIDE_TEXT,
                              cfg.MODEL.NULL_WALK_TEXT)
                null_embs = [clip_model.encode_text(clip.tokenize(t).cuda())
                             .type(clip_model.dtype).detach().reshape(1, -1) for t in null_texts]
            self.register_buffer("null_domain_text", null_embs[0])
            self.register_buffer("null_ride_text", null_embs[1])
            self.register_buffer("null_walk_text", null_embs[2])
        else:
            self.register_buffer("null_domain_text", torch.zeros(1, self.in_planes_proj))
            self.register_buffer("null_ride_text", torch.zeros(1, self.in_planes_proj))
            self.register_buffer("null_walk_text", torch.zeros(1, self.in_planes_proj))

        # Frozen text anchors used by the Stage-2 image-text alignment.
        # They are filled once by ``cache_text_features`` (called from the
        # Stage-2 processor) and never optimised: this keeps the identity
        # anchors stationary while the image encoder adapts.
        self.register_buffer("text_features_real", torch.zeros(num_classes, self.in_planes_proj))
        self.register_buffer("text_features_cf", torch.zeros(num_classes, self.in_planes_proj))
        self.register_buffer("text_features_cf_domain", torch.zeros(num_classes, self.in_planes_proj))
        self._text_features_ready = False

    def encode_text(self, label, is_counterfactual=False, mode=None):
        """Text features for ``label`` under one of the three text conditions."""
        prompts = self.prompt_learner(label, is_counterfactual=is_counterfactual, mode=mode)
        return self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)

    @torch.no_grad()
    def cache_text_features(self, chunk_size=256):
        """Pre-compute the class-wise text anchors for Stage-2 training.

        ``text_features_real``    : native state + source domain
        ``text_features_cf``      : opposite state + source domain
        ``text_features_cf_domain``: native state + generic surveillance domain
        (only built when ``MODEL.CF_DOMAIN`` is enabled; otherwise it is a copy
        of the real anchors).  All anchors are frozen during Stage 2.
        """
        device = self.classifier.weight.device
        labels = torch.arange(self.num_classes, device=device)
        was_training = self.training
        self.eval()

        def encode_all(mode):
            return torch.cat(
                [self.encode_text(labels[i:i + chunk_size], mode=mode)
                 for i in range(0, self.num_classes, chunk_size)], dim=0)

        with torch.cuda.amp.autocast(enabled=True):
            feats_real = encode_all('real')
            feats_cf = encode_all('cf_state') if self.prompt_learner.use_state else feats_real
            feats_cf_domain = encode_all('cf_domain') if self.prompt_learner.use_cf_domain else feats_real
        self.text_features_real = feats_real
        self.text_features_cf = feats_cf
        self.text_features_cf_domain = feats_cf_domain
        self._text_features_ready = True
        if was_training:
            self.train()

    def _domain_addressing(self, image_features, image_features_proj):
        """Address the domain component of the visual tokens.

        The domain probe lives in CLIP's joint 512-d space, which is exactly the
        space of ``image_features_proj`` (projected patch tokens).  Attention is
        computed between the normalised projected tokens and the normalised
        probe, and the same weights pool the 768-d vision tokens so that the
        domain component lives in the same space as the CLS identity feature.

        The motion state is deliberately *not* addressed here: it is handled by
        the counterfactual text alignment only.
        """
        patch_proj = image_features_proj[:, 1:, :]
        patch_vis = image_features[:, 1:, :]

        patch_proj_n = nn.functional.normalize(patch_proj.float(), dim=-1)
        probe = self.prompt_learner.get_domain_probe()
        probe_n = nn.functional.normalize(probe.float(), dim=-1)              # [1, 512]
        probe_n = probe_n.expand(patch_proj_n.shape[0], -1).unsqueeze(-1)     # [B, 512, 1]
        attn = torch.softmax(
            torch.bmm(patch_proj_n, probe_n).squeeze(-1) / self.probe_temp,
            dim=1)                                                           # [B, N]
        attn = attn.to(patch_vis.dtype)
        v_domain = torch.bmm(attn.unsqueeze(1), patch_vis).squeeze(1)        # [B, 768]
        v_domain_proj = torch.bmm(attn.unsqueeze(1), patch_proj).squeeze(1)  # [B, 512]

        v_id = image_features[:, 0]                                          # [B, 768] CLS
        return v_id, v_domain, v_domain_proj

    @staticmethod
    def _remove_component(v, d, eps=1e-6):
        """Project the direction ``d`` out of every row of ``v``."""
        v32, d32 = v.float(), d.float()
        coef = (v32 * d32).sum(1, keepdim=True) / (d32 * d32).sum(1, keepdim=True).clamp_min(eps)
        return (v32 - coef * d32).to(v.dtype)

    @torch.no_grad()
    def update_ema_teacher(self):
        """EMA update of the self-evolving identity teacher (visual encoder only)."""
        if not self.use_oracle or self.ema_momentum <= 0:
            return
        teacher = self.__dict__.get('_teacher_encoder', None)
        if teacher is None:
            return
        m = self.ema_momentum
        for p_q, p_k in zip(self.image_encoder.parameters(), teacher.parameters()):
            p_k.data.mul_(m).add_(p_q.detach().data.float(), alpha=1.0 - m)

    def forward(self, x = None, label=None, get_image = False, get_text = False, cam_label= None, view_label=None,
                is_counterfactual=False, mode=None):
        if get_text == True:
            return self.encode_text(label, is_counterfactual=is_counterfactual, mode=mode)

        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x) 
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16':
                return image_features_proj[:,0]
        
        if self.model_name == 'RN50':
            teacher_feature = None
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1)
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            if cam_label != None and view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
            elif cam_label != None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label]
            elif view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[view_label]
            else:
                cv_embed = None
            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed)
            img_feature_last = image_features_last[:,0]
            img_feature = image_features[:,0]
            img_feature_proj = image_features_proj[:,0]
            teacher_feature = None
            if self.use_oracle:
                with torch.no_grad():
                    t_cv = cv_embed.float() if cv_embed is not None else None
                    _, t_features, _ = self.__dict__['_teacher_encoder'](x.float(), t_cv)
                teacher_feature = t_features[:, 0]

        feat = self.bottleneck(img_feature) 
        feat_proj = self.bottleneck_proj(img_feature_proj) 
        
        if self.training:
            if not self._text_features_ready:
                # Safety net: the Stage-2 processor normally caches these once
                # before the epoch loop, so this only fires on direct usage.
                self.cache_text_features()
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)

            # Frozen text anchors -> image-to-text logits.  ``logits_cf`` is the
            # counterfactual-state branch (same image, opposite motion state);
            # ``logits_cf_domain`` is the counterfactual-domain branch (native
            # state, generic surveillance environment).  Both act on the same
            # global CLS feature -- no visual surgery is involved.
            tf_real = self.text_features_real.to(img_feature_proj.dtype)
            logits_real = img_feature_proj @ tf_real.t()
            if self.prompt_learner.use_state:
                tf_cf = self.text_features_cf.to(img_feature_proj.dtype)
                logits_cf = img_feature_proj @ tf_cf.t()
            else:
                logits_cf = None
            if self.prompt_learner.use_cf_domain:
                tf_cfd = self.text_features_cf_domain.to(img_feature_proj.dtype)
                logits_cf_domain = img_feature_proj @ tf_cfd.t()
            else:
                logits_cf_domain = None

            # Asymmetric decoupling: (identity, domain) components used by the
            # domain orthogonal loss.  Only the ViT token layout is supported.
            orth = None
            if self.use_asym and self.model_name == 'ViT-B-16':
                orth = self._domain_addressing(image_features, image_features_proj)

            # Identity oracle: (student, frozen-teacher) features for L_anchor.
            anchor = None
            if self.use_oracle and teacher_feature is not None:
                anchor = (img_feature, teacher_feature)

            # Sample-level adaptive counterfactual weight q_i in (0, 1),
            # computed with the FROZEN CLIP encoder (stable across Stage-2).
            cf_weights = None
            if self.use_adaptive_cf:
                with torch.no_grad():
                    q_cv = cv_embed if cv_embed is not None else None
                    _, _, q_proj = self.__dict__['_q_encoder'](x, q_cv)
                    v = nn.functional.normalize(q_proj[:, 0].float(), dim=-1)
                    e = nn.functional.normalize(self.cf_region_text.float(), dim=-1)
                    sim = (v * e).sum(dim=-1)
                cf_weights = torch.sigmoid((sim - self.cf_q_center) / self.cf_q_temp)

            # Semantic null-space: squared cosine of the projected CLS feature
            # against pure confounder text concepts (domain / ride / walk).
            null_terms = None
            if self.use_nullspace:
                v_null = nn.functional.normalize(img_feature_proj.float(), dim=-1)
                terms = 0.0
                for p in (self.null_domain_text, self.null_ride_text, self.null_walk_text):
                    pn = nn.functional.normalize(p.float(), dim=-1)
                    terms = terms + (v_null * pn).sum(dim=-1).pow(2)
                null_terms = terms

            return ([cls_score, cls_score_proj],
                    [img_feature_last, img_feature, img_feature_proj],
                    img_feature_proj, logits_real, logits_cf, logits_cf_domain,
                    orth, anchor, cf_weights, null_terms)

        else:
            if self.use_asym and self.eval_purify and self.model_name == 'ViT-B-16':
                # Optional ablation only: remove the domain direction from the
                # retrieval descriptor.  Off by default -- it also removes the
                # structural prior used to localise people.
                _, v_domain, v_domain_proj = self._domain_addressing(
                    image_features, image_features_proj)
                img_feature = self._remove_component(img_feature, v_domain)
                img_feature_proj = self._remove_component(img_feature_proj, v_domain_proj)
                feat = self.bottleneck(img_feature)
                feat_proj = self.bottleneck_proj(img_feature_proj)

            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                return torch.cat([feat, feat_proj], dim=1)
            else:
                return torch.cat([img_feature, img_feature_proj], dim=1)


    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        own = self.state_dict()
        skipped = []
        for i in param_dict:
            key = i.replace('module.', '')
            # buffers such as the cached text anchors are rebuilt at Stage-2
            # start, and probe buffers did not exist in older checkpoints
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

    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)

    return model

class PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding, cfg=None, clip_model=None):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)


        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx: , :])
        self.num_class = num_class
        self.n_ctx = n_ctx
        self.n_cls_ctx = n_cls_ctx
        self.context_length = tokenized_prompts.shape[1]

        # ------------------------------------------------------------------
        # Causal state dictionary (Stage-2 counterfactual intervention).
        # Two *fixed* CLIP token blocks describe the motion state of a person.
        # They are frozen embeddings, not learnable parameters, so the identity
        # context tokens stay the only trainable prompt part (Stage 1 unchanged).
        # ------------------------------------------------------------------
        if cfg is None:
            use_state, native_state = False, 'walk'
            walk_text, ride_text = 'walking on foot', 'riding a bicycle'
        else:
            use_state = bool(cfg.MODEL.CAUSAL_STATE)
            native_state = cfg.MODEL.NATIVE_STATE
            walk_text = cfg.MODEL.STATE_WALK_TEXT
            ride_text = cfg.MODEL.STATE_RIDE_TEXT

        if native_state not in ('walk', 'ride'):
            raise ValueError(
                "MODEL.NATIVE_STATE must be 'walk' or 'ride', got {!r}".format(native_state))

        self.use_state = use_state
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

        # fixed (non-learnable) state tokens, shape [1, n_state, D]
        self.register_buffer("state_walk", state_embs['walk'])
        self.register_buffer("state_ride", state_embs['ride'])

        # ------------------------------------------------------------------
        # Conditional global counterfactual: a second, fixed DOMAIN condition
        # block.  Both domain texts must tokenize to the same length so the
        # three text variants share one prompt layout.
        # ------------------------------------------------------------------
        self.use_cf_domain = bool(cfg is not None and getattr(cfg.MODEL, 'CF_DOMAIN', False))
        if self.use_cf_domain and not use_state:
            raise ValueError("MODEL.CF_DOMAIN requires MODEL.CAUSAL_STATE")
        if cfg is not None:
            domain_real_text = cfg.MODEL.DOMAIN_REAL_TEXT
            domain_cf_text = cfg.MODEL.DOMAIN_CF_TEXT
        else:
            domain_real_text = 'in a market environment'
            domain_cf_text = 'in a surveillance environment'

        domain_embs = {}
        for key, text in (('real', domain_real_text), ('cf', domain_cf_text)):
            ids = clip.tokenize(text).cuda()
            eot = int(ids.argmax(dim=-1)[0].item())
            with torch.no_grad():
                emb = token_embedding(ids).type(dtype)
            domain_embs[key] = emb[0, 1:eot, :].unsqueeze(0).contiguous()
        if domain_embs['real'].shape[1] != domain_embs['cf'].shape[1]:
            raise ValueError(
                "DOMAIN_REAL_TEXT ({!r}) and DOMAIN_CF_TEXT ({!r}) must tokenize to the "
                "same number of CLIP tokens, got {} and {}.".format(
                    domain_real_text, domain_cf_text,
                    domain_embs['real'].shape[1], domain_embs['cf'].shape[1]))
        self.n_domain = domain_embs['real'].shape[1]
        self.register_buffer("domain_real_tokens", domain_embs['real'])
        self.register_buffer("domain_cf_tokens", domain_embs['cf'])

        # ------------------------------------------------------------------
        # Asymmetric decoupling: a single fixed *domain* probe.  There is no
        # state probe -- the motion state is handled by the counterfactual text
        # alignment only.
        # ------------------------------------------------------------------
        self.use_asym = bool(cfg is not None and
                             (cfg.MODEL.ASYMMETRIC_DECOUPLING or cfg.MODEL.TRIPLE_ADDRESSING))
        # backwards-compatible name used elsewhere in the model
        self.use_triple = self.use_asym
        domain_text = cfg.MODEL.DOMAIN_PROBE_TEXT if cfg is not None \
            else 'surveillance camera environment, background'
        if clip_model is not None:
            with torch.no_grad():
                domain_probe = clip_model.encode_text(
                    clip.tokenize(domain_text).cuda()).type(dtype).detach().reshape(1, -1)
        else:
            domain_probe = torch.zeros(1, ctx_dim, dtype=dtype)
        self.register_buffer("domain_probe", domain_probe)

        if use_state:
            # Prompt layout:
            #   [SOS] "A photo of a" | ID ctx | "person" | STATE (n) | DOMAIN (m) | "." [EOS] pad
            # e.g. "A photo of a <id> person walking on foot in a market environment."
            # The fixed blocks replace what was pure padding, so the context
            # length (77) and the EOS position stay fixed.
            head_start = n_ctx + 1 + n_cls_ctx          # 9  -> "person"
            tail_start = head_start + 1                 # 10 -> "."
            n_blocks = self.n_state + (self.n_domain if self.use_cf_domain else 0)
            tail_len = self.context_length - (n_ctx + 1 + n_cls_ctx + 1 + n_blocks)
            self.register_buffer("token_suffix_head", embedding[:, head_start:head_start + 1, :])
            self.register_buffer("token_suffix_tail", embedding[:, tail_start:tail_start + tail_len, :])

            # token ids with the fixed blocks inserted right before [EOS]; the
            # dummy ids are never embedded (only argmax -> EOS position is used)
            dummy = tokenized_prompts.new_full((1, n_blocks), 1)
            self.tokenized_prompts = torch.cat(
                [tokenized_prompts[:, :tail_start], dummy,
                 tokenized_prompts[:, tail_start:tail_start + tail_len]], dim=1)
            self.eot_idx = tail_start + n_blocks + 1  # tail[0] is "."
        else:
            self.eot_idx = int(tokenized_prompts.argmax(dim=-1)[0].item())

        assert self.tokenized_prompts.shape[1] == self.context_length

    def get_domain_probe(self):
        """Return the fixed domain probe for asymmetric decoupling."""
        if not hasattr(self, 'domain_probe'):
            raise RuntimeError("PromptLearner was built without probes")
        return self.domain_probe

    def forward(self, label, is_counterfactual=False, mode=None):
        """Build prompts for one of three text conditions.

        ``mode`` is one of ``'real'``, ``'cf_state'`` (opposite motion state,
        same domain) or ``'cf_domain'`` (native state, generic surveillance
        domain).  ``is_counterfactual`` is kept as a backwards-compatible alias
        for ``mode='cf_state'``.
        """
        if mode is None:
            mode = 'cf_state' if is_counterfactual else 'real'
        if mode not in ('real', 'cf_state', 'cf_domain'):
            raise ValueError("Unknown prompt mode {!r}".format(mode))

        cls_ctx = self.cls_ctx[label]
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)

        if not self.use_state:
            suffix = self.token_suffix.expand(b, -1, -1)
            return torch.cat([prefix, cls_ctx, suffix], dim=1)

        native_walk = self.native_state == 'walk'
        if mode == 'real':
            state = self.state_walk if native_walk else self.state_ride
            domain = self.domain_real_tokens
        elif mode == 'cf_state':
            state = self.state_ride if native_walk else self.state_walk
            domain = self.domain_real_tokens
        else:  # cf_domain
            state = self.state_walk if native_walk else self.state_ride
            domain = self.domain_cf_tokens

        head = self.token_suffix_head.expand(b, -1, -1)
        tail = self.token_suffix_tail.expand(b, -1, -1)

        parts = [
            prefix,                     # [SOS] + "A photo of a"
            cls_ctx,                    # learnable identity context
            head,                       # "person"
            state.expand(b, -1, -1),    # fixed motion-state words
        ]
        if self.use_cf_domain:
            parts.append(domain.expand(b, -1, -1))   # fixed domain-condition words
        parts.append(tail)              # "." + [EOS] + padding

        return torch.cat(parts, dim=1) 

