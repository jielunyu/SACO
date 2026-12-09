from yacs.config import CfgNode as CN

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# -----------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

_C = CN()
# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Using cuda or cpu for training
_C.MODEL.DEVICE = "cuda"
# ID number of GPU
_C.MODEL.DEVICE_ID = '0'
# Name of backbone
_C.MODEL.NAME = 'resnet50'
# Last stride of backbone
_C.MODEL.LAST_STRIDE = 1
# Path to pretrained model of backbone
_C.MODEL.PRETRAIN_PATH = ''

# Use ImageNet pretrained model to initialize backbone or use self trained model to initialize the whole model
# Options: 'imagenet' , 'self' , 'finetune'
_C.MODEL.PRETRAIN_CHOICE = 'imagenet'

# If train with BNNeck, options: 'bnneck' or 'no'
_C.MODEL.NECK = 'bnneck'
# If train loss include center loss, options: 'yes' or 'no'. Loss with center loss has different optimizer configuration
_C.MODEL.IF_WITH_CENTER = 'no'

_C.MODEL.ID_LOSS_TYPE = 'softmax'
_C.MODEL.ID_LOSS_WEIGHT = 1.0
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0
_C.MODEL.I2T_LOSS_WEIGHT = 1.0

# -----------------------------------------------------------------------------
# Source-Conditioned Nuisance Invariance (SCNI, Stage-2 only)
# -----------------------------------------------------------------------------
# Two frozen text anchors share the same learnable identity context:
#   ID-only    : [ID] with no explicit state or domain description
#   source-bias: [ID] + the source motion-state description
# A one-way KL keeps the source-bias prediction close to the ID-only one, so
# the visual feature is not asked to rely on the explicit source condition.
_C.MODEL.SCNI = False
_C.MODEL.SCNI_LOSS_WEIGHT = 1.0
_C.MODEL.SCNI_TEMP = 1.0
# Native motion state of the *source* training set: 'walk' or 'ride'.
_C.MODEL.NATIVE_STATE = 'walk'
# The two state descriptions must tokenize to the same number of CLIP tokens.
_C.MODEL.STATE_WALK_TEXT = 'walking on foot'
_C.MODEL.STATE_RIDE_TEXT = 'riding a bicycle'

# -----------------------------------------------------------------------------
# SCIEA: State-Conditioned Identity Evidence Attenuation (SCIES v2)
# -----------------------------------------------------------------------------
# During Stage-2 training, a sampled patch token has its visual content moved
# part of the way toward its spatial-region mean:
#   e <- e - eta * m * (e - mean_r(e))
# The content is perturbed before the positional embedding is added, so every
# token keeps its own spatial position.  The token-selection probability is
# budget-matched across modes; a per-sample switch and a warm-up/ramp schedule
# keep part of the training stream unperturbed.
# mode: 'uniform' (random token selection control)
#       'state'   (state-sensitivity prior A_r, same total budget)
_C.MODEL.SCIES = False
_C.MODEL.SCIES_MODE = 'uniform'
# Mean per-token selection probability for the uniform mode.  In 'state' mode
# the prior is rescaled so that its weighted mean equals this value.
_C.MODEL.SCIES_P_MAX = 0.2
# eta in the residual attenuation; eta=1 is hard region-mean replacement.
_C.MODEL.SCIES_STRENGTH = 0.25
# Per-sample probability of applying the operator at all.
_C.MODEL.SCIES_APPLY_PROB = 0.5
# No intervention during the first N epochs; then ramp over the next M epochs.
_C.MODEL.SCIES_WARMUP_EPOCHS = 5
_C.MODEL.SCIES_RAMP_EPOCHS = 5
# Cumulative row boundaries of upper / middle / lower spatial regions for a
# 16x8 grid.  These are coarse spatial partitions, not anatomical parts.
_C.MODEL.SCIES_REGION_SPLIT = [2, 8, 16]
# Prior state sensitivity A_r for the source motion state.
_C.MODEL.SCIES_WALK_SENS = [0.1, 0.25, 0.6]
_C.MODEL.SCIES_RIDE_SENS = [0.1, 0.35, 1.0]

# -----------------------------------------------------------------------------
# State-Perturbed Asymmetric Consistency (PSAC, twin-stream Stage-2)
# -----------------------------------------------------------------------------
# The clean stream keeps the full image and provides the standard ID/triplet/
# I2T supervision.  A second, perturbed stream runs the same encoder with the
# SCIEA operator enabled and is trained with
#   KL(sg(P_clean) || P_perturb)
# so the encoder must recover identity evidence from the remaining regions.
_C.MODEL.PERTURB_STREAM = False
_C.MODEL.PERTURB_KL_WEIGHT = 1.0
_C.MODEL.PERTURB_KL_TEMP = 5.0

# -----------------------------------------------------------------------------
# SIBE: Source-Intrinsic Bias Erasure (text-level, single visual stream)
# -----------------------------------------------------------------------------
# The clean image is scored against two frozen text anchor sets that share the
# same learnable identity context:
#   pure : ID + "a photo of a person" (no state/domain words)
#   bias : ID + source state + source domain
# A one-way KL(sg(P_pure) || P_bias) on the I2T logits suppresses the semantic
# channels that respond to the source state/domain while keeping the full image.
# The optional q_i weights samples by how strongly the frozen Stage-1 encoder
# sees state evidence in the lower spatial region.
_C.MODEL.SIBE = False
_C.MODEL.SIBE_LOSS_WEIGHT = 1.0
_C.MODEL.SIBE_TEMP = 1.0
_C.MODEL.SIBE_DOMAIN_TEXT = 'in a market environment'
_C.MODEL.SIBE_USE_Q = True
_C.MODEL.SIBE_Q_TEXT = "a person's legs walking"
_C.MODEL.SIBE_Q_CENTER = 0.24
_C.MODEL.SIBE_Q_TEMP = 0.05

# Factorized SIBE: separate state-only and domain-only anchors and gates.
_C.MODEL.SIBE_FACTORIZED = False
_C.MODEL.SIBE_STATE_WEIGHT = 1.0
_C.MODEL.SIBE_DOMAIN_WEIGHT = 1.0
_C.MODEL.SIBE_Q_DOMAIN = True
_C.MODEL.SIBE_Q_DOMAIN_TEXT = 'a surveillance camera background'
_C.MODEL.SIBE_Q_DOMAIN_CENTER = 0.24
_C.MODEL.SIBE_Q_DOMAIN_TEMP = 0.05

# Optional local patch permutation on high-state-evidence samples.
_C.MODEL.SIBE_PATCH_SHUFFLE = False
_C.MODEL.SIBE_SHUFFLE_Q_THRESHOLD = 0.55

# Reliability-calibrated SIBE: region-level state evidence combined with the
# per-region identity reliability R_r and state-sensitivity prior A_r.
_C.MODEL.SIBE_RC = False
_C.MODEL.SIBE_RC_RELIABILITY = ''
# Optional substring of the Stage-1 checkpoint that produced the reliability
# file; a mismatch raises instead of silently reusing stale statistics.
_C.MODEL.SIBE_RC_EXPECT_STAGE1 = ''
_C.MODEL.SIBE_RC_MU = [0.0, 0.0, 0.0]
_C.MODEL.SIBE_RC_TAU = [0.02, 0.02, 0.02]
# Region-wise semantic invariance: per-region I2T KL, not only a global CLS KL.
_C.MODEL.SIBE_REGION_LOSS = False
_C.MODEL.SIBE_REGION_WEIGHT = 1.0
# The region-domain KL applies a global background anchor to every body
# region; it is off by default until its benefit is verified.
_C.MODEL.SIBE_REGION_DOMAIN_LOSS = False
# Separate budgets for the region state and region domain invariance terms.
# SIBE_REGION_WEIGHT remains an overall multiplier for backward compat.
_C.MODEL.SIBE_REGION_STATE_WEIGHT = 1.0
_C.MODEL.SIBE_REGION_DOMAIN_WEIGHT = 0.0
# Domain-sensitivity prior A_r^D for the region-domain KL.  The state
# sensitivity A_r^S must not be reused here; uniform is the neutral default
# until a domain-specific prior is measured.
_C.MODEL.SIBE_REGION_DOMAIN_SENS = [1.0, 1.0, 1.0]
# Region identity supervision: CE on each region's ID-anchor logits,
# weighted by the region's identity reliability.
_C.MODEL.SIBE_REGION_ID_LOSS = False
_C.MODEL.SIBE_REGION_ID_WEIGHT = 0.1
# Estimate q from a weakly augmented view that shares geometry with the
# strongly augmented student view (Random Erasing only on the latter).
_C.MODEL.SIBE_WEAK_VIEW = False
# ---------------------------------------------------------------------------
# AIEL: posterior region-query decoder on top of the RC-SIBE backbone.
# ---------------------------------------------------------------------------
_C.MODEL.AIEL = False
_C.MODEL.AIEL_NUM_QUERIES = 4
_C.MODEL.AIEL_NUM_HEADS = 8
_C.MODEL.AIEL_RC_WEIGHT = 1.0
_C.MODEL.AIEL_DOMAIN_WEIGHT = 0.0
_C.MODEL.AIEL_DIVERSITY_WEIGHT = 0.01
# Only attention overlaps above this cosine value are penalised, so queries
# may share torso/clothing evidence instead of being forced apart.
_C.MODEL.AIEL_DIV_MARGIN = 0.3
# Semantic null-space projection: pure state probes (without [ID]) are
# pushed away from every query slot, giving a direct gradient path.
_C.MODEL.AIEL_NULL_WEIGHT = 0.0
# Pull query slots toward the text-aligned global CLS direction before the
# null-space projection; without this the slots are nearly orthogonal to
# the pure text probes and SNP has no usable gradient.
_C.MODEL.AIEL_ALIGN_WEIGHT = 0.1
_C.MODEL.AIEL_NULL_WALK_TEXT = 'a person walking on foot'
_C.MODEL.AIEL_NULL_RIDE_TEXT = 'a person riding a bicycle'
# Break query symmetry with a spatial prior instead of i.i.d. noise.
_C.MODEL.AIEL_POS_INIT = False
# Data-dependent query initialisation: set each query to the mean patch
# feature of its horizontal band on a few training batches.
_C.MODEL.AIEL_DATA_INIT = False
_C.MODEL.AIEL_DATA_INIT_BATCHES = 4
# 'bands' (horizontal bands, positional), 'kmeans' (cluster prototypes,
# position-free) or 'global' (all-query mean, position-free).
_C.MODEL.AIEL_DATA_INIT_MODE = 'bands'
# Data init overwrites restored query parameters; skip it when resuming a
# Stage-2 run unless this is explicitly enabled.
_C.MODEL.AIEL_DATA_INIT_FORCE = False
# Lightweight per-query identity supervision.
_C.MODEL.AIEL_REGION_ID_WEIGHT = 0.0
# ---------------------------------------------------------------------------
# OT-AIEL: Sinkhorn evidence routing + slot-wise RC-SIBE.
# ---------------------------------------------------------------------------
_C.MODEL.AIEL_OT = False
_C.MODEL.AIEL_OT_EPS = 0.07
_C.MODEL.AIEL_OT_ITERS = 7
_C.MODEL.AIEL_OT_POS_BIAS = True
_C.MODEL.AIEL_OT_POS_BIAS_STRENGTH = 2.0
_C.MODEL.AIEL_DUSTBIN_MASS = 0.0
_C.MODEL.AIEL_NUM_PATCHES = 128
_C.MODEL.AIEL_SLOT_SIBE = False
_C.MODEL.AIEL_SLOT_STATE_WEIGHT = 1.0
_C.MODEL.AIEL_SLOT_DOMAIN_WEIGHT = 0.25
# Temperature of the slot-level KL only (base SIBE keeps MODEL.SIBE_TEMP).
# Smaller tau sharpens the identity target and raises the KL magnitude.
_C.MODEL.AIEL_SLOT_TEMP = 1.0
# Per-slot identity reliability R_k.  Must be recomputed for OT slots; the
# old three-region statistics must not be reused.
_C.MODEL.AIEL_SLOT_RELIABILITY = [0.3, 0.3, 0.3, 0.3]
_C.MODEL.AIEL_SLOT_RELIABILITY_FILE = ''
# Functional roles of the K evidence slots: 'id' (identity evidence),
# 'state' (state/pose/equipment evidence) or 'null' (background).  Empty
# list keeps every slot neutral (previous behaviour).
_C.MODEL.AIEL_SLOT_ROLES = []
_C.MODEL.AIEL_ORTH_WEIGHT = 0.0
# State-role slots are trained to encode the native state semantics
# (walk / ride) through the pure state text probes.
_C.MODEL.AIEL_STATE_SLOT_WEIGHT = 0.0
_C.MODEL.AIEL_STATE_SLOT_TEMP = 0.07
_C.MODEL.AIEL_DOMAIN_SENS = [1.0, 1.0, 1.0, 1.0]
_C.MODEL.AIEL_FUSION_LOSS = True
_C.MODEL.AIEL_RETRIEVAL = True
# Descriptor used at inference: 'fused' (W_f), 'concat' (global + slots),
# or 'global' (original CLIP-ReID descriptor).
_C.MODEL.AIEL_RETRIEVAL_MODE = 'fused'
# Per-query prior reliability (R_k) and state-evidence calibration.  The
# defaults copy the three fixed-region statistics and repeat the middle value.
_C.MODEL.AIEL_QUERY_RELIABILITY = [0.2429, 0.3109, 0.3091, 0.3109]
_C.MODEL.AIEL_Q_MU = [0.0248, 0.0155, 0.0060, 0.0155]
_C.MODEL.AIEL_Q_TAU = [0.0338, 0.0325, 0.0234, 0.0325]
# Slot-side dustbin: AIEL_DUSTBIN_MASS is the total mass of the reject row.
# 'text' computes a per-patch reject logit from frozen CLIP text concepts
# (background / bicycle / road / ...); 'none' disables the dustbin even when
# the mass is positive, instead of silently falling back to a scalar bias.
_C.MODEL.AIEL_REJECT_MODE = 'text'
_C.MODEL.AIEL_REJECT_TEXTS = [
    'a background scene',
    'a road surface',
    'a bicycle',
    'a motorcycle',
    'a car',
    'a sidewalk',
    'a wall',
    'trees and vegetation',
]
_C.MODEL.AIEL_REJECT_CENTER = 0.22
_C.MODEL.AIEL_REJECT_TEMP = 0.05
# Calibration for the frozen-teacher per-patch state evidence.
_C.MODEL.AIEL_PATCH_STATE_CENTER = 0.0
_C.MODEL.AIEL_PATCH_STATE_TEMP = 0.05
# Slot-level state evidence q_k is aggregated from the frozen teacher through
# the OT assignment ('teacher') or from the student slots ('student').
_C.MODEL.AIEL_SLOT_Q_SOURCE = 'teacher'
# Add a zero-initialised slot residual to the 512-D retrieval feature so the
# OT slots are not a dead branch when all auxiliary losses are off.
_C.MODEL.AIEL_SLOT_RESIDUAL = False
# Non-zero gate + zero projection: the descriptor is unchanged at init, but the
# projection receives gradient immediately (a zero gate would deadlock it).
_C.MODEL.AIEL_SLOT_RESIDUAL_INIT = 0.1
# Diagnostics: anchor variation ratio / gradient ratio (0 disables gradient
# diagnostics, otherwise compute every N iterations).
_C.MODEL.AIEL_ANCHOR_DIAG = True
_C.MODEL.AIEL_GRAD_DIAG_PERIOD = 0

_C.MODEL.METRIC_LOSS_TYPE = 'triplet'
# If train with multi-gpu ddp mode, options: 'True', 'False'
_C.MODEL.DIST_TRAIN = False
# If train with soft triplet loss, options: 'True', 'False'
_C.MODEL.NO_MARGIN = False
# If train with label smooth, options: 'on', 'off'
_C.MODEL.IF_LABELSMOOTH = 'on'
# If train with arcface loss, options: 'True', 'False'
_C.MODEL.COS_LAYER = False

# Transformer setting
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.DROP_OUT = 0.0
_C.MODEL.ATT_DROP_RATE = 0.0
_C.MODEL.TRANSFORMER_TYPE = 'None'
_C.MODEL.STRIDE_SIZE = [16, 16]

# SIE Parameter
_C.MODEL.SIE_COE = 3.0
_C.MODEL.SIE_CAMERA = False
_C.MODEL.SIE_VIEW = False

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
# Size of the image during training
_C.INPUT.SIZE_TRAIN = [384, 128]
# Size of the image during test
_C.INPUT.SIZE_TEST = [384, 128]
# Random probability for image horizontal flip
_C.INPUT.PROB = 0.5
# Random probability for random erasing
_C.INPUT.RE_PROB = 0.5
# Values to be used for image normalization
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
# Values to be used for image normalization
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
# Value of padding size
_C.INPUT.PADDING = 10

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# List of the dataset names for training, as present in paths_catalog.py
_C.DATASETS.NAMES = ('market1501')
# Root directory where datasets should be used (and downloaded if not found)
_C.DATASETS.ROOT_DIR = ('../data')


# -----------------------------------------------------------------------------
# DataLoader
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
# Number of data loading threads
_C.DATALOADER.NUM_WORKERS = 8
# Sampler for data loading
_C.DATALOADER.SAMPLER = 'softmax'
# Number of instance for one batch
_C.DATALOADER.NUM_INSTANCE = 16

# ---------------------------------------------------------------------------- #
# Solver
_C.SOLVER = CN()
_C.SOLVER.SEED = 1234
_C.SOLVER.MARGIN = 0.3

# stage1
# ---------------------------------------------------------------------------- #
# Name of optimizer
_C.SOLVER.STAGE1 = CN()

_C.SOLVER.STAGE1.IMS_PER_BATCH = 64

_C.SOLVER.STAGE1.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.STAGE1.MAX_EPOCHS = 100
# Base learning rate
_C.SOLVER.STAGE1.BASE_LR = 3e-4
# Momentum
_C.SOLVER.STAGE1.MOMENTUM = 0.9

# Settings of weight decay
_C.SOLVER.STAGE1.WEIGHT_DECAY = 0.0005
_C.SOLVER.STAGE1.WEIGHT_DECAY_BIAS = 0.0005

# warm up factor
_C.SOLVER.STAGE1.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.STAGE1.WARMUP_EPOCHS = 5
_C.SOLVER.STAGE1.WARMUP_LR_INIT = 0.01
_C.SOLVER.STAGE1.LR_MIN = 0.000016

_C.SOLVER.STAGE1.WARMUP_ITERS = 500
# method of warm up, option: 'constant','linear'
_C.SOLVER.STAGE1.WARMUP_METHOD = "linear"

_C.SOLVER.STAGE1.COSINE_MARGIN = 0.5
_C.SOLVER.STAGE1.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.STAGE1.CHECKPOINT_PERIOD = 10
# iteration of display training log
_C.SOLVER.STAGE1.LOG_PERIOD = 100
# epoch number of validation
# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 128, each GPU will
# contain 16 images per batch
# _C.SOLVER.STAGE1.IMS_PER_BATCH = 64
_C.SOLVER.STAGE1.EVAL_PERIOD = 10

# ---------------------------------------------------------------------------- #
# Solver
# stage1
# ---------------------------------------------------------------------------- #
_C.SOLVER.STAGE2 = CN()

_C.SOLVER.STAGE2.IMS_PER_BATCH = 64
# Name of optimizer
_C.SOLVER.STAGE2.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.STAGE2.MAX_EPOCHS = 100
# Base learning rate
_C.SOLVER.STAGE2.BASE_LR = 3e-4
# Whether using larger learning rate for fc layer
_C.SOLVER.STAGE2.LARGE_FC_LR = False
# Factor of learning bias
_C.SOLVER.STAGE2.BIAS_LR_FACTOR = 1
# Momentum
_C.SOLVER.STAGE2.MOMENTUM = 0.9
# Margin of triplet loss
# Learning rate of SGD to learn the centers of center loss
_C.SOLVER.STAGE2.CENTER_LR = 0.5
# Balanced weight of center loss
_C.SOLVER.STAGE2.CENTER_LOSS_WEIGHT = 0.0005

# Settings of weight decay
_C.SOLVER.STAGE2.WEIGHT_DECAY = 0.0005
_C.SOLVER.STAGE2.WEIGHT_DECAY_BIAS = 0.0005

# decay rate of learning rate
_C.SOLVER.STAGE2.GAMMA = 0.1
# decay step of learning rate
_C.SOLVER.STAGE2.STEPS = (40, 70)
# learning-rate multiplier for the randomly initialised AIEL decoder
_C.SOLVER.STAGE2.AIEL_LR_MULT = 5.0
# warm up factor
_C.SOLVER.STAGE2.WARMUP_FACTOR = 0.01
#  warm up epochs
_C.SOLVER.STAGE2.WARMUP_EPOCHS = 5
_C.SOLVER.STAGE2.WARMUP_LR_INIT = 0.01
_C.SOLVER.STAGE2.LR_MIN = 0.000016


_C.SOLVER.STAGE2.WARMUP_ITERS = 500
# method of warm up, option: 'constant','linear'
_C.SOLVER.STAGE2.WARMUP_METHOD = "linear"

_C.SOLVER.STAGE2.COSINE_MARGIN = 0.5
_C.SOLVER.STAGE2.COSINE_SCALE = 30

# epoch number of saving checkpoints
_C.SOLVER.STAGE2.CHECKPOINT_PERIOD = 10
# iteration of display training log
_C.SOLVER.STAGE2.LOG_PERIOD = 100
# epoch number of validation
_C.SOLVER.STAGE2.EVAL_PERIOD = 10
# Resume Stage 2 from this checkpoint (Stage 1 is skipped). '' = train from scratch.
_C.SOLVER.STAGE2.RESUME_WEIGHT = ''
# First epoch of a resumed Stage-2 run (1 = normal start from epoch 1).
_C.SOLVER.STAGE2.START_EPOCH = 1
# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 128, each GPU will
# contain 16 images per batch

# ---------------------------------------------------------------------------- #
# TEST
# ---------------------------------------------------------------------------- #

_C.TEST = CN()
# Number of images per batch during test
_C.TEST.IMS_PER_BATCH = 128
# If test with re-ranking, options: 'True','False'
_C.TEST.RE_RANKING = False
# Path to trained model
_C.TEST.WEIGHT = ""
# Which feature of BNNeck to be used for test, before or after BNNneck, options: 'before' or 'after'
_C.TEST.NECK_FEAT = 'after'
# Whether feature is nomalized before test, if yes, it is equivalent to cosine distance
_C.TEST.FEAT_NORM = 'yes'

# Name for saving the distmat after testing.
_C.TEST.DIST_MAT = "dist_mat.npy"
# Whether calculate the eval score option: 'True', 'False'
_C.TEST.EVAL = False
# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Path to checkpoint and saved log of trained model
_C.OUTPUT_DIR = ""
