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
# Causal state intervention (Stage-2 counterfactual text alignment)
# -----------------------------------------------------------------------------
# Inject a fixed walk/ride state token block into the prompt and align the image
# features with BOTH the native-state text and the opposite (counterfactual)
# state text.  Disabled by default so existing configs keep the original
# CLIP-ReID behaviour.
_C.MODEL.CAUSAL_STATE = False
# Native motion state of the *source* training set: 'walk' or 'ride'.
_C.MODEL.NATIVE_STATE = 'walk'
# Weight of the counterfactual image-text alignment loss.
_C.MODEL.I2T_CF_LOSS_WEIGHT = 1.0
# State descriptions used to build the causal dictionary.  The two strings
# must tokenize to the same number of CLIP tokens (checked at build time).
_C.MODEL.STATE_WALK_TEXT = 'walking on foot'
_C.MODEL.STATE_RIDE_TEXT = 'riding a bicycle'

# -----------------------------------------------------------------------------
# Conditional global counterfactual (latent-space de-biasing, no visual surgery)
# -----------------------------------------------------------------------------
# A second, DOMAIN condition block is appended to the prompt so that three text
# anchors exist per identity:
#   real      : ID + native state + source domain
#   cf_state  : ID + opposite state + source domain
#   cf_domain : ID + native state + generic surveillance domain
# The global CLS feature is aligned with all three; no patch-level probing,
# pooling or geometric removal is involved.
_C.MODEL.CF_DOMAIN = False
_C.MODEL.DOMAIN_REAL_TEXT = 'in a market environment'
_C.MODEL.DOMAIN_CF_TEXT = 'in a surveillance environment'
_C.MODEL.I2T_CF_DOMAIN_LOSS_WEIGHT = 1.0

# -----------------------------------------------------------------------------
# Bounded counterfactual intervention (on top of SACO v1: state CF only)
# -----------------------------------------------------------------------------
# Identity Oracle: a frozen copy of the Stage-1 visual encoder anchors the
# student feature so the counterfactual pull cannot drift away from identity.
_C.MODEL.IDENTITY_ORACLE = False
_C.MODEL.ANCHOR_LOSS_WEIGHT = 1.0
# EMA momentum of the self-evolving teacher. 0 disables the EMA update (the
# teacher then stays frozen at its initial weights).
_C.MODEL.EMA_MOMENTUM = 0.999
# Sample-level adaptive counterfactual weighting: q_i is derived from the CLIP
# similarity between the image and a region text (legs/feet), so samples without
# visible lower body receive little counterfactual pressure.
_C.MODEL.ADAPTIVE_CF = False
_C.MODEL.CF_REGION_TEXT = "a photo of a person's legs and feet"
_C.MODEL.CF_Q_CENTER = 0.24
_C.MODEL.CF_Q_TEMP = 0.02
# Polarise q into a soft curriculum: softmax(q / T) * B per batch
_C.MODEL.CF_Q_POLARIZE = False
_C.MODEL.CF_Q_POL_TEMP = 0.5
# Counterfactual INVARIANCE instead of alignment: penalise the KL divergence
# between the prediction distributions under the real and counterfactual text
# (P_real is stop-gradient).  Replaces the CE counterfactual term.
_C.MODEL.CF_INVARIANCE = False
_C.MODEL.INVARIANCE_LOSS_WEIGHT = 1.0
# Text-driven semantic null-space projection: push the 512-d projected CLS
# feature towards orthogonality with pure confounder text concepts.
_C.MODEL.NULL_SPACE = False
_C.MODEL.NULLSPACE_LOSS_WEIGHT = 0.5
_C.MODEL.NULL_DOMAIN_TEXT = 'a surveillance camera background'
_C.MODEL.NULL_RIDE_TEXT = 'riding a bicycle, wheels, handlebars'
_C.MODEL.NULL_WALK_TEXT = 'a person walking on foot'

# -----------------------------------------------------------------------------
# Asymmetric decoupling (identity vs. domain)
# -----------------------------------------------------------------------------
# Only the *domain* direction is addressed and softly orthogonalised.  The
# motion state is handled exclusively by the counterfactual text alignment:
# there is no state probe and no state orthogonal term.
_C.MODEL.ASYMMETRIC_DECOUPLING = False
# Deprecated alias kept so old configs still load (maps to asymmetric decoupling)
_C.MODEL.TRIPLE_ADDRESSING = False
_C.MODEL.ORTH_LOSS_WEIGHT = 0.5
# deprecated (no state orthogonality any more), kept for config compatibility
_C.MODEL.ORTH_MUTUAL_WEIGHT = 0.0
# softmax temperature of the patch-vs-probe attention
_C.MODEL.PROBE_TEMP = 0.1
# hard geometric removal at inference -- NOT recommended, kept for ablation only
_C.MODEL.EVAL_PURIFY = False
_C.MODEL.DOMAIN_PROBE_TEXT = 'surveillance camera environment, background'
# deprecated state-probe texts, kept so old configs still load (unused)
_C.MODEL.STATE_WALK_PROBE_TEXT = 'a person walking'
_C.MODEL.STATE_RIDE_PROBE_TEXT = 'a person riding a bicycle'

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
