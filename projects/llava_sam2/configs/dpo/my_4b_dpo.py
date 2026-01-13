from mmengine.dataset import DefaultSampler
from mmengine.hooks import (
    CheckpointHook,
    DistSamplerSeedHook,
    IterTimerHook,
    LoggerHook,
    ParamSchedulerHook,
)
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR, LinearLR
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

from xtuner.dataset.collate_fns.preference_collate_fn import preference_collate_fn
from xtuner.dataset.preference_dataset import build_preference_dataset
from xtuner.engine.hooks import DatasetInfoHook
from xtuner.engine.runner import TrainLoop
from xtuner.model.dpo import DPO
from xtuner.utils import PROMPT_TEMPLATE, SYSTEM_TEMPLATE
from xtuner.dataset.map_fns import template_map_fn_factory

from projects.llava_sam2.models.preprocess.image_resize import DirectResize
from projects.llava_sam2.datasets.Osprey_Dataset import OspreyPreferenceDataset
from projects.llava_sam2.models.internvl import InternVL_Slowfast
from projects.llava_sam2.models import SAM2TrainRunner

#######################################################################
#                          PART 1  Settings                           #
#######################################################################
# Model
path = '/shared/aristotle/WPJS/Sa2VA/hfmodel/Sa2VA-4B'  
pretrained_pth = None

# DPO Settings
dpo_loss_type = "sigmoid"  # One of ['sigmoid', 'hinge', 'ipo', 'kto_pair', 'sppo_hard', 'nca_pair', 'robust']
loss_beta = 0.1
label_smoothing = 0.0

# Data
prompt_template = PROMPT_TEMPLATE.phi3_chat
max_length = 8192

# Scheduler & Optimizer
batch_size = 1  # smaller batch size for DPO
accumulative_counts = 4
dataloader_num_workers = 2
max_epochs = 3
optim_type = AdamW
lr = 5e-7  # smaller learning rate for DPO
betas = (0.9, 0.999)
weight_decay = 0.05
max_norm = 1  # grad clip
warmup_ratio = 0.1

# Save
save_steps = 100
save_total_limit = 3

special_tokens = ['[SEG]', '<p>', '</p>', '<vp>', '</vp>', '<IMG_CONTEXT>']

#######################################################################
#                      PART 2  Model & Tokenizer                      #
#######################################################################
tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=path,
    trust_remote_code=True,
    padding_side='right')

# Updated model configuration for Sa2VA
model = dict(
    type=DPO,
    loss_type=dpo_loss_type,
    beta=loss_beta,
    label_smoothing=label_smoothing,
    llm=dict(
        type=InternVL_Slowfast,
        pretrained_model_name_or_path=path,  # This is what XTuner expects
        # model_path will be set to pretrained_model_name_or_path inside the model
        freeze_llm=False,
        freeze_visual_encoder=True,
        special_tokens=special_tokens,
        trust_remote_code=True,
        torch_dtype='bfloat16',
    ),
)

extra_image_processor = dict(
    type=DirectResize,
    target_length=1024,
)

#######################################################################
#                      PART 3  Dataset & Dataloader                   #
#######################################################################
# DPO training data
# PREFERENCE_DATA_PATH = '/shared/aristotle/WPJS/Sa2VA_DPO/data/sample_preference_data.jsonl'
# Use the original spatial dataset instead, which is what OspreyPreferenceDataset expects
PREFERENCE_DATA_PATH = '/shared/aristotle/WPJS/Osprey-main/data/spatialVQA/annotations/merged_spatial_dataset_50w_new.json'
MY_IMAGE_PATH = '/shared/aristotle/WPJS/SpatialRGPT-main/OpenSpatialDataset/spatialrgptimage'

train_dataset = dict(
    type=OspreyPreferenceDataset,
    image_folder=MY_IMAGE_PATH,
    data_path=PREFERENCE_DATA_PATH,
    tokenizer=tokenizer,
    max_length=max_length,
    special_tokens=special_tokens,
    lazy=True,
    repeats=1,
    template_map_fn=dict(type=template_map_fn_factory, template=prompt_template),
)

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=dataloader_num_workers,
    dataset=train_dataset,
    sampler=dict(type=DefaultSampler, shuffle=True),
    collate_fn=dict(type=preference_collate_fn),
)

#######################################################################
#                    PART 4  Scheduler & Optimizer                    #
#######################################################################
# optimizer
optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(
        type=optim_type, lr=lr, betas=betas, weight_decay=weight_decay),
    clip_grad=dict(max_norm=max_norm, error_if_nonfinite=False),
    accumulative_counts=accumulative_counts,
    loss_scale='dynamic',
    dtype='bfloat16'
)

# learning policy
param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=1e-5,
        by_epoch=True,
        begin=0,
        end=warmup_ratio * max_epochs,
        convert_to_iter_based=True),
    dict(
        type=CosineAnnealingLR,
        eta_min=0.0,
        by_epoch=True,
        begin=warmup_ratio * max_epochs,
        end=max_epochs,
        convert_to_iter_based=True)
]

# train, val, test setting
train_cfg = dict(type=TrainLoop, max_epochs=max_epochs)

#######################################################################
#                           PART 5  Runtime                           #
#######################################################################
# Only use DatasetInfoHook, remove EvaluateChatHook since it requires image context
custom_hooks = [
    dict(type=DatasetInfoHook, tokenizer=tokenizer),
]

# configure default hooks
default_hooks = dict(
    # record the time of every iteration.
    timer=dict(type=IterTimerHook),
    # print log every 10 iterations.
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=10),
    # enable the parameter scheduler.
    param_scheduler=dict(type=ParamSchedulerHook),
    # save checkpoint per `save_steps`.
    checkpoint=dict(
        type=CheckpointHook,
        save_optimizer=False,
        by_epoch=False,
        interval=save_steps,
        max_keep_ckpts=save_total_limit),
    # set sampler seed in distributed evrionment.
    sampler_seed=dict(type=DistSamplerSeedHook),
)

# configure environment
env_cfg = dict(
    # whether to enable cudnn benchmark
    cudnn_benchmark=False,
    # set multi process parameters
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    # set distributed parameters
    dist_cfg=dict(backend='nccl'),
)

# set visualizer
visualizer = None

# set log level
log_level = 'INFO'

# load from which checkpoint
load_from = None

# whether to resume training from the loaded checkpoint
resume = False

# Defaults to use random seed and disable `deterministic`
randomness = dict(seed=42, deterministic=False)  # Set fixed seed for reproducibility

# set log processor
log_processor = dict(by_epoch=False) 