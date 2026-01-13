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
from transformers import AutoTokenizer
from datasets import load_dataset

from xtuner.dataset.collate_fns.preference_collate_fn import preference_collate_fn
from xtuner.dataset.preference_dataset import build_preference_dataset, load_jsonl_dataset
from xtuner.engine.hooks import DatasetInfoHook, EvaluateChatHook
from xtuner.engine.runner import TrainLoop
from projects.llava_sam2.models.sa2va_dpo import Sa2VA_DPO
from xtuner.utils import PROMPT_TEMPLATE, SYSTEM_TEMPLATE

from peft import LoraConfig
from third_parts.mmdet.models.losses import DiceLoss, CrossEntropyLoss

from projects.llava_sam2.models.internvl import InternVL_Slowfast
from projects.llava_sam2.models import VideoLLaVASAMModel, SAM2TrainRunner, VideoLLaVASAMModel_zero3
from projects.llava_sam2.models.preprocess.image_resize import DirectResize

#######################################################################
#                          PART 1  Settings                           #
#######################################################################
# Model
path = '/shared/aristotle/WPJS/Sa2VA/work_dirs/my_8b_gpuer_plusp'  # 使用你的Hugging Face模型路径
pretrained_pth = None

# Set work directory for saving checkpoints
work_dir = './work_dirs/sava_8b_dpo'  # DPO checkpoints will be saved here

# Data
template = "internlm2_chat"
prompt_template = PROMPT_TEMPLATE.internlm2_chat
max_length = 8192

# DPO 特有参数设置

#check prarams
use_varlen_attn = False
dpo_loss_type = "sigmoid"  # DPO损失类型
beta = 0.1  # DPO的beta参数
label_smoothing = 0.0  # 标签平滑参数

# Scheduler & Optimizer
batch_size = 1
accumulative_counts = 4
dataloader_num_workers = 8
max_epochs = 1 #3
optim_type = AdamW
lr = 4e-7  # 1e-7 对于DPO训练，使用较小的学习率，推荐5e-7
betas = (0.9, 0.999)
weight_decay = 0.05
max_norm = 1  # grad clip
warmup_ratio = 0.05 # 0.1

# Save
save_steps = 5000
save_total_limit = 3  # 保存更多检查点


special_tokens = ['[SEG]', '<p>', '</p>', '<vp>', '</vp>']

# 定义model使用的tokenizer配置
model_tokenizer_config = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=path,
    trust_remote_code=True,
    padding_side='right')

# 定义dataset使用的tokenizer配置
dataset_tokenizer_config = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=path,
    trust_remote_code=True,
    padding_side='right')

extra_image_processor = dict(
    type=DirectResize,
    target_length=1024,
)

#######################################################################
#            PART 2  Model & Tokenizer & Image Processor              #
#######################################################################

model = dict(
    type=Sa2VA_DPO,
    use_varlen_attn=use_varlen_attn,
    loss_type=dpo_loss_type,
    beta=beta,
    label_smoothing=label_smoothing,
    llm=dict(
        type=VideoLLaVASAMModel_zero3,
        special_tokens=special_tokens,
        frozen_sam2_decoder=True,
        mllm=dict(
            type=InternVL_Slowfast,
            model_path=path,
            freeze_llm=False,
            freeze_visual_encoder=True,
            llm_lora=dict(
                type=LoraConfig,
                r=128,
                lora_alpha=256,
                lora_dropout=0.05,
                bias='none',
                task_type='CAUSAL_LM'),
            special_tokens=special_tokens,
        ),
        tokenizer=model_tokenizer_config,  # 使用model专用的tokenizer配置
        grounding_encoder=dict(
            type=SAM2TrainRunner,
        ),
        loss_mask=dict(
            type=CrossEntropyLoss,
            use_sigmoid=True,
            reduction='mean',
            loss_weight=2.0),
        loss_dice=dict(
            type=DiceLoss,
            use_sigmoid=True,
            activate=True,
            reduction='mean',
            naive_dice=True,
            eps=1.0,
            loss_weight=0.5),
        pretrained_pth=pretrained_pth,
        bs=batch_size,
    ),
)

#######################################################################
#                      PART 3  Dataset & Dataloader                   #
#######################################################################

# 你的自定义数据集
# MY_DATA_PATH = '/shared/aristotle/WPJS/Osprey-main/data/spatialVQA/annotations/merged_spatial_dataset_50w_new.json'
MY_IMAGE_PATH = '/shared/aristotle/WPJS/SpatialRGPT-main/OpenSpatialDataset/spatialrgptimage'

'''
原json形式
{
  "ground_truth": "Correct, <region1> is larger in size than <region2>.",
  "file_name": "b8d07abcda7687aa.jpg",
  "id": "b8d07abcda7687aa",
  "prompt": "Is <region1> bigger than <region2>?",
  "chosen": "### Image Description:\nA red bus (<region2>) is partially submerged in a shallow river. The river flows from a hillside covered with vegetation (<region1>).\n\n### Rationales:\nWe need to compare the sizes of <region1> (the hillside) and <region2> (the bus).\n\n### Let's think step by step.\n### Step 1: Observe <region1>.\n<region1> encompasses a significant portion of the hillside, covering a large area.\n\n### Step 2: Observe <region2>.\n<region2> tightly bounds the bus, covering only the bus itself.\n\n### Step 3: Compare the sizes.\nVisually, <region1> is significantly larger than <region2>.\n\n### The final answer is: Yes, <region1> is bigger than <region2>.",
  "rejected":  " ... ... ",
  "height": 768,
  "width": 1024,
  "annotation": [{"bbox": [...], "segmentation": [...]}]
}

spatial_dpo_map_fn 转变后的数据形式
{
  "prompt": [{"role": "user", "content": "Is <region1> bigger than <region2>?"}],
  "chosen": [{"role": "assistant", "content": "### Image Description:\nA red bus..."}],
  "rejected": [{"role": "assistant", "content": "..."}],
  "file_name": "b8d07abcda7687aa.jpg",
  "id": "b8d07abcda7687aa",
  "height": 768,
  "width": 1024,
  "annotation": [{"bbox": [...], "segmentation": [...]}]
}
'''

def spatial_dpo_map_fn(example):
    prompt = [{
        'role': 'system',
        'content': 'You are a helpful vision language assistant that can understand both text and images. When describing regions, be detailed, accurate, and use spatial relationships to explain where objects are located.' # 添加更详细的系统提示
    }, {
        'role': 'user',
        'content': example['prompt']
    }]
    chosen = [{"role": "assistant", "content": example["chosen"]}]
    rejected = [{"role": "assistant", "content": example["rejected"]}]

    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "image": example["file_name"], # b8d07abcda7687aa.jpg
        "annotation": example["annotation"],
        "height": example["height"],
        "width": example["width"]
    }

# train_dataset = dict(
#     type=build_preference_dataset,
#     dataset=dict(
#         type=load_jsonl_dataset,
#         data_files='/shared/aristotle/WPJS/Sa2VA_DPO/data/spatialVQA-sft-300K-dpo.jsonl', # 待编辑为您实际的数据路径
#     ),
#     tokenizer=dataset_tokenizer_config,  # 使用dataset专用的tokenizer配置
#     max_length=max_length,
#     dataset_map_fn=spatial_dpo_map_fn,
#     is_dpo=True,
#     is_reward=False,
#     reward_token_id=-1,
#     num_proc=32,
#     # 多模态参数
#     image_folder=MY_IMAGE_PATH,
#     multimodal=True,
#     special_tokens=special_tokens,
# )


train_dataset = dict(
    type=build_preference_dataset,
    dataset=dict(
        type=load_jsonl_dataset,
        data_files='/shared/aristotle/WPJS/Sa2VA_DPO/data/400K_Classic_DPOtraining_new.jsonl', # 待编辑为您实际的数据路径
    ),
    tokenizer=dataset_tokenizer_config,  # 使用dataset专用的tokenizer配置
    max_length=max_length,
    dataset_map_fn=spatial_dpo_map_fn,
    is_dpo=True,
    is_reward=False,
    reward_token_id=-1,
    num_proc=32,
    # 多模态参数
    image_folder=MY_IMAGE_PATH,
    multimodal=True,
    special_tokens=special_tokens,
    lazy_loading=True,  # 添加这个参数启用延迟加载
)


train_dataloader = dict(
    batch_size=batch_size,
    num_workers=dataloader_num_workers,
    dataset=train_dataset,
    sampler=dict(type=DefaultSampler, shuffle=True),
    collate_fn=dict(
        type=preference_collate_fn,
        use_varlen_attn=use_varlen_attn
    )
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
# param_scheduler = [
#     dict(
#         type=LinearLR,
#         start_factor=1e-5,
#         by_epoch=True,
#         begin=0,
#         end=warmup_ratio * max_epochs,
#         convert_to_iter_based=True),
#     dict(
#         type=CosineAnnealingLR,
#         eta_min=0.0,
#         by_epoch=True,
#         begin=warmup_ratio * max_epochs,
#         end=max_epochs,
#         convert_to_iter_based=True)
# ]

param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=1e-5,
        by_epoch=True,
        begin=0,
        end=max_epochs,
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
# 添加数据集信息Hook
custom_hooks = [
    dict(type=DatasetInfoHook, tokenizer=dataset_tokenizer_config),  # 使用dataset专用的tokenizer配置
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
randomness = dict(seed=42, deterministic=False)  # 设置固定种子以提高可复现性

# set log processor
log_processor = dict(by_epoch=False)