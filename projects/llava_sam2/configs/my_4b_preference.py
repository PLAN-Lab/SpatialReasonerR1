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
from xtuner.model.fdpo import FDPO  # Use fine-grained DPO for segment-level optimization

from peft import LoraConfig
from third_parts.mmdet.models.losses import DiceLoss, CrossEntropyLoss

from projects.llava_sam2.models.internvl import InternVL_Slowfast
from projects.llava_sam2.models import VideoLLaVASAMModel, SAM2TrainRunner, VideoLLaVASAMModel_zero3
from projects.llava_sam2.models.preprocess.image_resize import DirectResize

# Model
path = '/your/path/to/your/model'  # Using your Hugging Face model path
pretrained_pth = None

# Set work directory for saving checkpoints
work_dir = './work_dirs/your_dpo_checkpoint'  # DPO checkpoints will be saved here

# Data
template = "phi3_chat"
prompt_template = PROMPT_TEMPLATE.phi3_chat
max_length = 2048

# fDPO uses segment-specific betas: β_s = β × [1 + α × (2w_s - 1)]

#check prarams 
use_varlen_attn = False
dpo_loss_type = "sigmoid"  # DPO loss type
beta = 0.1  # Base DPO beta
alpha = 0.5  # fDPO scaling amplitude (controls max deviation from base beta)
label_smoothing = 0.0  # Label smoothing parameter

# Scheduler & Optimizer
batch_size = 1
accumulative_counts = 16
dataloader_num_workers = 0
max_epochs = 1 #3
optim_type = AdamW
lr = 5e-7  # 1e-7 for DPO training, recommended 5e-7
betas = (0.9, 0.999)
weight_decay = 0.05
max_norm = 1  # grad clip
warmup_ratio = 0.01 # 0.1 for warmup

# Save
save_steps = 3000
save_total_limit = 3  # Save more checkpoints


special_tokens = ['[SEG]', '<p>', '</p>', '<vp>', '</vp>']

# Define tokenizer configuration for model use
model_tokenizer_config = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=path,
    trust_remote_code=True,
    padding_side='right')

    # Define tokenizer configuration for dataset use
dataset_tokenizer_config = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=path,
    trust_remote_code=True,
    padding_side='right')

extra_image_processor = dict(
    type=DirectResize,
    target_length=1024,
)


model = dict(
    type=FDPO,  # Use fine-grained DPO for segment-level preference optimization
    use_varlen_attn=use_varlen_attn,
    loss_type=dpo_loss_type,
    beta=beta,
    alpha=alpha,  # fDPO scaling amplitude for segment-specific betas
    label_smoothing=label_smoothing,
    llm=dict(
        type=VideoLLaVASAMModel_zero3,
        pretrained_model_name_or_path=path,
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
        tokenizer=model_tokenizer_config,  # Using model-specific tokenizer configuration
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



# Your custom dataset
# MY_DATA_PATH = '/shared/aristotle/WPJS/Osprey-main/data/spatialVQA/annotations/merged_spatial_dataset_50w_new.json'
MY_IMAGE_PATH = '/your/path/to/your/image/folder'

'''
Original JSON format (old format - 400K_Classic_DPOtraining_new.jsonl):
{
  "ground_truth": "Correct, <region1> is larger in size than <region2>.",
  "file_name": "b8d07abcda7687aa.jpg",
  "id": "b8d07abcda7687aa",
  "prompt": "Is <region1> bigger than <region2>?",
  "chosen": "### Image Description:\nA red bus...\n### The final answer is: Yes, <region1> is bigger than <region2>.",
  "rejected":  " ... ... ",
  "height": 768,
  "width": 1024,
  "annotation": [{"bbox": [...], "segmentation": [...]}]
}

New JSON format (fDPO format - 400KDPO_VQAonly_graded.jsonl):
{
  "ground_truth": "<region1> is more to the right.",
  "file_name": "50a98e3ae5d5c076.jpg",
  "id": "50a98e3ae5d5c076",
  "prompt": "Between <region1> and <region2>, which one appears on the right side?",
  "chosen_desc": "<region1> is more to the right.",
  "chosen_reason": ".",
  "rejected_desc": "<region1> is more to the left.",
  "rejected_reason": ".",
  "height": 768,
  "width": 1024,
  "annotation": [{"bbox": [...], "segmentation": [...]}],
  "chosen_desc_score": 0.9,
  "chosen_reason_score": 0.8,
  "rejected_desc_score": 0.3,
  "rejected_reason_score": 0.2,
  "delta_desc_score": 0.6,
  "delta_reason_score": 0.6,
  "W_desc": 0.5,
  "W_reason": 0.5
}

spatial_dpo_map_fn transformed data format:
{
  "prompt": [{"role": "user", "content": "Is <region1> bigger than <region2>?"}],
  "chosen": [{"role": "assistant", "content": "### Image Description:\nA red bus..."}],
  "rejected": [{"role": "assistant", "content": "..."}],
  "file_name": "b8d07abcda7687aa.jpg",
  "id": "b8d07abcda7687aa",
  "height": 768,
  "width": 1024,
  "annotation": [{"bbox": [...], "segmentation": [...]}],
  # For fDPO (new format only):
  "W_desc": 0.5,
  "W_reason": 0.5,
  "chosen_desc": "...",
  "chosen_reason": "...",
  "rejected_desc": "...",
  "rejected_reason": "..."
}
'''

def spatial_dpo_map_fn(example):
    """
    A map function that supports both old format (chosen/rejected) and 
    new fDPO format (chosen_desc/chosen_reason/rejected_desc/rejected_reason).
    """
    prompt = [{
        'role': 'system',
        'content': 'You are a helpful vision language assistant that can understand both text and images. When describing regions, be detailed, accurate, and use spatial relationships to explain where objects are located.'
    }, {
        'role': 'user',
        'content': example['prompt']
    }]
    
    # Check if this is new fDPO format (has chosen_desc/chosen_reason) or old format (has chosen)
    if 'chosen_desc' in example and 'chosen_reason' in example:
        # New fDPO format: combine desc + reason into full response
        # Format: "Description: {desc}\n\nReasoning: {reason}" or just concatenate
        chosen_desc = example.get("chosen_desc", "")
        chosen_reason = example.get("chosen_reason", "")
        rejected_desc = example.get("rejected_desc", "")
        rejected_reason = example.get("rejected_reason", "")
        
        if chosen_reason.strip() == "":
            chosen_text = chosen_desc
        else:
            chosen_text = f"{chosen_desc}\n\n### Reasoning:\n{chosen_reason}"
            
        if rejected_reason.strip() == "":
            rejected_text = rejected_desc
        else:
            rejected_text = f"{rejected_desc}\n\n### Reasoning:\n{rejected_reason}"
        
        chosen = [{"role": "assistant", "content": chosen_text}]
        rejected = [{"role": "assistant", "content": rejected_text}]
        
        result = {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "image": example["file_name"],
            "annotation": example.get("annotation", []),
            "height": example.get("height", 0),
            "width": example.get("width", 0),
            # Pass through fDPO-specific fields for segment-level optimization
            "W_desc": example.get("W_desc", 0.5),
            "W_reason": example.get("W_reason", 0.5),
            "delta_desc_score": example.get("delta_desc_score", 0.0),
            "delta_reason_score": example.get("delta_reason_score", 0.0),
            # Also preserve the original segments for potential segment-level loss
            "chosen_desc": chosen_desc,
            "chosen_reason": chosen_reason,
            "rejected_desc": rejected_desc,
            "rejected_reason": rejected_reason,
        }
    else:
        # Old format with combined chosen/rejected
        chosen = [{"role": "assistant", "content": example["chosen"]}]
        rejected = [{"role": "assistant", "content": example["rejected"]}]
        
        result = {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "image": example["file_name"],
            "annotation": example.get("annotation", []),
            "height": example.get("height", 0),
            "width": example.get("width", 0),
        }
    
    return result


train_dataset = dict(
    type=build_preference_dataset,
    dataset=dict(
        type=load_jsonl_dataset,
        data_files='/your/path/to/your/data/file.jsonl', # Edit to your actual data path
    ),
    tokenizer=dataset_tokenizer_config,  # Using dataset-specific tokenizer configuration
    max_length=max_length,
    dataset_map_fn=spatial_dpo_map_fn,
    is_dpo=True,
    is_reward=False,
    reward_token_id=-1,
    num_proc=32, #32
    # Multimodal parameters
    image_folder=MY_IMAGE_PATH,
    multimodal=True,
    special_tokens=special_tokens,
    lazy_loading=True,  # Add this parameter to enable lazy loading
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

# Add dataset information hook
custom_hooks = [
    dict(type=DatasetInfoHook, tokenizer=dataset_tokenizer_config),  # Using dataset-specific tokenizer configuration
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