# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json
import os
from datetime import timedelta
from functools import partial
from multiprocessing import Process, Queue
from typing import Callable, Dict, List, Union, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
import tqdm
from datasets import Dataset as HFDataset
from datasets import concatenate_datasets
from mmengine.config import Config, ConfigDict
from mmengine.logging import print_log
from mmengine.utils.misc import get_object_from_string
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from pycocotools import mask as maskUtils

from xtuner.registry import BUILDER, MAP_FUNC
from xtuner.utils import DEFAULT_IMAGE_TOKEN

from .huggingface import build_origin_dataset


def load_jsonl_dataset(data_files=None, data_dir=None, suffix=None):
    """Load dataset in jsonl format"""
    assert (data_files is not None) != (data_dir is not None)
    if data_dir is not None:
        data_files = os.listdir(data_dir)
        data_files = [os.path.join(data_dir, fn) for fn in data_files]
        if suffix is not None:
            data_files = [fp for fp in data_files if fp.endswith(suffix)]
    elif isinstance(data_files, str):
        data_files = [data_files]

    dataset_list = []
    for fp in data_files:
        with open(fp, encoding="utf-8") as file:
            if fp.endswith('.jsonl'):
                data = [json.loads(line) for line in file]
            else:
                data = json.load(file)
                if not isinstance(data, list):
                    data = [data]
        ds = HFDataset.from_list(data)
        dataset_list.append(ds)
    dataset = concatenate_datasets(dataset_list)
    return dataset


def tokenize(
        pair: Dict,
        tokenizer: AutoTokenizer,
        max_length: int,
        is_dpo: bool = True,
        is_reward: bool = False,
        reward_token_id: int = -1,
):
    """Text tokenization process, applicable for pure text scenarios"""
    prompt = tokenizer.apply_chat_template(
        pair["prompt"], tokenize=False, add_generation_prompt=True
    )
    chosen = tokenizer.apply_chat_template(
        pair["prompt"] + pair["chosen"], tokenize=False, add_generation_prompt=False
    )
    rejected = tokenizer.apply_chat_template(
        pair["prompt"] + pair["rejected"], tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    chosen_ids = tokenizer.encode(chosen, add_special_tokens=False)
    rejected_ids = tokenizer.encode(rejected, add_special_tokens=False)

    if len(chosen_ids) > max_length:
        chosen_ids = chosen_ids[:max_length]
    if len(rejected_ids) > max_length:
        rejected_ids = rejected_ids[:max_length]

    if is_reward:
        # reward label
        chosen_ids = chosen_ids + [reward_token_id]
        rejected_ids = rejected_ids + [reward_token_id]
        chosen_labels = [-100] * len(chosen_ids[:-1]) + [0]
        rejected_labels = [-100] * len(rejected_ids[:-1]) + [1]
    else:
        # dpo label
        prompt_len = min(len(prompt_ids), max_length)
        chosen_labels = [-100] * prompt_len + copy.deepcopy(chosen_ids[prompt_len:])
        rejected_labels = [-100] * prompt_len + copy.deepcopy(rejected_ids[prompt_len:])

    return {
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
        "chosen_labels": chosen_labels,
        "rejected_labels": rejected_labels,
    }


class PreferenceDataset(Dataset):
    """Text preference dataset base class for DPO training"""

    def __init__(
            self,
            dataset: HFDataset,
            tokenizer: AutoTokenizer,
            max_length: int,
            is_dpo: bool = True,
            is_reward: bool = False,
            reward_token_id: int = -1,
            num_proc: int = 32,
    ) -> None:
        self.max_length = max_length
        assert is_dpo != is_reward, "Only one of is_dpo and is_reward can be True"
        if is_reward:
            assert (
                    reward_token_id != -1
            ), "reward_token_id should be set if is_reward is True"

        self.is_dpo = is_dpo
        self.is_reward = is_reward
        self.reward_token_id = reward_token_id
        self.tokenized_pairs = []

        for tokenized_pair in _multi_progress(
                partial(
                    tokenize,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    is_reward=is_reward,
                    reward_token_id=reward_token_id,
                ),
                dataset,
                nproc=num_proc,
                task_num=len(dataset),
                chunksize=num_proc,
                description="Tokenizing dataset",
        ):
            self.tokenized_pairs.append(tokenized_pair)

    def __len__(self):
        return len(self.tokenized_pairs)

    def __getitem__(self, idx):
        return self.tokenized_pairs[idx]


class MultimodalPreferenceDataset(Dataset):
    """Multimodal preference dataset, supporting processing of images and region annotations"""
    # Special tokens
    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'
    VP_START_TOKEN = '<vp>'
    VP_END_TOKEN = '</vp>'

    # Image normalization parameters
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    # Modified __init__ for MultimodalPreferenceDataset
    def __init__(
            self,
            dataset: HFDataset,
            tokenizer: AutoTokenizer,
            max_length: int,
            image_folder: str,
            is_dpo: bool = True,
            is_reward: bool = False,
            reward_token_id: int = -1,
            num_proc: int = 32,
            special_tokens: List[str] = None,
            lazy_loading: bool = True,
            image_size: int = 448,
            patch_size: int = 14,
            downsample_ratio: float = 0.5,
            min_dynamic_patch: int = 1,
            max_dynamic_patch: int = 12,
            use_thumbnail: bool = True,
    ) -> None:
        """
        Initialize multimodal preference dataset

        Args:
            dataset: Dataset
            tokenizer: Tokenizer
            max_length: Maximum sequence length
            image_folder: Image folder path
            is_dpo: Whether the data is prepared for DPO training
            is_reward: Whether the data is prepared for reward model training
            reward_token_id: Reward token ID
            num_proc: Number of processing threads
            special_tokens: List of special tokens
            lazy_loading: Whether to use lazy image loading
            image_size: Image resize dimension
            patch_size: Image patch size
            downsample_ratio: Mask downsampling ratio
            min_dynamic_patch: Minimum dynamic patches
            max_dynamic_patch: Maximum dynamic patches
            use_thumbnail: Whether to use thumbnails
        """
        self.max_length = max_length
        self.image_folder = image_folder
        self.lazy_loading = lazy_loading

        assert is_dpo != is_reward, "Only one of is_dpo and is_reward can be True"
        if is_reward:
            assert reward_token_id != -1, "reward_token_id should be set if is_reward is True"

        self.is_dpo = is_dpo
        self.is_reward = is_reward
        self.reward_token_id = reward_token_id

        # Process tokenizer
        if isinstance(tokenizer, dict) or isinstance(tokenizer, Config) or isinstance(tokenizer, ConfigDict):
            self.tokenizer = BUILDER.build(tokenizer)
        else:
            self.tokenizer = tokenizer

        # Add special tokens
        if special_tokens is not None:
            self.tokenizer.add_tokens(special_tokens, special_tokens=True)

        # Initialize image processing parameters
        self.image_size = image_size
        self.patch_size = patch_size
        self.downsample_ratio = downsample_ratio
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        self.use_thumbnail = use_thumbnail
        self.patch_token = int((self.image_size // patch_size) ** 2 * (self.downsample_ratio ** 2))

        # Create image transformer, using named function instead of lambda
        self.transformer = T.Compose([
            T.Lambda(self._convert_to_rgb),  # Use named function instead of lambda
            T.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
        ])

        # Process dataset
        self.tokenized_pairs = []
        print_log(f"Processing {len(dataset)} items in multimodal preference dataset", logger="current")

        # Use parallel processing
        for item in tqdm.tqdm(dataset, desc="Processing dataset items"):
            processed_item = self.process_preference_item(item)
            if processed_item is not None:
                self.tokenized_pairs.append(processed_item)

        print_log(f"Processed {len(self.tokenized_pairs)} valid items", logger="current")

    # New serializable function, replacing lambda
    def _convert_to_rgb(self, img):
        """Convert image to RGB format"""
        if img.mode != 'RGB':
            return img.convert('RGB')
        return img


    def process_preference_item(self, item):
        """
        Process a preference item, including its multimodal components

        Args:
            item: An item from the dataset

        Returns:
            Processed item, including tokenized text and prepared image references
        """
        # Check required fields - support both "file_name" and "image" keys
        required_fields = ["prompt", "chosen", "rejected"]
        if not all(field in item for field in required_fields):
            print_log(f"Item missing required fields: {required_fields}", logger="current")
            return None
        
        # Check for image field (can be "file_name" or "image")
        if "file_name" not in item and "image" not in item:
            print_log(f"Item missing image field (file_name or image)", logger="current")
            return None

        # Prepare basic information
        result = {}

        # Extract text content
        prompt_content = self._extract_content(item["prompt"])
        chosen_content = self._extract_content(item["chosen"])
        rejected_content = self._extract_content(item["rejected"])

        # Add image and metadata references (support both "file_name" and "image" keys)
        result["image"] = item.get("image") or item.get("file_name")
        result["height"] = item.get("height", 0)
        result["width"] = item.get("width", 0)

        # Add annotation if available
        if "annotation" in item:
            result["annotation"] = item["annotation"]

        # Store original response texts (for subsequent region processing)
        result["prompt_text"] = prompt_content
        result["chosen_text"] = chosen_content
        result["rejected_text"] = rejected_content
        
        # Preserve fDPO-specific fields for fine-grained preference optimization
        fdpo_fields = ["W_desc", "W_reason", "delta_desc_score", "delta_reason_score",
                       "chosen_desc", "chosen_reason", "rejected_desc", "rejected_reason"]
        for field in fdpo_fields:
            if field in item:
                result[field] = item[field]

        return result

    def _extract_content(self, data):
        """Extract text content from responses of various formats"""
        if isinstance(data, str):
            return data

        if isinstance(data, list):
            if not data:
                return ""
            item = data[0]
            if isinstance(item, str):
                return item
            if isinstance(item, dict) and 'content' in item:
                return item['content']
            return str(item)

        if isinstance(data, dict):
            if 'content' in data:
                return data['content']
            # Return the first found string value
            for key, value in data.items():
                if isinstance(value, str):
                    return value

        return str(data)

    def annToMask(self, mask_ann, h, w):
        """Convert annotation to binary mask"""
        if isinstance(mask_ann, list):
            rles = maskUtils.frPyObjects(mask_ann, h, w)
            rle = maskUtils.merge(rles)
        elif isinstance(mask_ann['counts'], list):
            # Uncompressed RLE
            rle = maskUtils.frPyObjects(mask_ann, h, w)
        else:
            # RLE
            rle = mask_ann
        mask = maskUtils.decode(rle)
        return mask

    def decode_mask(self, object_masks, ori_height, ori_width):
        """Decode masks from annotation"""
        binary_masks = []
        for object_mask in object_masks:
            binary_mask = self.annToMask(object_mask, ori_height, ori_width)
            binary_masks.append(binary_mask)
        if len(binary_masks) == 0:
            return None
        masks = np.stack(binary_masks, axis=0)
        masks = torch.from_numpy(masks)
        return masks

    def _get_region_infos(self, masks):
        """Extract region information from masks"""
        # Resize mask to patch size
        masks = F.interpolate(
            masks.unsqueeze(0),
            size=(int(self.image_size // self.patch_size * self.downsample_ratio),
                  int(self.image_size // self.patch_size * self.downsample_ratio)),
            mode='nearest').squeeze(0)

        # Compute the pixel count for each region
        region_pixels = []
        for mask in masks:
            region_pixels.append(mask.bool().to(torch.int64).sum())

        return masks, region_pixels

    def _process_regions_text(self, text, n_regions, region_pixels):
        # print("text begin !!!!!!!", text)
        """Process text to include region information"""
        # Create region description header
        start_region_str = f'{DEFAULT_IMAGE_TOKEN} There are {n_regions} part regions in the picture: '

        # Add region tokens with pixel counts
        for i in range(n_regions):
            start_region_str = start_region_str + \
                               f"region{i + 1}" + self.VP_START_TOKEN + self.IMG_CONTEXT_TOKEN * region_pixels[
                                   i] + self.VP_END_TOKEN
            if i == n_regions - 1:
                start_region_str = start_region_str + '.\n'
            else:
                start_region_str = start_region_str + ', '

        # Add region information into the input text
        if DEFAULT_IMAGE_TOKEN in text:
            # Replace DEFAULT_IMAGE_TOKEN with our region information
            text = text.replace(DEFAULT_IMAGE_TOKEN, start_region_str)
        else:
            # If no image token, prepend region information
            text = start_region_str + text

        # print("text !!!!!!!", text)
        return text

    def dynamic_preprocess(self, image, min_patch, max_patch, image_size, use_thumbnail=True):
        """Dynamic image preprocessing based on patches"""
        # Simplified version, return resized image list
        images = [image]
        return images

    def load_and_process_image(self, image_file, height, width, annotation=None):
        """Load and process image and mask"""
        # Load image
        image_path = os.path.join(self.image_folder, image_file)
        try:
            image = Image.open(image_path).convert('RGB')
        except (FileNotFoundError, IOError) as e:
            print_log(f"Error loading image {image_path}: {e}", logger="current")
            return None, None, None, None

        # Process mask (if annotation provided)
        masks = None
        region_pixels = []
        if annotation:
            mask_anns = [anno.get("segmentation", None) for anno in annotation if "segmentation" in anno]
            if mask_anns:
                masks = self.decode_mask(mask_anns, height, width)
                if masks is not None:
                    masks, region_pixels = self._get_region_infos(masks)

        # Process image
        images = self.dynamic_preprocess(
            image,
            self.min_dynamic_patch,
            self.max_dynamic_patch,
            self.image_size,
            self.use_thumbnail
        )

        # Create pixel values tensor
        pixel_values = [self.transformer(img) for img in images]
        pixel_values = torch.stack(pixel_values)

        # Create overall mask for visual prompt
        vp_overall_mask = torch.tensor([False] * (len(images) - 1) + [True]) if len(images) > 1 else torch.tensor(
            [True])

        return pixel_values, masks, region_pixels, vp_overall_mask

    def __len__(self):
        return len(self.tokenized_pairs)

    def __getitem__(self, idx):
        """
        Get an item from the dataset.
        If lazy_loading is True, load and process image on demand.
        """
        item = self.tokenized_pairs[idx]

        # Load image and process mask
        if self.lazy_loading:
            image_file = item.get("image")
            height = item.get("height", 0)
            width = item.get("width", 0)
            annotation = item.get("annotation", None)

            if image_file:
                # Load and process image
                pixel_values, masks, region_pixels, vp_overall_mask = self.load_and_process_image(
                    image_file, height, width, annotation
                )

                # Handle load failure
                if pixel_values is None:
                    return self.__getitem__(0)  # Fallback to the first item

                # Add to return item
                item["pixel_values"] = pixel_values
                item["prompt_masks"] = masks
                item["vp_overall_mask"] = vp_overall_mask

                # Process region text (if mask exists)
                if masks is not None and len(region_pixels) > 0:
                    # Create image token string
                    num_image_tokens = pixel_values.shape[0] * self.patch_token
                    image_token_str = f'{self.IMG_START_TOKEN}{self.IMG_CONTEXT_TOKEN * num_image_tokens}{self.IMG_END_TOKEN}'

                    # Process prompt text
                    prompt_text = self._process_regions_text(
                        item["prompt_text"],
                        len(masks),
                        region_pixels
                    )

                    # Replace <image> with image token
                    if DEFAULT_IMAGE_TOKEN in prompt_text:
                        prompt_text = prompt_text.replace(DEFAULT_IMAGE_TOKEN, image_token_str)

                    # Process chosen and rejected texts (ensure region references remain unchanged)
                    chosen_text = item["chosen_text"]
                    rejected_text = item["rejected_text"]

                    # Apply chat template
                    prompt = self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt_text}],
                        tokenize=False,
                        add_generation_prompt=True
                    )

                    chosen = self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt_text},
                         {"role": "assistant", "content": chosen_text}],
                        tokenize=False,
                        add_generation_prompt=False
                    )

                    rejected = self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt_text},
                         {"role": "assistant", "content": rejected_text}],
                        tokenize=False,
                        add_generation_prompt=False
                    )

                    # Encode text to token IDs
                    prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
                    chosen_ids = self.tokenizer.encode(chosen, add_special_tokens=False)
                    rejected_ids = self.tokenizer.encode(rejected, add_special_tokens=False)

                    # Truncate if needed
                    if len(chosen_ids) > self.max_length:
                        chosen_ids = chosen_ids[:self.max_length]
                    if len(rejected_ids) > self.max_length:
                        rejected_ids = rejected_ids[:self.max_length]

                    # Create labels
                    prompt_len = min(len(prompt_ids), self.max_length)
                    chosen_labels = [-100] * prompt_len + chosen_ids[prompt_len:]
                    rejected_labels = [-100] * prompt_len + rejected_ids[prompt_len:]
                    
                    # Create segment masks for fDPO if segment info is available
                    # Segment mask values: 0=prompt, 1=description, 2=reasoning
                    chosen_segment_mask = None
                    rejected_segment_mask = None
                    
                    if "chosen_desc" in item and "chosen_reason" in item:
                        # Get original desc and reason texts
                        chosen_desc = item.get("chosen_desc", "")
                        chosen_reason = item.get("chosen_reason", "")
                        rejected_desc = item.get("rejected_desc", "")
                        rejected_reason = item.get("rejected_reason", "")
                        
                        # Tokenize description-only response to find boundary
                        chosen_desc_only = self.tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt_text},
                             {"role": "assistant", "content": chosen_desc}],
                            tokenize=False,
                            add_generation_prompt=False
                        )
                        rejected_desc_only = self.tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt_text},
                             {"role": "assistant", "content": rejected_desc}],
                            tokenize=False,
                            add_generation_prompt=False
                        )
                        
                        chosen_desc_ids = self.tokenizer.encode(chosen_desc_only, add_special_tokens=False)
                        rejected_desc_ids = self.tokenizer.encode(rejected_desc_only, add_special_tokens=False)
                        
                        # Create segment masks
                        # 0 for prompt tokens, 1 for desc tokens, 2 for reason tokens
                        chosen_segment_mask = [0] * prompt_len
                        desc_end = min(len(chosen_desc_ids), len(chosen_ids))
                        chosen_segment_mask.extend([1] * (desc_end - prompt_len))  # Description tokens
                        if len(chosen_ids) > desc_end:
                            chosen_segment_mask.extend([2] * (len(chosen_ids) - desc_end))  # Reasoning tokens
                        
                        rejected_segment_mask = [0] * prompt_len
                        desc_end_rej = min(len(rejected_desc_ids), len(rejected_ids))
                        rejected_segment_mask.extend([1] * (desc_end_rej - prompt_len))  # Description tokens
                        if len(rejected_ids) > desc_end_rej:
                            rejected_segment_mask.extend([2] * (len(rejected_ids) - desc_end_rej))  # Reasoning tokens
                        
                        item["chosen_segment_mask"] = chosen_segment_mask
                        item["rejected_segment_mask"] = rejected_segment_mask

                    # Update item
                    item["chosen_ids"] = chosen_ids
                    item["rejected_ids"] = rejected_ids
                    item["chosen_labels"] = chosen_labels
                    item["rejected_labels"] = rejected_labels

        # Return processed item
        result = {
            "chosen_ids": item.get("chosen_ids", []),
            "rejected_ids": item.get("rejected_ids", []),
            "chosen_labels": item.get("chosen_labels", []),
            "rejected_labels": item.get("rejected_labels", []),
            "pixel_values": item.get("pixel_values", None),
            "prompt_masks": item.get("prompt_masks", None),
            "vp_overall_mask": item.get("vp_overall_mask", None),
        }
        
        # Include fDPO-specific fields if available (for fine-grained DPO)
        fdpo_fields = ["W_desc", "W_reason", "delta_desc_score", "delta_reason_score",
                       "chosen_segment_mask", "rejected_segment_mask"]
        for field in fdpo_fields:
            if field in item:
                result[field] = item[field]

        # Ensure all IDs and masks are tensors (not lists)
        tensor_fields = ["chosen_ids", "rejected_ids", "chosen_labels", "rejected_labels",
                         "chosen_segment_mask", "rejected_segment_mask"]
        for key in tensor_fields:
            if key in result and result[key] is not None:
                if not isinstance(result[key], torch.Tensor) and result[key]:
                    result[key] = torch.tensor(result[key])

        return result


class PackedDatasetWrapper(Dataset):
    """Wrapper to pack multiple examples into one for improved efficiency"""

    def __init__(
            self, dataset, max_packed_length=16384, shuffle_before_pack=True
    ) -> None:
        super().__init__()
        self.max_packed_length = max_packed_length
        self.lengths = []
        self.data = []

        indices = np.arange(len(dataset))
        if shuffle_before_pack:
            np.random.shuffle(indices)

        data_bin = []
        bin_seq_len = 0
        removed = 0
        for idx in indices:
            data = dataset[int(idx)]
            cur_len = len(data["chosen_ids"]) + len(data["rejected_ids"])
            if cur_len > max_packed_length:
                print_log(
                    f"sequence length {cur_len} is "
                    f"larger than max_packed_length {max_packed_length}",
                    logger="current",
                )
                removed += 1
                continue
            if (bin_seq_len + cur_len) > max_packed_length and len(data_bin) > 0:
                self.data.append(data_bin)
                self.lengths.append(bin_seq_len)
                data_bin = []
                bin_seq_len = 0
            data_bin.append(data)
            bin_seq_len += cur_len

        if len(data_bin) > 0:
            self.data.append(data_bin)
            self.lengths.append(bin_seq_len)
        if removed > 0:
            print_log(
                f"removed {removed} samples because "
                f"of length larger than {max_packed_length}",
                logger="current",
            )
        print_log(
            f"The batch numbers of dataset is changed "
            f"from {len(dataset)} to {len(self)} after"
            " using var len attention.",
            logger="current",
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        pairs = self.data[index]
        input_ids, cu_seqlens, position_ids, labels = [], [0], [], []

        for pair in pairs:
            input_ids.extend(pair["chosen_ids"])
            input_ids.extend(pair["rejected_ids"])

            position_ids.extend(list(range(len(pair["chosen_ids"]))))
            position_ids.extend(list(range(len(pair["rejected_ids"]))))

            labels.extend(pair["chosen_labels"])
            labels.extend(pair["rejected_labels"])

            cu_seqlens.append(cu_seqlens[-1] + len(pair["chosen_ids"]))
            cu_seqlens.append(cu_seqlens[-1] + len(pair["rejected_ids"]))

        return {
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": position_ids,
            "cumulative_len": cu_seqlens,
        }


def _worker(
        tokenize_fun: Callable,
        data_queue: Queue,
        out_queue: Queue,
):
    """Worker function for multiprocessing"""
    while True:
        data_chunk = data_queue.get()

        if data_chunk is None:
            out_queue.put(None)
            break
        chunk_results = []
        for idx, data in data_chunk:
            chunk_results.append([idx, tokenize_fun(data)])
        out_queue.put(chunk_results)


def _chunk_data_to_queue(data_queue: Queue, data: List[Dict], chunk_size: int, nproc):
    """Split data into chunks for processing"""
    data_iter = iter(data)
    chunk_data = []
    while True:
        try:
            item = next(data_iter)
        except StopIteration:
            break
        chunk_data.append(item)
        if len(chunk_data) == chunk_size:
            data_queue.put(chunk_data)
            chunk_data = []
    if chunk_data:
        data_queue.put(chunk_data)

    for _ in range(nproc):
        data_queue.put(None)


def _multi_progress(tokenize_fun_p, dataset, nproc, task_num, chunksize, description):
    """Process dataset using multiple workers and display progress"""
    processes = []
    data_queue = Queue()
    output_queue = Queue()
    bar = tqdm.tqdm(total=task_num, desc=description)
    dataset = enumerate(dataset)
    _chunk_data_to_queue(data_queue, dataset, chunksize, nproc)
    for _ in range(nproc):
        process = Process(
            target=_worker, args=(tokenize_fun_p, data_queue, output_queue)
        )
        process.start()
        processes.append(process)

    results = []
    finished_process = 0
    while finished_process < nproc:
        chunk_results = output_queue.get()
        if chunk_results is None:
            finished_process += 1
            continue
        results.extend(chunk_results)
        bar.update(len(chunk_results))
        bar.refresh()
    results = map(lambda x: x[1], sorted(results, key=lambda x: x[0]))
    return results


def broad_cast_dataset(dataset):
    """Broadcast dataset in distributed training"""
    xtuner_dataset_timeout = timedelta(
        minutes=int(os.getenv("XTUNER_DATASET_TIMEOUT", default=60))
    )
    print_log(f"xtuner_dataset_timeout = {xtuner_dataset_timeout}", logger="current")
    using_dist = dist.is_available() and dist.is_initialized()
    if using_dist:
        # monitored barrier requires gloo process group to perform host-side sync.
        group_gloo = dist.new_group(backend="gloo", timeout=xtuner_dataset_timeout)
    if not using_dist or dist.get_rank() == 0:
        objects = [dataset]
    else:
        objects = [None]
    if using_dist:
        dist.monitored_barrier(group=group_gloo, timeout=xtuner_dataset_timeout)
        dist.broadcast_object_list(objects, src=0)
    return objects[0]


def map_dataset(dataset, dataset_map_fn, map_num_proc):
    """Apply mapping function to dataset"""
    if isinstance(dataset_map_fn, str):
        map_fn_obj = MAP_FUNC.get(dataset_map_fn) or get_object_from_string(
            dataset_map_fn
        )
        if map_fn_obj is not None:
            dataset_map_fn = map_fn_obj
        else:
            raise TypeError(
                "dataset_map_fn must be a function or a "
                "registered function's string in MAP_FUNC, "
                f"but got a string of '{dataset_map_fn}'"
            )

    dataset = dataset.map(dataset_map_fn, num_proc=map_num_proc)
    return dataset


def build_preference_dataset(
        dataset: str,
        tokenizer: AutoTokenizer,
        max_length: int,
        dataset_map_fn: Callable = None,
        is_dpo: bool = True,
        is_reward: bool = False,
        reward_token_id: int = -1,
        num_proc: int = 32,
        use_varlen_attn: bool = False,
        max_packed_length: int = 16384,
        shuffle_before_pack: bool = True,
        # Multimodal parameters
        image_folder: str = None,
        multimodal: bool = False,
        special_tokens: List[str] = None,
        lazy_loading: bool = True,
        # Performance options
        all_ranks_process: bool = True,  # If True, all ranks process data (avoids broadcast timeout)
) -> Dataset:
    """Build preference dataset for DPO training"""

    using_dist = dist.is_available() and dist.is_initialized()
    tokenized_ds = None
    
    # Determine if this rank should process data
    # If all_ranks_process=True, every rank processes data independently (avoids broadcast timeout for large datasets)
    # If all_ranks_process=False, only rank 0 processes and broadcasts (original behavior)
    should_process = all_ranks_process or (not using_dist or dist.get_rank() == 0)

    if should_process:
        # Build tokenizer if needed
        if isinstance(tokenizer, dict) or isinstance(tokenizer, Config) or isinstance(tokenizer, ConfigDict):
            tokenizer = BUILDER.build(tokenizer)

        # Load dataset
        dataset = build_origin_dataset(dataset, split="train")

        # Apply mapping function to dataset if provided
        if dataset_map_fn is not None:
            # Ensure dataset_map_fn is serializable
            if isinstance(dataset_map_fn, str):
                map_fn_obj = MAP_FUNC.get(dataset_map_fn) or get_object_from_string(
                    dataset_map_fn
                )
                if map_fn_obj is not None:
                    dataset_map_fn = map_fn_obj
                else:
                    raise TypeError(
                        "dataset_map_fn must be a function or a "
                        "registered function's string in MAP_FUNC, "
                        f"but got a string of '{dataset_map_fn}'"
                    )

            dataset = dataset.map(dataset_map_fn, num_proc=num_proc)

        # Select the appropriate dataset class based on the multimodal flag
        if multimodal and image_folder:
            print_log("Building multimodal preference dataset", logger="current")
            tokenized_ds = MultimodalPreferenceDataset(
                dataset=dataset,
                tokenizer=tokenizer,
                max_length=max_length,
                image_folder=image_folder,
                is_dpo=is_dpo,
                is_reward=is_reward,
                reward_token_id=reward_token_id,
                num_proc=num_proc,
                special_tokens=special_tokens,
                lazy_loading=lazy_loading,
            )
        else:
            print_log("Building pure text preference dataset", logger="current")
            tokenized_ds = PreferenceDataset(
                dataset=dataset,
                tokenizer=tokenizer,
                max_length=max_length,
                is_dpo=is_dpo,
                is_reward=is_reward,
                reward_token_id=reward_token_id,
                num_proc=num_proc,
            )

        # Pack dataset for variable length attention if needed
        if use_varlen_attn:
            tokenized_ds = PackedDatasetWrapper(
                dataset=tokenized_ds,
                max_packed_length=max_packed_length,
                shuffle_before_pack=shuffle_before_pack,
            )

    # Broadcast dataset to all processes in distributed setting
    # Skip broadcast if all ranks processed data independently
    if using_dist and not all_ranks_process:
        tokenized_ds = broad_cast_dataset(tokenized_ds)
    elif using_dist and all_ranks_process:
        # Just log completion - no barrier needed since each rank has its own data
        # Barrier can interfere with DeepSpeed initialization
        print_log(f"Rank {dist.get_rank()} finished processing dataset with {len(tokenized_ds)} items", logger="current")
    
    return tokenized_ds


def unpack_seq(seq, cu_seqlens):
    """Split packed sequence into list of sequences with different lengths"""
    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    subseqs = seq.split(seqlens)
    return subseqs
