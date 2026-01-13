import torch
from torch.nn.utils.rnn import pad_sequence

from xtuner.parallel.sequence import (
    get_sequence_parallel_world_size,
    pad_cumulative_len_for_sequence_parallel,
    pad_for_sequence_parallel,
)
from xtuner.utils import DEFAULT_PAD_TOKEN_INDEX, IGNORE_INDEX

def preference_collate_fn(
    instances,
    pad_index: int = DEFAULT_PAD_TOKEN_INDEX,
    return_hf_format: bool = False,
    use_varlen_attn: bool = False,
):
    """
    收集和处理DPO训练批次，支持多模态输入和区域掩码。

    Args:
        instances (Sequence[Dict]): 每条数据通常是 format_dpo_data(...) 的结果
        pad_index (int): 对 input_ids 做 pad 时的填充值
        return_hf_format (bool): 如为 True，直接返回扁平字典；否则包装为嵌套结构
        use_varlen_attn (bool): 是否启用 variable-length attention

    Returns:
        Dict: collate 后的批次
    """
    seq_parallel_world_size = get_sequence_parallel_world_size()
    ds_names = []

    # Collect fDPO weights if available (before splitting)
    w_desc_list = []
    w_reason_list = []
    has_fdpo = False
    
    # 如果不用varlen_attn，则拆分chosen/rejected
    if not use_varlen_attn:
        splited_instances = []
        for example in instances:
            pixel_values = example.get("pixel_values", None)
            g_pixel_values = example.get("g_pixel_values", None)
            prompt_masks = example.get("prompt_masks", None)  # 使用prompt_masks
            vp_overall_mask = example.get("vp_overall_mask", None)  # 添加vp_overall_mask
            frames_per_batch = example.get("frames_per_batch", None)
            
            # fDPO fields
            chosen_segment_mask = example.get("chosen_segment_mask", None)
            rejected_segment_mask = example.get("rejected_segment_mask", None)
            w_desc = example.get("W_desc", None)
            w_reason = example.get("W_reason", None)
            
            if w_desc is not None and w_reason is not None:
                has_fdpo = True
                # Repeat for chosen and rejected (same weights for both)
                w_desc_list.extend([w_desc, w_desc])
                w_reason_list.extend([w_reason, w_reason])

            # For fDPO: if segment_mask is missing but we have fDPO weights, 
            # create a default mask (all tokens = 1, i.e., all description)
            if chosen_segment_mask is None and w_desc is not None:
                chosen_len = len(example["chosen_ids"]) if hasattr(example["chosen_ids"], '__len__') else example["chosen_ids"].shape[0]
                chosen_segment_mask = [1] * chosen_len  # Default: all description
            if rejected_segment_mask is None and w_reason is not None:
                rejected_len = len(example["rejected_ids"]) if hasattr(example["rejected_ids"], '__len__') else example["rejected_ids"].shape[0]
                rejected_segment_mask = [1] * rejected_len  # Default: all description

            # chosen样本
            splited_instances.append({
                "input_ids": example["chosen_ids"],
                "labels": example["chosen_labels"],
                "pixel_values": pixel_values,
                "g_pixel_values": g_pixel_values,
                "prompt_masks": prompt_masks,  # 使用prompt_masks
                "vp_overall_mask": vp_overall_mask,  # 添加vp_overall_mask
                "frames_per_batch": frames_per_batch,
                "segment_mask": chosen_segment_mask,  # fDPO segment mask
            })

            # rejected样本
            splited_instances.append({
                "input_ids": example["rejected_ids"],
                "labels": example["rejected_labels"],
                "pixel_values": pixel_values,
                "g_pixel_values": g_pixel_values,
                "prompt_masks": prompt_masks,  # 使用prompt_masks
                "vp_overall_mask": vp_overall_mask,  # 添加vp_overall_mask
                "frames_per_batch": frames_per_batch,
                "segment_mask": rejected_segment_mask,  # fDPO segment mask
            })

            # 添加数据集名称
            ds_names.append(example.get("ds_name", None))

        instances = splited_instances
    else:
        # varlen_attn模式检查
        if len(instances) != 1:
            raise ValueError(
                f"use_varlen_attn=True要求batch_size=1，但得到{len(instances)}"
            )

    input_ids = []
    labels_list = []
    position_ids = []
    cumulative_len_list = []
    segment_mask_list = []  # fDPO segment masks

    # 图像/掩码收集
    pixel_values_aggregate = []
    g_pixel_values_aggregate = []
    prompt_masks_aggregate = []  # 使用prompt_masks
    vp_overall_mask_aggregate = []  # 添加vp_overall_mask
    frames_per_batch_aggregate = []
    has_images = False
    has_segment_masks = False

    for example in instances:
        # 收集基本文本字段
        input_id_tensor = torch.LongTensor(example["input_ids"]) if not isinstance(example["input_ids"], torch.Tensor) else example["input_ids"].long()
        input_ids.append(input_id_tensor)
        labels_list.append(torch.LongTensor(example["labels"]) if not isinstance(example["labels"], torch.Tensor) else example["labels"].long())
        
        # fDPO segment mask - ensure all items have a mask for consistency
        if "segment_mask" in example and example["segment_mask"] is not None:
            has_segment_masks = True
            if isinstance(example["segment_mask"], torch.Tensor):
                segment_mask_list.append(example["segment_mask"].long())
            else:
                segment_mask_list.append(torch.LongTensor(example["segment_mask"]))
        elif has_fdpo:
            # Create default segment mask if fDPO is enabled but mask is missing
            # Default: all tokens marked as description (1)
            has_segment_masks = True
            segment_mask_list.append(torch.ones(len(input_id_tensor), dtype=torch.long))

        # 变长注意力模式字段
        if use_varlen_attn:
            if "position_ids" not in example or "cumulative_len" not in example:
                raise KeyError("varlen_attn模式需要'position_ids'和'cumulative_len'字段!")
            position_ids.append(torch.LongTensor(example["position_ids"]))
            cumulative_len_list.append(torch.IntTensor(example["cumulative_len"]))
            num_samples = (len(example["cumulative_len"]) - 1) // 2
            ds_names.extend(example.get("ds_names", [None] * num_samples))

        # 收集图像和掩码字段
        if "pixel_values" in example and example["pixel_values"] is not None:
            pixel_values_aggregate.append(example["pixel_values"])
            has_images = True
        if "g_pixel_values" in example and example["g_pixel_values"] is not None:
            g_pixel_values_aggregate.append(example["g_pixel_values"])
        if "prompt_masks" in example and example["prompt_masks"] is not None:  # 使用prompt_masks
            prompt_masks_aggregate.append(example["prompt_masks"])
        if "vp_overall_mask" in example and example["vp_overall_mask"] is not None:  # 添加vp_overall_mask
            vp_overall_mask_aggregate.append(example["vp_overall_mask"])
        if "frames_per_batch" in example and example["frames_per_batch"] is not None:
            frames_per_batch_aggregate.extend(example["frames_per_batch"])

    # 填充序列
    ori_length = [len(ids) for ids in input_ids]
    if len(instances) > 1:
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_index)
        labels = pad_sequence(labels_list, batch_first=True, padding_value=IGNORE_INDEX)
        # Pad segment masks for fDPO (0 = prompt/padding, treated as no loss)
        if has_segment_masks and segment_mask_list:
            segment_mask = pad_sequence(segment_mask_list, batch_first=True, padding_value=0)
        else:
            segment_mask = None
    else:
        input_ids = torch.stack(input_ids, dim=0)
        labels = torch.stack(labels_list, dim=0)
        if has_segment_masks and segment_mask_list:
            segment_mask = torch.stack(segment_mask_list, dim=0)
        else:
            segment_mask = None

    # 处理注意力掩码和位置ID
    if use_varlen_attn:
        attention_mask = None
        position_ids = torch.stack(position_ids, dim=0)
    else:
        # 为普通模式构建attention_mask和position_ids
        attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, length in enumerate(ori_length):
            attention_mask[i, :length] = True

        bs, seq_len = input_ids.shape
        position_ids = torch.arange(seq_len).unsqueeze(0).long().repeat(bs, 1)

    # 序列并行处理
    if seq_parallel_world_size > 1:
        input_ids = pad_for_sequence_parallel(input_ids, pad_index)
        labels = pad_for_sequence_parallel(labels, IGNORE_INDEX)
        position_ids = pad_for_sequence_parallel(position_ids, 0)
        if attention_mask is not None:
            attention_mask = pad_for_sequence_parallel(attention_mask, 0)
        if segment_mask is not None:
            segment_mask = pad_for_sequence_parallel(segment_mask, 0)

        if use_varlen_attn:
            (cumulative_len_list, attention_mask) = pad_cumulative_len_for_sequence_parallel(
                cumulative_len_list
            )
        else:
            cumulative_len_list = None
    else:
        cumulative_len_list = None

    # 构建数据字典
    data_dict = {
        "input_ids": input_ids,
        "labels": labels,
        "position_ids": position_ids,
        "attention_mask": attention_mask,
        "ds_names": ds_names,
    }
    
    # Add fDPO-specific fields
    if segment_mask is not None:
        data_dict["segment_mask"] = segment_mask
    if has_fdpo and w_desc_list:
        data_dict["W_desc"] = torch.tensor(w_desc_list, dtype=torch.float32)
        data_dict["W_reason"] = torch.tensor(w_reason_list, dtype=torch.float32)

    # 添加变长注意力特有字段
    if use_varlen_attn and cumulative_len_list is not None:
        data_dict["cumulative_len"] = cumulative_len_list[0]
        max_seqlen = (cumulative_len_list[0][1:] - cumulative_len_list[0][:-1]).max().item()
        data_dict["max_seqlen"] = max_seqlen

    # 添加图像和掩码字段
    if has_images and pixel_values_aggregate:
        data_dict["pixel_values"] = pixel_values_aggregate
    if g_pixel_values_aggregate:
        data_dict["g_pixel_values"] = g_pixel_values_aggregate
    if prompt_masks_aggregate:  # 使用prompt_masks
        data_dict["prompt_masks"] = prompt_masks_aggregate
    if vp_overall_mask_aggregate:  # 添加vp_overall_mask
        data_dict["vp_overall_mask"] = vp_overall_mask_aggregate
    if frames_per_batch_aggregate:
        data_dict["frames_per_batch"] = frames_per_batch_aggregate


    # 根据return_hf_format选择返回格式
    if return_hf_format:
        return data_dict
    else:
        return {"data": data_dict, "data_samples": {"ds_names": ds_names}}