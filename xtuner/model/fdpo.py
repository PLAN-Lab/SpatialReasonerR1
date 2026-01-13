# Fine-grained DPO (fDPO) Implementation
# Based on the paper's formulation for segment-level preference optimization

import torch
import torch.distributed as dist
import torch.nn.functional as F
from mmengine import MessageHub

from xtuner.parallel.sequence import (
    gather_forward_split_backward,
    get_sequence_parallel_group,
    get_sequence_parallel_world_size,
)

from .dpo import DPO


class FDPO(DPO):
    """Fine-grained DPO with segment-specific beta values for description and reasoning.
    
    This implements the fDPO algorithm from the paper, which applies different
    optimization strengths to description and reasoning segments based on their
    preference score differentials.
    
    Key equations:
    - β_s = β × [1 + α × (2w_s - 1)], where s ∈ {desc, reason}
    - L_fDPO = -log σ(β_desc * F_desc + β_reason * F_reason)
    
    Args:
        llm: The language model
        ref_llm: Reference model for DPO (optional, uses LoRA adapter if None)
        beta: Base DPO beta parameter (default: 0.1)
        alpha: Scaling amplitude for segment-specific betas (default: 0.5)
        loss_type: Type of DPO loss ('sigmoid', 'hinge', etc.)
        label_smoothing: Label smoothing parameter
        **kwargs: Additional arguments passed to parent DPO class
    """

    def __init__(
        self,
        llm,
        ref_llm=None,
        beta=0.1,
        alpha=0.5,  # Controls max scaling amplitude for segment betas
        loss_type="sigmoid",
        label_smoothing=0.0,
        **kwargs,
    ):
        super().__init__(
            llm=llm,
            ref_llm=ref_llm,
            beta=beta,
            loss_type=loss_type,
            label_smoothing=label_smoothing,
            **kwargs,
        )
        self.alpha = alpha

    def compute_segment_betas(self, w_desc, w_reason):
        """Compute segment-specific beta values using the fDPO formula.
        
        β_s = β × [1 + α × (2w_s - 1)]
        
        This maps w_s ∈ [0,1] to a scaling factor centered around 1:
        - w_s = 0.5 → β_s = β (no change)
        - w_s = 1.0 → β_s = β × (1 + α) (max amplification)
        - w_s = 0.0 → β_s = β × (1 - α) (max reduction)
        
        Args:
            w_desc: Weight for description segment (tensor or float)
            w_reason: Weight for reasoning segment (tensor or float)
            
        Returns:
            beta_desc, beta_reason: Segment-specific beta values
        """
        beta_desc = self.beta * (1 + self.alpha * (2 * w_desc - 1))
        beta_reason = self.beta * (1 + self.alpha * (2 * w_reason - 1))
        return beta_desc, beta_reason

    def get_segment_logps(
        self,
        policy_logps,  # bs, seqlen
        ref_logps,  # bs, seqlen
        loss_mask,  # bs, seqlen
        segment_mask,  # bs, seqlen - 1 for desc tokens, 2 for reason tokens, 0 for prompt
    ):
        """Compute log probabilities separately for description and reasoning segments.
        
        Args:
            policy_logps: Policy model log probabilities per token
            ref_logps: Reference model log probabilities per token
            loss_mask: Mask indicating which tokens contribute to loss
            segment_mask: Mask indicating segment type (0=prompt, 1=desc, 2=reason)
            
        Returns:
            Tuple of (policy_chosen_logps, policy_rejected_logps, 
                     reference_chosen_logps, reference_rejected_logps) for each segment,
            plus a flag indicating if reasoning segment exists
        """
        # Remove last token (shifted for next-token prediction)
        policy_logps = policy_logps[:, :-1]
        ref_logps = ref_logps[:, :-1]
        loss_mask = loss_mask[:, :-1]
        segment_mask = segment_mask[:, :-1]
        
        # Create segment-specific masks
        desc_mask = (segment_mask == 1).float() * loss_mask
        reason_mask = (segment_mask == 2).float() * loss_mask
        
        # Check if any reasoning tokens exist
        has_reason = reason_mask.sum() > 0
        
        # Compute segment-specific log probabilities
        # Sum log probs within each segment
        policy_desc_logps = (policy_logps * desc_mask).sum(-1)
        policy_reason_logps = (policy_logps * reason_mask).sum(-1)
        ref_desc_logps = (ref_logps * desc_mask).sum(-1)
        ref_reason_logps = (ref_logps * reason_mask).sum(-1)
        
        # Handle IPO-style averaging if needed
        if self.loss_type == "ipo":
            desc_count = desc_mask.sum(-1).clamp(min=1)
            reason_count = reason_mask.sum(-1).clamp(min=1)
            policy_desc_logps = policy_desc_logps / desc_count
            policy_reason_logps = policy_reason_logps / reason_count
            ref_desc_logps = ref_desc_logps / desc_count
            ref_reason_logps = ref_reason_logps / reason_count
        
        # Split into chosen (even indices) and rejected (odd indices)
        # Data is organized as [chosen_0, rejected_0, chosen_1, rejected_1, ...]
        desc_results = (
            policy_desc_logps[::2],      # policy_chosen_desc
            policy_desc_logps[1::2],     # policy_rejected_desc
            ref_desc_logps[::2],         # reference_chosen_desc
            ref_desc_logps[1::2],        # reference_rejected_desc
        )
        
        reason_results = (
            policy_reason_logps[::2],    # policy_chosen_reason
            policy_reason_logps[1::2],   # policy_rejected_reason
            ref_reason_logps[::2],       # reference_chosen_reason
            ref_reason_logps[1::2],      # reference_rejected_reason
        )
        
        return desc_results, reason_results, has_reason

    def compute_fdpo_loss(
        self,
        desc_logps,  # (policy_chosen, policy_rejected, ref_chosen, ref_rejected) for desc
        reason_logps,  # (policy_chosen, policy_rejected, ref_chosen, ref_rejected) for reason
        beta_desc,
        beta_reason,
    ):
        """Compute the fDPO loss with segment-specific betas.
        
        L_fDPO = -log σ(β_desc * F_desc + β_reason * F_reason)
        
        where F_s = log(π_θ(R^p_s|x) / π_ref(R^p_s|x)) - log(π_θ(R^l_s|x) / π_ref(R^l_s|x))
        
        Args:
            desc_logps: Tuple of log probs for description segment
            reason_logps: Tuple of log probs for reasoning segment
            beta_desc: Beta value for description (scalar or tensor)
            beta_reason: Beta value for reasoning (scalar or tensor, can be 0 if no reasoning)
            
        Returns:
            loss: The fDPO loss value
            loss_dict: Dictionary with loss components for logging
        """
        policy_chosen_desc, policy_rejected_desc, ref_chosen_desc, ref_rejected_desc = desc_logps
        policy_chosen_reason, policy_rejected_reason, ref_chosen_reason, ref_rejected_reason = reason_logps
        
        # Compute F_desc and F_reason (log-ratio differences)
        # F_s = log(π_θ(R^p_s) / π_ref(R^p_s)) - log(π_θ(R^l_s) / π_ref(R^l_s))
        #     = (log π_θ(R^p_s) - log π_ref(R^p_s)) - (log π_θ(R^l_s) - log π_ref(R^l_s))
        
        F_desc = (policy_chosen_desc - ref_chosen_desc) - (policy_rejected_desc - ref_rejected_desc)
        F_reason = (policy_chosen_reason - ref_chosen_reason) - (policy_rejected_reason - ref_rejected_reason)
        
        # Handle case where beta_reason is 0 (no reasoning segment)
        if isinstance(beta_reason, (int, float)) and beta_reason == 0:
            logits = beta_desc * F_desc
            F_reason = torch.zeros_like(F_desc)  # For logging
        else:
            # Combined logits with segment-specific betas
            # logits = β_desc * F_desc + β_reason * F_reason
            logits = beta_desc * F_desc + beta_reason * F_reason
        
        # Compute loss based on loss type
        if self.loss_type == "sigmoid":
            loss = (
                -F.logsigmoid(logits) * (1 - self.label_smoothing)
                - F.logsigmoid(-logits) * self.label_smoothing
            )
        elif self.loss_type == "robust":
            loss = (
                -F.logsigmoid(logits) * (1 - self.label_smoothing)
                + F.logsigmoid(-logits) * self.label_smoothing
            ) / (1 - 2 * self.label_smoothing)
        elif self.loss_type == "hinge":
            loss = torch.relu(1 - logits)
        elif self.loss_type == "ipo":
            loss = (logits - 1 / (2 * self.beta)) ** 2
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        # Compute rewards for logging (using combined beta for comparison)
        chosen_rewards_desc = beta_desc * (policy_chosen_desc - ref_chosen_desc)
        rejected_rewards_desc = beta_desc * (policy_rejected_desc - ref_rejected_desc)
        chosen_rewards_reason = beta_reason * (policy_chosen_reason - ref_chosen_reason)
        rejected_rewards_reason = beta_reason * (policy_rejected_reason - ref_rejected_reason)
        
        # Total rewards
        chosen_rewards = chosen_rewards_desc + chosen_rewards_reason
        rejected_rewards = rejected_rewards_desc + rejected_rewards_reason
        
        reward_acc = (chosen_rewards > rejected_rewards).float().mean()
        
        # Convert beta values to tensors for logging (mmengine requires tensors)
        if torch.is_tensor(beta_desc):
            beta_desc_log = beta_desc.mean()
        else:
            beta_desc_log = torch.tensor(beta_desc, device=F_desc.device, dtype=F_desc.dtype)
        
        if torch.is_tensor(beta_reason):
            beta_reason_log = beta_reason.mean()
        else:
            beta_reason_log = torch.tensor(beta_reason, device=F_desc.device, dtype=F_desc.dtype)
        
        loss_dict = {
            "loss": loss,
            "chosen_rewards": chosen_rewards.mean(),
            "rejected_rewards": rejected_rewards.mean(),
            "reward_acc": reward_acc,
            "reward_margin": (chosen_rewards - rejected_rewards).mean(),
            # fDPO-specific logging
            "F_desc": F_desc.mean(),
            "F_reason": F_reason.mean(),
            "beta_desc": beta_desc_log,
            "beta_reason": beta_reason_log,
        }
        
        return loss_dict

    def compute_loss(self, data, data_samples=None):
        """Compute the fDPO loss with segment-specific optimization.
        
        This method extends the parent DPO compute_loss to handle:
        1. Segment masks for desc/reason separation
        2. Per-sample W_desc and W_reason weights
        3. Segment-specific beta computation and loss
        
        If segment information is not available, falls back to standard DPO.
        """
        # Check if we have fDPO-specific data
        segment_mask = data.pop("segment_mask", None)
        w_desc = data.pop("W_desc", None)
        w_reason = data.pop("W_reason", None)
        
        # If no segment information, fall back to standard DPO
        if segment_mask is None or w_desc is None or w_reason is None:
            return super().compute_loss(data, data_samples)
        
        # Shift labels and prepare masks (same as parent DPO)
        data["labels"] = torch.cat(
            (data["labels"][:, 1:], torch.zeros_like(data["labels"][:, :1])), dim=1
        )
        
        all_loss_mask = (data["labels"] != -100)
        
        # Also shift segment_mask to align with shifted labels
        segment_mask = torch.cat(
            (segment_mask[:, 1:], torch.zeros_like(segment_mask[:, :1])), dim=1
        )
        
        if get_sequence_parallel_world_size() > 1:
            data = self._split_for_sequence_parallel(data)
        
        # Get logits from policy and reference models
        all_logits = self.llm(**data).logits
        with torch.no_grad():
            if self.ref_llm is None:
                with self.llm.disable_adapter():
                    all_ref_logits = self.llm(**data).logits
            else:
                all_ref_logits = self.ref_llm(**data).logits
        
        # Compute per-token log probabilities
        labels = data["labels"]
        labels[labels == -100] = 0
        loss_mask = labels != 0
        policy_logps = self._gather_masked_logits(all_logits, labels, loss_mask)
        ref_logps = self._gather_masked_logits(all_ref_logits, labels, loss_mask)
        
        if get_sequence_parallel_world_size() > 1:
            policy_logps = gather_forward_split_backward(
                policy_logps,
                dim=1,
                sp_group=get_sequence_parallel_group(),
                grad_scale="up",
            )
            ref_logps = gather_forward_split_backward(
                ref_logps,
                dim=1,
                sp_group=get_sequence_parallel_group(),
                grad_scale="up",
            )
        
        # Get segment-specific log probabilities
        desc_logps, reason_logps, has_reason = self.get_segment_logps(
            policy_logps, ref_logps, all_loss_mask, segment_mask
        )
        
        # If no reasoning tokens exist, fall back to description-only (standard DPO behavior)
        if not has_reason:
            # Use only description segment with base beta
            return self.compute_fdpo_loss(
                desc_logps, reason_logps, self.beta, 0.0  # Zero weight for reason
            )
        

        if torch.is_tensor(w_desc):
            w_desc = w_desc[::2]  # Take from chosen samples
            w_reason = w_reason[::2]
        
        beta_desc, beta_reason = self.compute_segment_betas(w_desc, w_reason)
        
        # Compute fDPO loss
        loss_dict = self.compute_fdpo_loss(
            desc_logps, reason_logps, beta_desc, beta_reason
        )
        
        return loss_dict
