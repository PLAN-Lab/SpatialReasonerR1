<p align="center">
  <img src="images/logo.png" width="25%"/>
</p>

<div align="center">

<a href="https://plan-lab.github.io/spatialreasoner/"><img src="https://img.shields.io/badge/Project-Page-blue?style=for-the-badge&logo=googlechrome&logoColor=white"></a>
<a href="https://arxiv.org/pdf/2506.21656"><img src="https://img.shields.io/badge/Arxiv-2506.21656-red?style=for-the-badge&logo=arxiv&logoColor=white"></a>
<a href="https://huggingface.co/PLAN-Lab/SpatialReasoner-R1"><img src="https://img.shields.io/badge/Hugging%20Face-Model-yellow?style=for-the-badge&logo=huggingface&logoColor=black"></a>

</div>

# $\color{orange}{\textbf{{[NeurIPS 2025]}}}$ Fine-Grained Preference Optimization Improves Spatial Reasoning in VLMs 
#### [`Yifan Shen`](https://shenyifans.github.io/)<sup>1</sup>, Yuanzhe Liu<sup>2</sup>, Jingyuan Zhu<sup>2</sup>, Xu Cao<sup>1</sup>, Xiaofeng Zhang<sup>3</sup>, Yixiao He<sup>1</sup>, Wenming Ye<sup>4</sup>, James Rehg<sup>1</sup>, Ismini Lourentzou<sup>1</sup>

<img src="images/u_logo.png" width="60%"/>

![Teaser](images/main.jpg)
______________________________________________________________________
## Overview

Current Vision-Language Models (VLMs) struggle with fine-grained spatial reasoning, particularly when multi-step logic and precise spatial alignment are required. In this work, we introduce SpatialReasoner-R1, a novel VLM designed to address these limitations. First, we propose Multi-LLM Guided Monte Carlo Tree Search (M3CTS) and Fine-Grained Spatial Rewards methods to construct a high-quality dataset. Second, we use fine-grained Direct Preference Optimization (fDPO) to train our model. fDPO introduces segment-specific preference granularity for descriptive grounding and logical reasoning, achieving an average improvement of 4.1% over standard DPO across spatial quality tasks, and a 9.0% boost in spatial quantity tasks. To address the scarcity of multi-step spatial reasoning data, M3CTS enables collaborative exploration of diverse reasoning paths, significantly enriching spatial comprehension and logical coherence. Empirical evaluations demonstrate that SpatialReasoner-R1 sets a new state-of-the-art on SpatialRGPT-Bench, outperforming the strongest baseline by 9.4% in average accuracy, while maintaining competitive performance on general vision-language tasks.

______________________________________________________________________

## Training
<details open>
<summary> :hammer_and_wrench: Installation</summary>

1. Please install Python and PyTorch first:
```bash
conda create -n vlm python=3.10
conda activate vlm
conda install pytorch==2.3.1 torchvision==0.18.1 pytorch-cuda=12.1 cuda -c pytorch -c "nvidia/label/cuda-12.1.0" -c "nvidia/label/cuda-12.1.1"
```

2. Install mmcv. We use version 2.1.0 as default:
```bash
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.3/index.html
```

3. Install other dependencies:
```bash
pip install -r requirements.txt
```
</details>

Please make sure to use the correct versions of `transformers` and `peft`.

<details open>
<summary> :jigsaw: Model Preparation</summary>

You are expected to download the following pretrained models and place them in the `./pretrained` directory:
- [sam2_hiera_large.pt](https://huggingface.co/facebook/sam2-hiera-large)
- [InternVL2_5-4B](https://huggingface.co/OpenGVLab/InternVL2_5-4B)

You can download the remaining models from the InternVL2.5 [Hugging Face collections](https://huggingface.co/collections/OpenGVLab/internvl25-673e1019b66e2218f68d7c1c).

And download the base model [Sa2VA Model Zoo](https://huggingface.co/collections/ByteDance/sa2va-model-zoo-677e3084d71b5f108d00e093)

</details>


<details open>
<summary> :rocket: Training Script</summary>

For training:
```bash
bash tools/dist.sh train projects/llava_sam2/configs/my_4b.py 2 --deepspeed deepspeed_zero2

bash tools/dist.sh train projects/llava_sam2/configs/my_4b_preference.py 2 --deepspeed deepspeed_zero2
```

______________________________________________________________________

## References

:star: If you find this work useful, please cite our [paper](https://arxiv.org/pdf/2512.10952)

```
@article{shen2025fine,
  title={Fine-Grained Preference Optimization Improves Spatial Reasoning in VLMs},
  author={Shen, Yifan and Liu, Yuanzhe and Zhu, Jingyuan and Cao, Xu and Zhang, Xiaofeng and He, Yixiao and Ye, Wenming and Rehg, James Matthew and Lourentzou, Ismini},
  journal={arXiv preprint arXiv:2506.21656},
  year={2025}
}
```
