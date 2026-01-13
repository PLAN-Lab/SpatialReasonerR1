export NCCL_TIMEOUT=7200
export TORCH_NCCL_BLOCKING_WAIT=0
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=eth0
export TORCH_NCCL_BLOCKING_WAIT=1

# Change the number of GPUs to you need
CUDA_VISIBLE_DEVICES=0,1 bash tools/dist.sh train projects/llava_sam2/configs/my_4b_preference.py 2