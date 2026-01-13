import os
import sys
# Add parent directory to the path to prioritize local imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Now import from the local xtuner, not the one installed in the environment
from xtuner.tools.train import main as train

try:
    import torch
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except:
    pass

if __name__ == '__main__':
    train()
