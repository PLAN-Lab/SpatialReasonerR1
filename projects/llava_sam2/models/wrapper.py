import copy
import torch.nn as nn
from xtuner.registry import BUILDER
from projects.llava_sam2.models import VideoLLaVASAMModel_zero3

@BUILDER.register_module()
class VideoLLaVASAMModelWrapper(nn.Module):
    def __init__(self, pretrained_model_name_or_path, **kwargs):
        super().__init__()
        # Save the path for xtuner but don't pass it to Sa2VA model
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        
        # Make a copy of kwargs without the path
        sa2va_kwargs = copy.deepcopy(kwargs)
        if 'pretrained_model_name_or_path' in sa2va_kwargs:
            sa2va_kwargs.pop('pretrained_model_name_or_path')
            
        # Create the actual Sa2VA model
        self.model = VideoLLaVASAMModel_zero3(**sa2va_kwargs)
    
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
        
    # Forward all attribute access to wrapped model
    def __getattr__(self, name):
        if name == 'pretrained_model_name_or_path':
            return self.__dict__['pretrained_model_name_or_path']
        return getattr(self.model, name) 