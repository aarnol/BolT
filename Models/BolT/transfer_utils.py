"""
Transfer Learning Utilities for BolT

This module provides clean, reusable utilities for transfer learning
with the BolT model architecture.

Usage:
    from Models.BolT.transfer_utils import TransferLearner
    
    learner = TransferLearner(
        pretrained_path="path/to/model.save",
        num_classes=2,
        device="cuda:0"
    )
    
    model = learner.get_model(hyperParams, details)
"""

import torch
import torch.nn as nn
import os
from typing import Optional, List, Dict, Any, Union


class TransferLearner:
    """
    Clean interface for transfer learning with BolT models.
    
    Handles:
    - Loading pretrained weights
    - Resetting classifier heads
    - Freezing/unfreezing layers
    - Proper optimizer initialization
    """
    
    def __init__(
        self,
        pretrained_path: str,
        num_classes: int,
        device: str = "cuda",
        freeze_backbone: bool = True,
        unfreeze_patterns: Optional[List[str]] = None
    ):
        """
        Initialize the transfer learner.
        
        Args:
            pretrained_path: Path to pretrained model checkpoint
            num_classes: Number of output classes for new task
            device: Target device
            freeze_backbone: Whether to freeze backbone layers
            unfreeze_patterns: List of layer name patterns to keep unfrozen
        """
        self.pretrained_path = pretrained_path
        self.num_classes = num_classes
        self.device = device
        self.freeze_backbone = freeze_backbone
        self.unfreeze_patterns = unfreeze_patterns or []
        
        # Validate pretrained path exists
        if not os.path.exists(pretrained_path):
            raise FileNotFoundError(f"Pretrained model not found: {pretrained_path}")
    
    def get_model(self, hyperParams, details):
        """
        Create and configure a model for transfer learning.
        
        Args:
            hyperParams: Model hyperparameters
            details: Training details (device, nOfClasses, etc.)
            
        Returns:
            Configured Model ready for training
        """
        from Models.BolT.model import Model
        
        # 1. Create fresh model
        model = Model(hyperParams, details)
        
        # 2. Load pretrained weights
        self._load_weights(model)
        
        # 3. Reset classifier head
        self._reset_classifier(model)
        
        # 4. Configure freezing
        self._configure_freezing(model)
        
        # 5. Reinitialize optimizer
        model.reinitialize_for_transfer(hyperParams, details)
        
        # 6. Print summary
        self._print_summary(model)
        
        return model
    
    def _load_weights(self, model):
        """Load pretrained weights, excluding classifier."""
        print(f"Loading weights from: {self.pretrained_path}")
        
        checkpoint = torch.load(
            self.pretrained_path, 
            map_location=self.device,
            weights_only=False
        )
        
        # Extract state dict from various checkpoint formats
        if hasattr(checkpoint, 'model'):
            pretrained_dict = checkpoint.model.state_dict()
        elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            pretrained_dict = checkpoint['model_state_dict']
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            pretrained_dict = checkpoint['state_dict']
        elif hasattr(checkpoint, 'state_dict'):
            pretrained_dict = checkpoint.state_dict()
        else:
            pretrained_dict = checkpoint
        
        # Get current model state
        current_dict = model.model.state_dict()
        
        # Filter: exclude classifier, check shapes
        filtered_dict = {}
        skipped = []
        
        for key, value in pretrained_dict.items():
            if 'classifierHead' in key:
                skipped.append(f"{key} (classifier)")
                continue
            if key not in current_dict:
                skipped.append(f"{key} (not in model)")
                continue
            if value.shape != current_dict[key].shape:
                skipped.append(f"{key} (shape mismatch)")
                continue
            filtered_dict[key] = value
        
        # Load filtered weights
        current_dict.update(filtered_dict)
        model.model.load_state_dict(current_dict)
        
        print(f"Loaded {len(filtered_dict)} layers")
        if skipped:
            print(f"Skipped {len(skipped)} layers: {skipped[:5]}{'...' if len(skipped) > 5 else ''}")
    
    def _reset_classifier(self, model):
        """Reset classifier head for new number of classes."""
        classifier = model.model.classifierHead
        
        # Determine input features
        if isinstance(classifier, nn.Linear):
            in_features = classifier.in_features
        elif isinstance(classifier, nn.Sequential):
            for layer in classifier:
                if isinstance(layer, nn.Linear):
                    in_features = layer.in_features
                    break
        else:
            in_features = model.hyperParams.dim
        
        # Create new classifier
        new_classifier = nn.Linear(in_features, self.num_classes)
        
        # Initialize properly
        nn.init.xavier_uniform_(new_classifier.weight)
        nn.init.zeros_(new_classifier.bias)
        
        # Replace
        model.model.classifierHead = new_classifier.to(self.device)
        
        print(f"Reset classifier: {in_features} -> {self.num_classes}")
    
    def _configure_freezing(self, model):
        """Configure which layers are frozen."""
        frozen_count = 0
        trainable_count = 0
        
        for name, param in model.model.named_parameters():
            # Always keep classifier trainable
            if 'classifierHead' in name:
                param.requires_grad = True
                trainable_count += 1
                continue
            
            # Check unfreeze patterns
            should_unfreeze = any(
                pattern in name for pattern in self.unfreeze_patterns
            )
            
            if should_unfreeze or not self.freeze_backbone:
                param.requires_grad = True
                trainable_count += 1
            else:
                param.requires_grad = False
                frozen_count += 1
        
        print(f"Frozen: {frozen_count}, Trainable: {trainable_count}")
    
    def _print_summary(self, model):
        """Print transfer learning summary."""
        info = model.get_trainable_params_info()
        
        print("\n" + "-"*40)
        print("TRANSFER LEARNING SUMMARY")
        print("-"*40)
        print(f"Total trainable params: {info['total_trainable_params']:,}")
        print(f"Total frozen params: {info['total_frozen_params']:,}")
        print(f"Trainable percentage: {info['trainable_percentage']:.1f}%")
        print("-"*40 + "\n")


class GradualUnfreezer:
    """
    Gradually unfreeze layers during training.
    
    Useful for fine-tuning where you want to start with frozen backbone
    and progressively unfreeze layers as training progresses.
    """
    
    def __init__(
        self,
        model,
        layer_groups: List[str],
        unfreeze_epochs: List[int]
    ):
        """
        Initialize the gradual unfreezer.
        
        Args:
            model: The model to manage
            layer_groups: List of layer name patterns, in order of unfreezing
            unfreeze_epochs: Epoch at which to unfreeze each layer group
        """
        self.model = model.model if hasattr(model, 'model') else model
        self.layer_groups = layer_groups
        self.unfreeze_epochs = unfreeze_epochs
        self.current_unfrozen = 0
    
    def step(self, epoch: int) -> bool:
        """
        Check and perform unfreezing based on current epoch.
        
        Args:
            epoch: Current training epoch
            
        Returns:
            True if any layers were unfrozen
        """
        unfrozen = False
        
        while (self.current_unfrozen < len(self.unfreeze_epochs) and 
               epoch >= self.unfreeze_epochs[self.current_unfrozen]):
            
            pattern = self.layer_groups[self.current_unfrozen]
            
            for name, param in self.model.named_parameters():
                if pattern in name and not param.requires_grad:
                    param.requires_grad = True
                    print(f"Unfroze: {name}")
                    unfrozen = True
            
            self.current_unfrozen += 1
        
        return unfrozen


def create_layer_wise_lr_optimizer(
    model,
    base_lr: float,
    lr_decay: float = 0.9,
    weight_decay: float = 1e-4
) -> torch.optim.Optimizer:
    """
    Create optimizer with different learning rates per layer.
    
    Earlier layers get lower learning rates (preserve pretrained features).
    Later layers get higher learning rates (adapt to new task).
    
    Args:
        model: The model
        base_lr: Learning rate for the last layer (classifier)
        lr_decay: Multiplier for each earlier layer
        weight_decay: Weight decay
        
    Returns:
        Configured optimizer
    """
    nn_model = model.model if hasattr(model, 'model') else model
    
    # Group parameters by depth
    param_groups = []
    
    # Classifier gets base_lr
    classifier_params = [
        p for n, p in nn_model.named_parameters() 
        if 'classifierHead' in n and p.requires_grad
    ]
    if classifier_params:
        param_groups.append({
            'params': classifier_params,
            'lr': base_lr,
            'name': 'classifier'
        })
    
    # Find transformer blocks
    block_params = {}
    for name, param in nn_model.named_parameters():
        if not param.requires_grad or 'classifierHead' in name:
            continue
        
        # Extract block number if present
        if 'blocks.' in name:
            block_num = int(name.split('blocks.')[1].split('.')[0])
            if block_num not in block_params:
                block_params[block_num] = []
            block_params[block_num].append(param)
        else:
            # Non-block parameters (embeddings, etc.)
            if 'other' not in block_params:
                block_params['other'] = []
            block_params['other'].append(param)
    
    # Add block parameters with decaying LR
    num_blocks = max([k for k in block_params.keys() if isinstance(k, int)], default=-1) + 1
    
    for block_num in sorted([k for k in block_params.keys() if isinstance(k, int)], reverse=True):
        depth = num_blocks - block_num - 1  # 0 for last block
        lr = base_lr * (lr_decay ** (depth + 1))
        param_groups.append({
            'params': block_params[block_num],
            'lr': lr,
            'name': f'block_{block_num}'
        })
    
    # Other parameters get lowest LR
    if 'other' in block_params:
        lr = base_lr * (lr_decay ** (num_blocks + 1))
        param_groups.append({
            'params': block_params['other'],
            'lr': lr,
            'name': 'other'
        })
    
    # Print LR schedule
    print("Layer-wise learning rates:")
    for group in param_groups:
        print(f"  {group['name']}: {group['lr']:.2e}")
    
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def get_transfer_recommendations(
    source_task: str,
    target_task: str,
    source_samples: int,
    target_samples: int
) -> Dict[str, Any]:
    """
    Get recommended transfer learning settings based on task similarity
    and data availability.
    
    Args:
        source_task: Name of source task
        target_task: Name of target task  
        source_samples: Number of samples in source dataset
        target_samples: Number of samples in target dataset
        
    Returns:
        Dictionary of recommended settings
    """
    # Estimate task similarity (simplified)
    similar_tasks = {
        ('motor', 'motor'): 1.0,
        ('wm', 'nback'): 0.8,
        ('motor', 'wm'): 0.5,
        ('rest', 'task'): 0.3,
    }
    
    similarity = similar_tasks.get(
        (source_task.lower(), target_task.lower()),
        0.5  # Default moderate similarity
    )
    
    data_ratio = target_samples / source_samples if source_samples > 0 else 1.0
    
    recommendations = {
        'freeze_backbone': True,
        'learning_rate': 1e-3,
        'epochs': 20,
        'weight_decay': 1e-4,
        'use_scheduler': True,
    }
    
    # Adjust based on data availability
    if data_ratio < 0.1:  # Very little target data
        recommendations['freeze_backbone'] = True
        recommendations['learning_rate'] = 1e-3
        recommendations['epochs'] = 30
        recommendations['weight_decay'] = 1e-3  # More regularization
    elif data_ratio > 0.5:  # Plenty of target data
        recommendations['freeze_backbone'] = False
        recommendations['learning_rate'] = 5e-5
        recommendations['epochs'] = 50
    
    # Adjust based on task similarity
    if similarity < 0.3:  # Very different tasks
        recommendations['learning_rate'] *= 2
        recommendations['epochs'] = int(recommendations['epochs'] * 1.5)
    
    return recommendations