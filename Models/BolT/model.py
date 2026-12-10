from Models.BolT.bolT import BolT
import torch
import numpy as np
from einops import rearrange


class Model():

    def __init__(self, hyperParams, details):

        self.hyperParams = hyperParams
        self.details = details

        self.model = BolT(hyperParams, details)

        # Load model into GPU
        self.model = self.model.to(details.device)

        # Set criterion
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.0)
       
        # Set optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=hyperParams.lr, 
            weight_decay=hyperParams.weightDecay
        )

        # Set scheduler
        steps_per_epoch = int(np.ceil(details.nOfTrains / details.batchSize))         
        
        divFactor = hyperParams.maxLr / hyperParams.lr
        finalDivFactor = hyperParams.lr / hyperParams.minLr
        
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, 
            hyperParams.maxLr, 
            details.nOfEpochs * steps_per_epoch + 10, 
            div_factor=divFactor, 
            final_div_factor=finalDivFactor, 
            pct_start=0.3
        )
    
    def reinitialize(self, hyperParams, details):
        """
        Reinitialize optimizer and scheduler for continued training.
        Note: This does NOT filter for requires_grad - use reinitialize_for_transfer instead.
        """
        self.hyperParams = hyperParams
        self.details = details
        
        # Move model to device
        self.model = self.model.to(details.device)

        # Set criterion
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.0)
        
        # Create optimizer with ALL parameters
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=hyperParams.lr, 
            weight_decay=hyperParams.weightDecay
        )

        # Set scheduler
        steps_per_epoch = int(np.ceil(details.nOfTrains / details.batchSize))
        divFactor = hyperParams.maxLr / hyperParams.lr
        finalDivFactor = hyperParams.lr / hyperParams.minLr
        
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, 
            hyperParams.maxLr, 
            details.nOfEpochs * steps_per_epoch + 10, 
            div_factor=divFactor, 
            final_div_factor=finalDivFactor, 
            pct_start=0.3
        )
    
    def reinitialize_for_transfer(self, hyperParams, details):
        """
        Reinitialize optimizer and scheduler for transfer learning.
        Only includes parameters with requires_grad=True.
        """
        self.hyperParams = hyperParams
        self.details = details
        
        # Move model to device
        self.model = self.model.to(details.device)

        # Set criterion
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.0)
        
        # Get only trainable parameters (convert filter to list to avoid exhaustion)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        if len(trainable_params) == 0:
            raise ValueError("No trainable parameters found! Check if all layers are frozen.")
        
        print(f"Optimizer initialized with {len(trainable_params)} trainable parameter groups")
        
        # Create optimizer with ONLY trainable parameters
        self.optimizer = torch.optim.Adam(
            trainable_params, 
            lr=hyperParams.lr, 
            weight_decay=hyperParams.weightDecay
        )

        # Calculate steps per epoch
        steps_per_epoch = int(np.ceil(details.nOfTrains / details.batchSize))
        total_steps = details.nOfEpochs * steps_per_epoch + 10
        
        # For transfer learning, use a simpler scheduler or none
        # OneCycleLR can be problematic with few trainable params
        if hyperParams.lr == hyperParams.minLr:
            # Constant learning rate
            self.scheduler = None
            print("Using constant learning rate (no scheduler)")
        else:
            # Use cosine annealing for smoother decay
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=hyperParams.minLr
            )
            print(f"Using CosineAnnealingLR scheduler: {hyperParams.lr} -> {hyperParams.minLr}")
        
        # Print learning rate info
        print(f"Initial learning rate: {hyperParams.lr}")
        print(f"Total training steps: {total_steps}")
    
    def get_trainable_params_info(self):
        """Get information about trainable parameters."""
        trainable = []
        frozen = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                trainable.append((name, param.numel()))
            else:
                frozen.append((name, param.numel()))
        
        total_trainable = sum(p[1] for p in trainable)
        total_frozen = sum(p[1] for p in frozen)
        
        return {
            'trainable_layers': trainable,
            'frozen_layers': frozen,
            'total_trainable_params': total_trainable,
            'total_frozen_params': total_frozen,
            'trainable_percentage': 100 * total_trainable / (total_trainable + total_frozen)
        }

    def step(self, x, y, train=True):
        """
        Single training/evaluation step.
        
        Args:
            x: Input tensor (batchSize, N, dynamicLength)
            y: Labels tensor (batchSize,)
            train: Whether to perform backprop
            
        Returns:
            loss, predictions, probabilities, labels
        """
        # Prepare inputs
        inputs, y = self.prepareInput(x, y)
        
        # Set model mode
        if train:
            self.model.train()
        else:
            self.model.eval()

        # Forward pass
        yHat, cls = self.model(*inputs)
        loss = self.getLoss(yHat, y, cls)

        preds = yHat.argmax(1)
        probs = yHat.softmax(1)
       
        if train:
            self.optimizer.zero_grad()
            loss.backward()
            
            # Optional: gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()            

        # Move to CPU
        loss = loss.detach().to("cpu")
        preds = preds.detach().to("cpu")
        probs = probs.detach().to("cpu")
        y = y.to("cpu")
        
        torch.cuda.empty_cache()
        
        return loss, preds, probs, y

    def prepareInput(self, x, y):
        """Prepare inputs by moving to device."""
        x = x.to(self.details.device)
        y = y.to(self.details.device)
        return (x,), y

    def getLoss(self, yHat, y, cls):
        """
        Compute the loss.
        
        Args:
            yHat: Model predictions
            y: Ground truth labels
            cls: CLS token representations (for consistency loss)
        """
        # CLS consistency loss (optional regularization)
        clsLoss = torch.mean(torch.square(cls - cls.mean(dim=1, keepdims=True)))
        
        # Cross entropy loss
        cross_entropy_loss = self.criterion(yHat, y)

        # Return only CE loss (consistency loss can be added with lambdaCons)
        return cross_entropy_loss  # + clsLoss * self.hyperParams.lambdaCons
    
    def get_current_lr(self):
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']
    
    def save_checkpoint(self, path, epoch=None, fold=None, metrics=None):
        """
        Save a checkpoint with model state and training info.
        
        Args:
            path: Save path
            epoch: Current epoch
            fold: Current fold
            metrics: Dictionary of metrics
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'hyperParams': self.hyperParams,
            'epoch': epoch,
            'fold': fold,
            'metrics': metrics
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    @classmethod
    def load_checkpoint(cls, path, hyperParams, details):
        """
        Load a model from checkpoint.
        
        Args:
            path: Checkpoint path
            hyperParams: Hyperparameters
            details: Training details
            
        Returns:
            Loaded model
        """
        checkpoint = torch.load(path, map_location=details.device)
        
        model = cls(hyperParams, details)
        model.model.load_state_dict(checkpoint['model_state_dict'])
        model.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint['scheduler_state_dict'] and model.scheduler:
            model.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return model, checkpoint.get('epoch'), checkpoint.get('metrics')