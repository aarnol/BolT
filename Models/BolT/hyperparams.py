from utils import Option


def getHyper_bolT():
    """
    Default hyperparameters for BolT model training from scratch.
    """
    hyperDict = {
        # Optimizer settings
        "weightDecay": 0,
        "lr": 2e-4,
        "minLr": 2e-5,
        "maxLr": 4e-4,

        # Model architecture
        "nOfLayers": 3,
        # Dimension should match the atlas:
        # - Schaefer 400 = 400
        # - AAL = 116
        # - MNI = 107
        # - Brodmann = 41
        # - Custom (97 channels after bad channel removal)
        "dim": 97,        

        "numHeads": 36,
        "headDim": 20,

        # Windowing parameters
        "windowSize": 5,  # Reduced for shorter sequences
        "shiftCoeff": 0.8,            
        "fringeCoeff": 2,  # fringeSize = fringeCoeff * windowSize * 2 * (1-shiftCoeff)
        "focalRule": "expand",

        # Regularization
        "mlpRatio": 1.0,
        "attentionBias": True,
        "drop": 0.1,
        "attnDrop": 0.1,
        "lambdaCons": 1,

        # Pooling strategy
        "pooling": "cls",  # Options: "cls", "gmp"
    }

    return Option(hyperDict)


def getTransferHyper_bolT(freeze_backbone=True):
    """
    Hyperparameters optimized for transfer learning.
    
    Args:
        freeze_backbone: If True, uses lower LR suitable for frozen backbone.
                        If False, uses slightly higher LR for full fine-tuning.
    """
    if freeze_backbone:
        # When backbone is frozen, only classifier head is trained
        # Use moderate learning rate - not too high (unstable) or too low (slow)
        hyperDict = {
            "weightDecay": 1e-4,  # Light regularization helps generalization
            
            # Learning rate settings for frozen backbone
            "lr": 1e-3,           # Higher LR okay since only training classifier
            "minLr": 1e-5,        # Allow decay to very small value
            "maxLr": 1e-3,        # Same as lr for constant rate, or higher for warmup

            # Architecture (must match pretrained model)
            "nOfLayers": 3,
            "dim": 97,
            "numHeads": 36,
            "headDim": 20,

            "windowSize": 5,
            "shiftCoeff": 0.8,
            "fringeCoeff": 2,
            "focalRule": "expand",

            # Can use higher dropout for transfer learning
            "mlpRatio": 1.0,
            "attentionBias": True,
            "drop": 0.1,
            "attnDrop": 0.1,
            "lambdaCons": 1,

            "pooling": "cls",
        }
    else:
        # Full fine-tuning - lower learning rate to not destroy pretrained features
        hyperDict = {
            "weightDecay": 1e-4,
            
            # Lower learning rates for full fine-tuning
            "lr": 5e-5,           # Much lower than from-scratch training
            "minLr": 1e-6,        # Very small minimum
            "maxLr": 1e-4,        # Gentle warmup

            # Architecture (must match pretrained model)
            "nOfLayers": 3,
            "dim": 97,
            "numHeads": 36,
            "headDim": 20,

            "windowSize": 5,
            "shiftCoeff": 0.8,
            "fringeCoeff": 2,
            "focalRule": "expand",

            "mlpRatio": 1.0,
            "attentionBias": True,
            "drop": 0.15,         # Slightly higher dropout
            "attnDrop": 0.15,
            "lambdaCons": 1,

            "pooling": "cls",
        }
    
    return Option(hyperDict)


def getHyper_bolT_small():
    """
    Smaller BolT model for limited data or quick experiments.
    """
    hyperDict = {
        "weightDecay": 1e-4,
        "lr": 1e-4,
        "minLr": 1e-5,
        "maxLr": 2e-4,

        "nOfLayers": 2,  # Fewer layers
        "dim": 97,
        "numHeads": 16,  # Fewer heads
        "headDim": 16,   # Smaller head dimension

        "windowSize": 5,
        "shiftCoeff": 0.8,
        "fringeCoeff": 2,
        "focalRule": "expand",

        "mlpRatio": 1.0,
        "attentionBias": True,
        "drop": 0.2,     # Higher dropout for smaller model
        "attnDrop": 0.2,
        "lambdaCons": 1,

        "pooling": "cls",
    }

    return Option(hyperDict)


def getHyper_bolT_large():
    """
    Larger BolT model for more data or complex tasks.
    """
    hyperDict = {
        "weightDecay": 1e-5,
        "lr": 1e-4,
        "minLr": 1e-5,
        "maxLr": 3e-4,

        "nOfLayers": 4,   # More layers
        "dim": 97,
        "numHeads": 48,   # More heads
        "headDim": 24,    # Larger head dimension

        "windowSize": 5,
        "shiftCoeff": 0.8,
        "fringeCoeff": 2,
        "focalRule": "expand",

        "mlpRatio": 2.0,  # Wider MLP
        "attentionBias": True,
        "drop": 0.1,
        "attnDrop": 0.1,
        "lambdaCons": 1,

        "pooling": "cls",
    }

    return Option(hyperDict)


# Alias for backward compatibility
def getTransferHyper_bolT_frozen():
    """Alias for transfer learning with frozen backbone."""
    return getTransferHyper_bolT(freeze_backbone=True)


def getTransferHyper_bolT_finetune():
    """Alias for full fine-tuning."""
    return getTransferHyper_bolT(freeze_backbone=False)