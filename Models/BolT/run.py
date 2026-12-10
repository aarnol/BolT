from tqdm import tqdm
import torch
import numpy as np
import random
import os
import sys

from datetime import datetime

if(not "utils" in os.getcwd()):
    sys.path.append("../../../")


from utils import Option
from utils import Option, calculateMetric

from Models.BolT.model import Model
from Dataset.dataset import getDataset
from torch.nn.utils.rnn import pad_sequence


def train(model, dataset, fold, nOfEpochs, datasetDetails, name="noname"):
   
    dataLoader = dataset.getFold(fold, train=True)
    test_metrics = []
    test_results = []
    step_metrics = []
    losses = []
    
    for epoch in range(nOfEpochs):
        preds = []
        probs = []
        groundTruths = []

        for i, data in enumerate(tqdm(dataLoader, ncols=60, desc=f'fold:{fold} epoch:{epoch}')):
            
            xTrain = data[0]  # (batchSize, N, dynamicLength)
            yTrain = data[1]  # (batchSize, )

            train_loss, train_preds, train_probs, yTrain = model.step(xTrain, yTrain, train=True)
            
            torch.cuda.empty_cache()

            preds.append(train_preds)
            probs.append(train_probs)
            groundTruths.append(yTrain)
            losses.append(train_loss.item())

            # Log metrics every step
            step_metric = calculateMetric({
                "predictions": train_preds.numpy(), 
                "probs": train_probs.numpy(), 
                "labels": yTrain.numpy()
            })
            step_metric['loss'] = train_loss.item()
            step_metrics.append(step_metric)

        preds = torch.cat(preds, dim=0).numpy()
        probs = torch.cat(probs, dim=0).numpy()
        groundTruths = torch.cat(groundTruths, dim=0).numpy()

        metrics = calculateMetric({"predictions": preds, "probs": probs, "labels": groundTruths})
        print(f"Epoch {epoch} train metrics: {metrics}")

        test_preds, test_probs, test_groundTruths, test_loss, epoch_test_metrics = test(model, dataset, fold)
        epoch_test_results = {
            'loss': test_loss,
            'predictions': test_preds,
            'probs': test_probs,
            'labels': test_groundTruths
        }
        print(f"Epoch {epoch} test metrics: {epoch_test_metrics}")
        test_metrics.append(epoch_test_metrics)
        test_results.append(epoch_test_results)
        
        # Save model every epoch
        targetSaveDir = f"./Analysis/Logs/{datasetDetails.datasetName}_{name}/fold_{fold}"
        os.makedirs(targetSaveDir, exist_ok=True)
        torch.save(model, targetSaveDir + "/model_epoch_{}.save".format(epoch))
    
    print(len(test_results))
    print(len(test_metrics))
    print("loss: ", np.mean([result['loss'] for result in test_results]))
    return preds, probs, groundTruths, losses, metrics, step_metrics, test_metrics, test_results


def test(model, dataset, fold, invert=False):
    dataLoader = dataset.getFold(fold, train=False)

    preds = []
    probs = []
    groundTruths = []
    losses = []        
    
    for i, data in enumerate(tqdm(dataLoader, ncols=60, desc=f'Testing fold:{fold}')):
        xTest = data["timeseries"]
        yTest = data["label"]
        if invert:
            xTest = -1 * xTest
        
        test_loss, test_preds, test_probs, yTest = model.step(xTest, yTest, train=False)
        torch.cuda.empty_cache()

        preds.append(test_preds)
        probs.append(test_probs)
        groundTruths.append(yTest)
        losses.append(test_loss)

    preds = torch.cat(preds, dim=0).numpy()
    probs = torch.cat(probs, dim=0).numpy()
    groundTruths = torch.cat(groundTruths, dim=0).numpy()
    loss = torch.tensor(losses).numpy().mean()
    
    metrics = calculateMetric({"predictions": preds, "probs": probs, "labels": groundTruths})
    
    classes, counts = np.unique(preds, return_counts=True)
    print("Predictions counts: ", counts)
    print("true counts: ", np.unique(groundTruths, return_counts=True)[1])
    print("loss: ", loss)
    return preds, probs, groundTruths, loss, metrics


def load_pretrained_weights(model, pretrained_path, device, exclude_classifier=True):
    """
    Safely load pretrained weights, excluding classifier head if specified.
    
    Args:
        model: The target model (Model wrapper or nn.Module)
        pretrained_path: Path to the pretrained model checkpoint
        device: Target device
        exclude_classifier: Whether to exclude classifier head weights
    
    Returns:
        model with loaded weights
    """
    print(f"Loading pretrained weights from: {pretrained_path}")
    
    # Load the checkpoint
    checkpoint = torch.load(pretrained_path, map_location=device, weights_only=False)
    
    # Get the state dict from checkpoint
    if hasattr(checkpoint, 'model'):
        # If checkpoint is a Model wrapper
        pretrained_state_dict = checkpoint.model.state_dict()
    elif hasattr(checkpoint, 'state_dict'):
        pretrained_state_dict = checkpoint.state_dict()
    else:
        # Assume it's already a state dict
        pretrained_state_dict = checkpoint
    
    # Get the target model's state dict
    if hasattr(model, 'model'):
        target_state_dict = model.model.state_dict()
        target_model = model.model
    else:
        target_state_dict = model.state_dict()
        target_model = model
    
    # Filter out classifier head if requested
    if exclude_classifier:
        pretrained_state_dict = {
            k: v for k, v in pretrained_state_dict.items() 
            if 'classifierHead' not in k and k in target_state_dict
        }
        print(f"Loaded {len(pretrained_state_dict)} layers (excluding classifier head)")
    else:
        pretrained_state_dict = {
            k: v for k, v in pretrained_state_dict.items() 
            if k in target_state_dict
        }
        print(f"Loaded {len(pretrained_state_dict)} layers")
    
    # Check for shape mismatches
    for k, v in pretrained_state_dict.items():
        if k in target_state_dict:
            if v.shape != target_state_dict[k].shape:
                print(f"Warning: Shape mismatch for {k}: "
                      f"pretrained {v.shape} vs target {target_state_dict[k].shape}")
                del pretrained_state_dict[k]
    
    # Update the target state dict
    target_state_dict.update(pretrained_state_dict)
    
    # Load the updated state dict
    target_model.load_state_dict(target_state_dict)
    
    return model


def freeze_backbone(model, freeze=True, unfreeze_layers=None):
    """
    Freeze or unfreeze the backbone layers (everything except classifier head).
    
    Args:
        model: The model (Model wrapper or nn.Module)
        freeze: Whether to freeze (True) or unfreeze (False)
        unfreeze_layers: Optional list of layer name patterns to keep unfrozen
    """
    if hasattr(model, 'model'):
        target_model = model.model
    else:
        target_model = model
    
    unfreeze_layers = unfreeze_layers or []
    
    frozen_count = 0
    trainable_count = 0
    
    for name, param in target_model.named_parameters():
        # Always keep classifier head trainable
        if 'classifierHead' in name:
            param.requires_grad = True
            trainable_count += 1
            print(f"Trainable: {name}")
        # Check if layer should be unfrozen based on patterns
        elif any(pattern in name for pattern in unfreeze_layers):
            param.requires_grad = True
            trainable_count += 1
            print(f"Trainable (unfrozen): {name}")
        else:
            param.requires_grad = not freeze
            if freeze:
                frozen_count += 1
            else:
                trainable_count += 1
    
    print(f"Frozen: {frozen_count}, Trainable: {trainable_count}")


def reset_classifier_head(model, num_classes, device):
    """
    Reset the classifier head for transfer learning.
    
    Args:
        model: The model (Model wrapper or nn.Module)
        num_classes: Number of output classes
        device: Target device
    """
    if hasattr(model, 'model'):
        target_model = model.model
    else:
        target_model = model
    
    # Get input features from existing classifier
    if hasattr(target_model.classifierHead, 'in_features'):
        in_features = target_model.classifierHead.in_features
    elif hasattr(target_model.classifierHead, '0'):
        # Sequential classifier
        in_features = target_model.classifierHead[0].in_features
    else:
        # Fallback to hyperparams dim
        in_features = target_model.hyperParams.dim if hasattr(target_model, 'hyperParams') else 97
    
    # Create new classifier head (simple Linear layer for consistency)
    new_head = torch.nn.Linear(in_features, num_classes)
    
    # Initialize with Xavier uniform (better for softmax output)
    torch.nn.init.xavier_uniform_(new_head.weight)
    torch.nn.init.zeros_(new_head.bias)
    
    # Replace and move to device
    target_model.classifierHead = new_head.to(device)
    
    print(f"Reset classifier head: {in_features} -> {num_classes}")


def setup_transfer_learning(hyperParams, details, pretrained_path, 
                           freeze_backbone_layers=True, 
                           unfreeze_layers=None):
    """
    Complete setup for transfer learning.
    
    Args:
        hyperParams: Hyperparameters for the model
        details: Training details (device, nOfClasses, etc.)
        pretrained_path: Path to pretrained model
        freeze_backbone_layers: Whether to freeze backbone
        unfreeze_layers: Optional layer patterns to keep unfrozen
    
    Returns:
        Configured model ready for fine-tuning
    """
    # 1. Create a fresh model with correct architecture
    model = Model(hyperParams, details)
    
    # 2. Load pretrained weights (excluding classifier)
    model = load_pretrained_weights(
        model, 
        pretrained_path, 
        details.device, 
        exclude_classifier=True
    )
    
    # 3. Reset classifier head for new number of classes
    reset_classifier_head(model, details.nOfClasses, details.device)
    
    # 4. Freeze backbone if requested
    if freeze_backbone_layers:
        freeze_backbone(model, freeze=True, unfreeze_layers=unfreeze_layers)
    
    # 5. Reinitialize optimizer with only trainable parameters
    model.reinitialize_for_transfer(hyperParams, details)
    
    return model


def run_bolT(hyperParams, datasetDetails, device="cuda:3", analysis=False, 
             name="noname", pretrained_model=None, pretrained_fold=None):
    """
    Main training function for BolT model.
    
    Args:
        hyperParams: Model hyperparameters
        datasetDetails: Dataset configuration
        device: CUDA device
        analysis: Whether to save models for analysis
        name: Experiment name
        pretrained_model: Name of pretrained model directory (for transfer learning)
        pretrained_fold: Which fold's pretrained model to use (default: same as current fold)
    """
    foldCount = datasetDetails.foldCount
    datasetSeed = datasetDetails.datasetSeed
    nOfEpochs = datasetDetails.nOfEpochs

    dataset = getDataset(datasetDetails)

    details = Option({
        "device": device,
        "nOfTrains": dataset.get_nOfTrains_perFold(),
        "nOfClasses": datasetDetails.nOfClasses,
        "batchSize": datasetDetails.batchSize,
        "nOfEpochs": nOfEpochs
    })

    results = []
    fold_accuracies = []
    
    for fold in range(foldCount):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}\n")
        
        if pretrained_model is not None:
            # Determine which fold's pretrained model to use
            source_fold = pretrained_fold if pretrained_fold is not None else fold
            
            # Construct path to pretrained model
            model_path = os.path.join(
                os.getcwd(), "Analysis", "Logs", 
                'hcpWM_sphere_wm_fmri',
                f'fold_{source_fold}',
                "model_epoch_19.save"
            )
            
            if not os.path.exists(model_path):
                # Try alternative path without fold
                model_path_alt = os.path.join(
                    os.getcwd(), "Analysis", "Logs",
                    pretrained_model,
                    "model_epoch_19.save"
                )
                if os.path.exists(model_path_alt):
                    model_path = model_path_alt
                else:
                    raise FileNotFoundError(
                        f"Pretrained model not found at:\n"
                        f"  {model_path}\n"
                        f"  {model_path_alt}"
                    )
            
            print(f"Transfer learning from: {model_path}")
            
            # Use the clean transfer learning setup
            model = setup_transfer_learning(
                hyperParams=hyperParams,
                details=details,
                pretrained_path=model_path,
                freeze_backbone_layers=True,
                unfreeze_layers=None  # Can add patterns like ['blocks.2'] to unfreeze last block
            )
            
        else:
            # Training from scratch
            model = Model(hyperParams, details)
            print('Training from scratch')
        
        # Optional: Run debugging checks
        if os.environ.get('DEBUG_TRANSFER', '0') == '1':
            from Models.BolT import transfer
            transfer.debug_transfer_learning_specific(model)
            transfer.check_optimizer_and_scheduler(model)
            transfer.debug_loss_not_changing(model, dataset.getFold(fold, train=True))
        
        # Train the model
        train_preds, train_probs, train_groundTruths, train_loss, \
            epoch_metrics, step_metrics, test_metrics, test_results = train(
                model, dataset, fold, nOfEpochs, 
                datasetDetails=datasetDetails, name=name
            )

        result = {
            "fold": fold,
            "train": {
                "labels": train_groundTruths,
                "predictions": train_preds,
                "probs": train_probs,
                "loss": train_loss,
                "epoch_metrics": epoch_metrics,
                "step_metrics": step_metrics
            },
            "test": {
                "results": test_results,
                "metrics": test_metrics
            }
        }

        results.append(result)
        fold_accuracies.append(test_metrics[-1]["accuracy"])

        if analysis:
            targetSaveDir = f"./Analysis/TargetSavedModels/{datasetDetails.datasetName}/{name}/seed_{datasetSeed}/"
            os.makedirs(targetSaveDir, exist_ok=True)
            torch.save(model, targetSaveDir + f"/model_{fold}.save")

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Average accuracy: {np.mean(fold_accuracies):.4f}")
    print(f"Std accuracy: {np.std(fold_accuracies):.4f}")
    print(f"Per-fold accuracies: {fold_accuracies}")

    return results