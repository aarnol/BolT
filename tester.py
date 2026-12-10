#!/usr/bin/env python
"""
Tester Script for BolT and other models

This script supports:
- Training from scratch
- Transfer learning with frozen backbone
- Full fine-tuning of pretrained models
- Multiple seeds for reproducibility

Usage:
    # Train from scratch
    python tester.py -d hcpfNIRS -m bolT --name my_experiment
    
    # Transfer learning (frozen backbone)
    python tester.py -d hcpfNIRS -m bolT -p pretrained_model_name --name transfer_exp
    
    # Full fine-tuning
    python tester.py -d hcpfNIRS -m bolT -p pretrained_model_name --finetune --name finetune_exp
    
    # With diagnostics
    python tester.py -d hcpfNIRS -m bolT -p pretrained_model_name --debug --name debug_exp
"""

import argparse
import torch
import os
import pickle
from datetime import datetime

from utils import Option, metricSummer, calculateMetrics, dumpTestResults

# =============================================================================
# Argument Parsing
# =============================================================================

parser = argparse.ArgumentParser(
    description='Train and evaluate neuroimaging classification models',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)

# Required arguments
parser.add_argument("-d", "--dataset", type=str, default="abide1",
                    help="Dataset name (e.g., abide1, hcpfNIRS, hcpMotor, hcpWM)")
parser.add_argument("-m", "--model", type=str, default="bolT",
                    choices=["svm", "bolT", "triplet", "classifier"],
                    help="Model architecture to use")

# Transfer learning arguments
parser.add_argument("-p", "--pretrained_model", type=str, default=None,
                    help="Path or name of pretrained model for transfer learning")
parser.add_argument("--pretrained_fold", type=int, default=None,
                    help="Which fold of pretrained model to use (default: same as current fold)")
parser.add_argument("--finetune", action="store_true", default=False,
                    help="Full fine-tuning instead of frozen backbone transfer")
parser.add_argument("--unfreeze_layers", type=str, nargs="+", default=None,
                    help="Layer patterns to unfreeze (e.g., 'blocks.2' 'encoder_postNorm')")

# Training arguments
parser.add_argument("--device", type=int, default=0,
                    help="CUDA device index")
parser.add_argument("--epochs", type=int, default=None,
                    help="Override number of training epochs")
parser.add_argument("--batch_size", type=int, default=None,
                    help="Override batch size")
parser.add_argument("--lr", type=float, default=None,
                    help="Override learning rate")

# Output arguments
parser.add_argument("-a", "--analysis", type=bool, default=False,
                    help="Save models for analysis")
parser.add_argument("--name", type=str, default="noname",
                    help="Experiment name for logging")
parser.add_argument("--debug", action="store_true", default=False,
                    help="Run diagnostic checks before training")

# Reproducibility
parser.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="Random seeds to use (default: dataset-dependent)")

argv = parser.parse_args()

# =============================================================================
# Imports (after argument parsing for faster --help)
# =============================================================================

from Dataset.datasetDetails import datasetDetailsDict

# Model runners
from Models.SVM.run import run_svm
from Models.BolT.run import run_bolT
from Models.Triplet.run import run_triplet, run_classifier

# Hyperparameter fetchers
from Models.SVM.hyperparams import getHyper_svm
from Models.BolT.hyperparams import getHyper_bolT, getTransferHyper_bolT

# Check if new hyperparams functions exist (backwards compatibility)
try:
    from Models.BolT.hyperparams import getTransferHyper_bolT_frozen, getTransferHyper_bolT_finetune
    NEW_HYPERPARAMS_AVAILABLE = True
except ImportError:
    NEW_HYPERPARAMS_AVAILABLE = False

from Models.Triplet.hyperparams import getHyper_triplet

# =============================================================================
# Configuration Dictionaries
# =============================================================================

hyperParamDict = {
    "svm": getHyper_svm,
    "bolT": getHyper_bolT,
    "triplet": getHyper_triplet,
    "classifier": getHyper_triplet,
}

modelDict = {
    "svm": run_svm,
    "bolT": run_bolT,
    "triplet": run_triplet,
    "classifier": run_classifier
}

# =============================================================================
# Helper Functions
# =============================================================================

def get_hyperparams(model_name, pretrained_model=None, finetune=False, lr_override=None):
    """
    Get appropriate hyperparameters based on training mode.
    
    Args:
        model_name: Name of the model
        pretrained_model: Path to pretrained model (None for training from scratch)
        finetune: Whether to do full fine-tuning (vs frozen backbone)
        lr_override: Optional learning rate override
        
    Returns:
        Hyperparameters Option object
    """
    if pretrained_model is not None and model_name == "bolT":
        # Transfer learning mode
        if NEW_HYPERPARAMS_AVAILABLE:
            if finetune:
                hyperParams = getTransferHyper_bolT_finetune()
                print("Using fine-tuning hyperparameters (unfrozen backbone)")
            else:
                hyperParams = getTransferHyper_bolT_frozen()
                print("Using transfer learning hyperparameters (frozen backbone)")
        else:
            # Backwards compatibility with old hyperparams
            hyperParams = getTransferHyper_bolT()
            print("Using transfer learning hyperparameters")
    else:
        # Training from scratch
        getHyper = hyperParamDict[model_name]
        hyperParams = getHyper()
        print("Using default hyperparameters (training from scratch)")
    
    # Apply learning rate override if specified
    if lr_override is not None:
        hyperParams.lr = lr_override
        hyperParams.maxLr = lr_override * 2
        hyperParams.minLr = lr_override / 10
        print(f"Learning rate overridden to: {lr_override}")
    
    return hyperParams


def setup_results_folder(dataset_name, experiment_name):
    """Create and return the results folder path."""
    results_folder = os.path.join("Analysis", "Logs", f"{dataset_name}_{experiment_name}")
    os.makedirs(results_folder, exist_ok=True)
    return results_folder


def save_results(results_folder, fold_results, hyperParams, argv):
    """Save all results and metrics to files."""
    
    # Save step metrics
    step_metrics = fold_results["train"]["step_metrics"]
    with open(os.path.join(results_folder, 'step_metrics.pkl'), 'wb') as f:
        pickle.dump(step_metrics, f)
    print(f"Step metrics saved to {results_folder}/step_metrics.pkl")

    # Save epoch metrics
    epoch_metrics = fold_results["train"]["epoch_metrics"]
    with open(os.path.join(results_folder, 'epoch_metrics.pkl'), 'wb') as f:
        pickle.dump(epoch_metrics, f)
    print(f"Epoch metrics saved to {results_folder}/epoch_metrics.pkl")

    # Save test metrics
    test_metrics = fold_results["test"]["metrics"]
    with open(os.path.join(results_folder, 'test_metrics.pkl'), 'wb') as f:
        pickle.dump(test_metrics, f)
    print(f"Test metrics saved to {results_folder}/test_metrics.pkl")

    # Save test results
    test_results = fold_results["test"]["results"]
    with open(os.path.join(results_folder, 'test_results.pkl'), 'wb') as f:
        pickle.dump(test_results, f)
    print(f"Test results saved to {results_folder}/test_results.pkl")

    # Save hyperparameters
    hyperparams_dict = {key: getattr(hyperParams, key) for key in hyperParams.__dict__.keys()}
    with open(os.path.join(results_folder, 'hyperparameters.txt'), 'w') as f:
        f.write(f"# Hyperparameters for {argv.name}\n")
        f.write(f"# Generated: {datetime.now().isoformat()}\n")
        f.write(f"# Model: {argv.model}\n")
        f.write(f"# Dataset: {argv.dataset}\n")
        f.write(f"# Pretrained: {argv.pretrained_model}\n")
        f.write(f"# Fine-tune: {argv.finetune}\n\n")
        for key, value in hyperparams_dict.items():
            f.write(f"{key}: {value}\n")
    print(f"Hyperparameters saved to {results_folder}/hyperparameters.txt")

    # Save experiment configuration
    config = {
        'dataset': argv.dataset,
        'model': argv.model,
        'pretrained_model': argv.pretrained_model,
        'pretrained_fold': argv.pretrained_fold,
        'finetune': argv.finetune,
        'unfreeze_layers': argv.unfreeze_layers,
        'device': argv.device,
        'name': argv.name,
        'timestamp': datetime.now().isoformat()
    }
    with open(os.path.join(results_folder, 'config.pkl'), 'wb') as f:
        pickle.dump(config, f)


def run_diagnostics(hyperParams, datasetDetails, device, pretrained_model):
    """Run diagnostic checks before training."""
    print("\n" + "="*60)
    print("RUNNING DIAGNOSTICS")
    print("="*60)
    
    try:
        from Models.BolT.transfer import run_all_diagnostics
        from Models.BolT.run import setup_transfer_learning
        from Dataset.dataset import getDataset
        
        dataset = getDataset(Option({**datasetDetails, "datasetSeed": 0}))
        
        details = Option({
            "device": device,
            "nOfTrains": dataset.get_nOfTrains_perFold(),
            "nOfClasses": datasetDetails["nOfClasses"],
            "batchSize": datasetDetails["batchSize"],
            "nOfEpochs": datasetDetails["nOfEpochs"]
        })
        
        if pretrained_model is not None:
            model = setup_transfer_learning(
                hyperParams=hyperParams,
                details=details,
                pretrained_path=pretrained_model,
                freeze_backbone_layers=not argv.finetune
            )
        else:
            from Models.BolT.model import Model
            model = Model(hyperParams, details)
        
        dataLoader = dataset.getFold(0, train=True)
        run_all_diagnostics(model, dataLoader, pretrained_model)
        
    except ImportError as e:
        print(f"Could not run diagnostics: {e}")
        print("Install the updated transfer.py for diagnostic support.")
    
    print("="*60 + "\n")


# =============================================================================
# Main Execution
# =============================================================================

def main():
    print("\n" + "="*60)
    print(f"EXPERIMENT: {argv.name}")
    print("="*60)
    print(f"Model: {argv.model}")
    print(f"Dataset: {argv.dataset}")
    print(f"Device: cuda:{argv.device}")
    
    if argv.pretrained_model:
        print(f"Transfer Learning: {argv.pretrained_model}")
        print(f"Mode: {'Fine-tuning' if argv.finetune else 'Frozen backbone'}")
        if argv.unfreeze_layers:
            print(f"Unfreeze layers: {argv.unfreeze_layers}")
    else:
        print("Training from scratch")
    print("="*60 + "\n")
    
    # Get dataset details
    datasetName = argv.dataset
    datasetDetails = datasetDetailsDict[datasetName].copy()
    
    # Apply overrides
    if argv.epochs is not None:
        datasetDetails["nOfEpochs"] = argv.epochs
        print(f"Epochs overridden to: {argv.epochs}")
    if argv.batch_size is not None:
        datasetDetails["batchSize"] = argv.batch_size
        print(f"Batch size overridden to: {argv.batch_size}")
    
    # Get hyperparameters
    hyperParams = get_hyperparams(
        model_name=argv.model,
        pretrained_model=argv.pretrained_model,
        finetune=argv.finetune,
        lr_override=argv.lr
    )
    
    print(f"\nDataset details: {datasetDetails}")
    
    # Device string
    device = f"cuda:{argv.device}"
    
    # Run diagnostics if requested
    if argv.debug and argv.model == "bolT":
        run_diagnostics(hyperParams, datasetDetails, device, argv.pretrained_model)
        
        # Ask user if they want to continue
        response = input("\nContinue with training? [y/N]: ")
        if response.lower() != 'y':
            print("Training cancelled.")
            return
    
    # Determine seeds
    if argv.seeds is not None:
        seeds = argv.seeds
    elif datasetName == "abide1":
        seeds = [0, 1, 2, 3, 4]
    else:
        seeds = [0]
    
    print(f"\nRunning with seeds: {seeds}")
    
    # Run model
    runModel = modelDict[argv.model]
    resultss = []
    
    for i, seed in enumerate(seeds):
        # Set seed for reproducibility
        torch.manual_seed(seed)
        
        print(f"\n{'='*40}")
        print(f"SEED {seed} ({i+1}/{len(seeds)})")
        print(f"{'='*40}")
        
        # Prepare dataset details with seed
        seed_dataset_details = Option({**datasetDetails, "datasetSeed": seed})
        
        # Run based on model type
        if argv.model == "bolT":
            results = runModel(
                hyperParams, 
                seed_dataset_details, 
                device=device, 
                analysis=argv.analysis, 
                name=argv.name, 
                pretrained_model=argv.pretrained_model,
                pretrained_fold=argv.pretrained_fold
            )
        elif argv.model == "triplet":
            results = runModel(
                hyperParams, 
                seed_dataset_details, 
                device=device, 
                analysis=argv.analysis, 
                name=argv.name
            )
        elif argv.model == "classifier":
            results = runModel(
                hyperParams, 
                seed_dataset_details, 
                device=device, 
                analysis=argv.analysis, 
                name=argv.name
            )
        else:
            # SVM and other models
            results = runModel(
                hyperParams, 
                seed_dataset_details, 
                device=device
            )
        
        resultss.append(results)
    
    # ==========================================================================
    # Save Results
    # ==========================================================================
    
    results_folder = setup_results_folder(argv.dataset, argv.name)
    
    # Save all results for multi-seed/multi-fold analysis
    with open(os.path.join(results_folder, 'all_results.pkl'), 'wb') as f:
        pickle.dump(resultss, f)
    
    # Save each seed and fold separately
    for seed_idx, seed_results in enumerate(resultss):
        for fold_idx, fold_results in enumerate(seed_results):
            fold_folder = os.path.join(results_folder, f"seed{seeds[seed_idx]}_fold{fold_idx}")
            os.makedirs(fold_folder, exist_ok=True)
            save_results(fold_folder, fold_results, hyperParams, argv)
            print(f"Saved results for seed {seeds[seed_idx]}, fold {fold_idx}")
    print(f"All results saved to {results_folder}/all_results.pkl")
    
    # ==========================================================================
    # Print Summary
    # ==========================================================================
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    
    # Compute and print summary statistics
    all_final_accs = []
    for seed_results in resultss:
        for fold_result in seed_results:
            final_acc = fold_result["test"]["metrics"][-1]["accuracy"]
            all_final_accs.append(final_acc)
    
    import numpy as np
    print(f"Final Test Accuracy: {np.mean(all_final_accs):.4f} ± {np.std(all_final_accs):.4f}")
    print(f"Results saved to: {results_folder}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()