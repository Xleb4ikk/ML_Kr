import json
import logging
import os
import random
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

ZERO_DIVISION = 0.0
from sklearn.model_selection import StratifiedKFold

from src.baseline import BaselineTrainer
from src.model import MLPClassifier
from src.preprocessing import DataPreprocessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: nn.Module, dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module, optimizer: torch.optim.Optimizer,
    device: torch.device
) -> float:
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module, dataloader: torch.utils.data.DataLoader,
    device: torch.device
) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_labels = []
    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    return {
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=ZERO_DIVISION),
        'macro_precision': precision_score(y_true, y_pred, average='macro', zero_division=ZERO_DIVISION),
        'macro_recall': recall_score(y_true, y_pred, average='macro', zero_division=ZERO_DIVISION),
        'accuracy': accuracy_score(y_true, y_pred)
    }


@torch.no_grad()
def compute_confusion_matrix(
    model: nn.Module, dataloader: torch.utils.data.DataLoader,
    device: torch.device
) -> np.ndarray:
    model.eval()
    all_preds = []
    all_labels = []
    for X_batch, y_batch in dataloader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())
    return sk_confusion_matrix(all_labels, all_preds)


def cross_validate(
    model_class: type, X: np.ndarray, y: np.ndarray,
    class_weights: torch.Tensor, config: dict, n_folds: int = 5
) -> Dict[str, List[float]]:
    device = torch.device(config.get('device', 'cpu') if torch.cuda.is_available() else 'cpu')
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=config['training']['random_seed'])

    all_metrics = {'macro_f1': [], 'macro_precision': [], 'macro_recall': [], 'accuracy': []}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        logging.info(f"--- Fold {fold + 1}/{n_folds} ---")

        X_fold_train, X_fold_val = X[train_idx], X[val_idx]
        y_fold_train, y_fold_val = y[train_idx], y[val_idx]

        scaler_mean = X_fold_train.mean(axis=0)
        scaler_scale = X_fold_train.std(axis=0)
        X_fold_train_norm = (X_fold_train - scaler_mean) / scaler_scale
        X_fold_val_norm = (X_fold_val - scaler_mean) / scaler_scale

        train_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_fold_train_norm), torch.LongTensor(y_fold_train)
        )
        val_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_fold_val_norm), torch.LongTensor(y_fold_val)
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=config['training']['batch_size'], shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=config['training']['batch_size'], shuffle=False
        )

        model = model_class(
            input_dim=config['model']['input_dim'],
            hidden_dims=config['model']['hidden_dims'],
            num_classes=config['model']['num_classes'],
            dropout_rates=config['model']['dropout_rates']
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )

        for epoch in range(config['training']['num_epochs']):
            train_epoch(model, train_loader, criterion, optimizer, device)

        val_metrics = evaluate(model, val_loader, device)
        for k in all_metrics:
            all_metrics[k].append(val_metrics[k])
        logging.info(f"  Fold {fold + 1} - Macro F1: {val_metrics['macro_f1']:.4f}")

    for k in all_metrics:
        mean_val = np.mean(all_metrics[k])
        std_val = np.std(all_metrics[k])
        logging.info(f"CV {k}: {mean_val:.4f} ± {std_val:.4f}")

    return all_metrics


def train_baseline(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    model_type: str = 'logistic'
) -> Dict[str, float]:
    trainer = BaselineTrainer(random_seed=42)
    if model_type == 'logistic':
        return trainer.train_logistic_regression(X_train, y_train, X_test, y_test)
    else:
        return trainer.train_random_forest(X_train, y_train, X_test, y_test)


def save_checkpoint(
    model: nn.Module, scaler_mean: np.ndarray, scaler_scale: np.ndarray,
    config: dict, path: str, metrics: dict = None
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config['model'],
        'training_info': metrics or {}
    }
    torch.save(checkpoint, path)


def train_model(config: dict) -> None:
    set_seeds(config['training']['random_seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    logging.info(f"Config: {json.dumps(config, indent=2)}")

    preprocessor = DataPreprocessor(
        config['data']['data_path'],
        test_size=config['data']['test_size'],
        random_seed=config['training']['random_seed']
    )

    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.load_data()
    logging.info(f"Data loaded - Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    X_train_norm, X_val_norm, X_test_norm = preprocessor.normalize(X_train, X_val, X_test)
    logging.info("Data normalized (scaler fit on train only)")

    class_weights = preprocessor.compute_class_weights(
        y_train, smoothing=config['data'].get('class_weight_smoothing', 1)
    )
    logging.info(f"Class weights computed: {class_weights.numpy()}")

    train_loader, val_loader, test_loader = preprocessor.create_dataloaders(
        X_train_norm, y_train, X_val_norm, y_val, X_test_norm, y_test,
        config['training']['batch_size']
    )
    logging.info("DataLoaders created")

    history = {
        'cross_validation': None,
        'final_training': {'epochs': [], 'best_epoch': 0, 'best_val_macro_f1': 0.0},
        'test_evaluation': {},
        'baseline_comparison': {}
    }

    if config['training'].get('run_cross_validation', True):
        logging.info("Starting 5-Fold Cross-Validation...")
        X_full_train = np.vstack([X_train, X_val])
        y_full_train = np.concatenate([y_train, y_val])

        X_full_mean = X_full_train.mean(axis=0)
        X_full_std = X_full_train.std(axis=0)
        X_full_norm = (X_full_train - X_full_mean) / X_full_std

        cv_results = cross_validate(
            MLPClassifier, X_full_norm, y_full_train, class_weights, config,
            config['training']['n_folds']
        )
        history['cross_validation'] = {
            'n_folds': config['training']['n_folds'],
            'metrics': {
                k: {
                    'mean': float(np.mean(v)),
                    'std': float(np.std(v)),
                    'folds': [float(x) for x in v]
                }
                for k, v in cv_results.items()
            }
        }

    model = MLPClassifier(
        input_dim=config['model']['input_dim'],
        hidden_dims=config['model']['hidden_dims'],
        num_classes=config['model']['num_classes'],
        dropout_rates=config['model']['dropout_rates']
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    best_f1 = 0.0
    best_epoch = 0
    patience = 15
    patience_counter = 0

    logging.info("Starting final training...")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )

    for epoch in range(1, config['training']['num_epochs'] + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)

        epoch_info = {
            'epoch': epoch,
            'train_loss': round(train_loss, 4),
            'val_macro_f1': round(val_metrics['macro_f1'], 4),
            'val_macro_precision': round(val_metrics['macro_precision'], 4),
            'val_macro_recall': round(val_metrics['macro_recall'], 4),
            'val_accuracy': round(val_metrics['accuracy'], 4)
        }
        history['final_training']['epochs'].append(epoch_info)

        logging.info(
            f"Epoch {epoch}/{config['training']['num_epochs']} - "
            f"Loss: {train_loss:.4f} - "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f} - "
            f"Val Accuracy: {val_metrics['accuracy']:.4f}"
        )

        scheduler.step(val_metrics['macro_f1'])

        if val_metrics['macro_f1'] > best_f1:
            best_f1 = val_metrics['macro_f1']
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(
                model, preprocessor.scaler_mean, preprocessor.scaler_scale,
                config, config['paths']['model_save_path'],
                {'final_macro_f1_val': val_metrics['macro_f1'], 'best_epoch': epoch}
            )
            logging.info(f"  New best model saved (Macro F1: {best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logging.info(f"Early stopping at epoch {epoch}")
                break

    history['final_training']['best_epoch'] = best_epoch
    history['final_training']['best_val_macro_f1'] = round(best_f1, 4)

    logging.info("Loading best model for final test evaluation...")
    checkpoint = torch.load(config['paths']['model_save_path'], map_location=device)
    model = MLPClassifier(
        input_dim=config['model']['input_dim'],
        hidden_dims=config['model']['hidden_dims'],
        num_classes=config['model']['num_classes'],
        dropout_rates=config['model']['dropout_rates']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    test_metrics = evaluate(model, test_loader, device)
    logging.info(
        f"Test Evaluation - "
        f"Macro F1: {test_metrics['macro_f1']:.4f} - "
        f"Macro Precision: {test_metrics['macro_precision']:.4f} - "
        f"Macro Recall: {test_metrics['macro_recall']:.4f} - "
        f"Accuracy: {test_metrics['accuracy']:.4f}"
    )

    cm = compute_confusion_matrix(model, test_loader, device)
    history['test_evaluation'] = {
        'macro_f1': round(test_metrics['macro_f1'], 4),
        'macro_precision': round(test_metrics['macro_precision'], 4),
        'macro_recall': round(test_metrics['macro_recall'], 4),
        'accuracy': round(test_metrics['accuracy'], 4),
        'confusion_matrix': cm.tolist()
    }

    if config['training'].get('train_baseline', True):
        logging.info("Training baseline models...")
        baseline_trainer = BaselineTrainer(random_seed=config['training']['random_seed'])

        lr_metrics = baseline_trainer.train_logistic_regression(
            X_train_norm, y_train, X_test_norm, y_test
        )
        rf_metrics = baseline_trainer.train_random_forest(
            X_train_norm, y_train, X_test_norm, y_test
        )
        baseline_trainer.save_results(config['paths']['baseline_results_path'])

        comparison = baseline_trainer.compare_with_mlp(test_metrics)
        comparison.to_csv('models/model_comparison.csv')

        history['baseline_comparison'] = {
            'logistic_regression': lr_metrics,
            'random_forest': rf_metrics
        }
        logging.info(f"Baseline comparison:\n{comparison}")

    preprocessor.save_scaler_params(config['paths']['scaler_params_path'])
    logging.info(f"Scaler params saved to {config['paths']['scaler_params_path']}")

    with open(config['paths']['history_save_path'], 'w') as f:
        json.dump(history, f, indent=2)
    logging.info(f"Training history saved to {config['paths']['history_save_path']}")

    with open('models/config.json', 'w') as f:
        json.dump(config, f, indent=2)

    logging.info("Training complete!")

    if test_metrics['macro_f1'] >= 0.95:
        logging.info(f"✓ Target achieved: Macro F1 = {test_metrics['macro_f1']:.4f} >= 0.95")
    else:
        logging.warning(f"✗ Target not reached: Macro F1 = {test_metrics['macro_f1']:.4f} < 0.95")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        config_path = 'config.json'

    with open(config_path, 'r') as f:
        cfg = json.load(f)

    train_model(cfg)
