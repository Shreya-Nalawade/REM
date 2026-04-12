"""
REM Fuser Module
Combines trained REM models into a single unified ensemble package
Saves the fused ensemble as a single .pkl file for deployment
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from models.model_output import ModelOutput, ModalityResult


class REMFuser:
    """
    Fuses multiple trained models into a single final ensemble model package.
    Handles prediction, probability fusion, evaluation, and serialization.
    """

    def __init__(self, fusion_method: str = "voting", 
                 fusion_weights: Optional[Dict[str, float]] = None):
        self.fusion_method = fusion_method
        self.fusion_weights = fusion_weights or {}
        self.models: Dict[str, Dict] = {}
        self.feature_names: Optional[List[str]] = None
        self.model_outputs: List[ModelOutput] = []
        self.ensemble_data: Optional[Dict] = None
        self.model_metrics: Dict[str, Dict] = {}

    def add_model(self, model_name: str, model_object, model_output: ModelOutput) -> None:
        self.models[model_name] = {
            'model': model_object,
            'output': model_output,
            'predictions': model_output.predictions,
            'probabilities': model_output.probabilities,
            'importance': model_output.feature_importance
        }

        if model_output is not None:
            self.model_outputs.append(model_output)

        if self.feature_names is None and hasattr(model_object, 'feature_names'):
            self.feature_names = model_object.feature_names

    def fuse_predictions(self, X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        all_predictions = []
        all_probabilities = []

        for model_name, model_data in self.models.items():
            model = model_data['model']
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)
            all_predictions.append(preds)
            all_probabilities.append(probs)

        if self.fusion_method == "weighted_voting":
            fused_preds = self._weighted_voting_fusion(all_predictions)
        elif self.fusion_method == "averaging":
            fused_preds = self._averaging_fusion(all_probabilities)
        elif self.fusion_method == "weighted_averaging":
            fused_preds = self._weighted_averaging_fusion(all_probabilities)
        else:
            fused_preds = self._voting_fusion(all_predictions)

        fused_probs = self._fuse_probabilities(all_probabilities)
        return fused_preds, fused_probs

    def _voting_fusion(self, predictions_list: List[np.ndarray]) -> np.ndarray:
        stacked = np.column_stack(predictions_list)
        fused = np.apply_along_axis(lambda x: np.bincount(x.astype(int)).argmax(), axis=1, arr=stacked)
        return fused

    def _weighted_voting_fusion(self, predictions_list: List[np.ndarray]) -> np.ndarray:
        if not self.fusion_weights:
            return self._voting_fusion(predictions_list)

        n_classes = int(np.max(np.concatenate(predictions_list))) + 1
        weighted_votes = np.zeros((len(predictions_list[0]), n_classes), dtype=float)
        for idx, (model_name, model_data) in enumerate(self.models.items()):
            weight = self.fusion_weights.get(model_name, 1.0)
            predictions = predictions_list[idx].astype(int)
            for row_index, pred in enumerate(predictions):
                weighted_votes[row_index, pred] += weight

        return np.argmax(weighted_votes, axis=1)

    def _averaging_fusion(self, probabilities_list: List[np.ndarray]) -> np.ndarray:
        stacked = np.stack(probabilities_list, axis=0)
        avg_probs = np.mean(stacked, axis=0)
        return np.argmax(avg_probs, axis=1)

    def _weighted_averaging_fusion(self, probabilities_list: List[np.ndarray]) -> np.ndarray:
        if not self.fusion_weights:
            return self._averaging_fusion(probabilities_list)

        weighted_sum = np.zeros_like(probabilities_list[0], dtype=float)
        for idx, (model_name, _) in enumerate(self.models.items()):
            weight = self.fusion_weights.get(model_name, 1.0)
            weighted_sum += probabilities_list[idx] * weight

        return np.argmax(weighted_sum, axis=1)

    def _fuse_probabilities(self, probabilities_list: List[np.ndarray]) -> np.ndarray:
        stacked = np.stack(probabilities_list, axis=0)
        return np.mean(stacked, axis=0)

    def create_modality_result(self, X_test: pd.DataFrame,
                               y_true: Optional[pd.Series] = None) -> ModalityResult:
        if not self.models:
            raise ValueError("No models have been added to the ensemble.")

        fused_predictions, fused_probabilities = self.fuse_predictions(X_test)
        modality_result = ModalityResult(
            modality_name="REM",
            model_outputs=self.model_outputs,
            fused_predictions=fused_predictions,
            fused_probabilities=fused_probabilities,
            fusion_method=self.fusion_method,
            fusion_weights=self.fusion_weights
        )

        if y_true is not None:
            metrics = self._evaluate_ensemble(fused_predictions, fused_probabilities, y_true)
            modality_result.ensemble_accuracy = metrics['accuracy']
            modality_result.ensemble_precision = metrics['precision']
            modality_result.ensemble_recall = metrics['recall']
            modality_result.ensemble_f1 = metrics['f1_score']
            modality_result.ensemble_auc_roc = metrics.get('auc_roc')

        modality_result.aggregated_feature_importance = self._aggregate_feature_importance()
        return modality_result

    def _evaluate_ensemble(self, predictions: np.ndarray,
                           probabilities: np.ndarray,
                           y_true: pd.Series) -> Dict[str, float]:
        metrics = {
            'accuracy': accuracy_score(y_true, predictions),
            'precision': precision_score(y_true, predictions, average='weighted', zero_division=0),
            'recall': recall_score(y_true, predictions, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, predictions, average='weighted', zero_division=0),
        }

        try:
            n_classes = len(np.unique(y_true))
            if probabilities is not None and probabilities.shape[1] >= 2:
                if n_classes == 2:
                    metrics['auc_roc'] = roc_auc_score(y_true, probabilities[:, 1])
                else:
                    metrics['auc_roc'] = roc_auc_score(y_true, probabilities, multi_class='ovr', average='weighted')
            else:
                metrics['auc_roc'] = None
        except Exception:
            metrics['auc_roc'] = None

        return metrics

    def _aggregate_feature_importance(self) -> Dict[str, float]:
        all_features = set()
        for model_output in self.model_outputs:
            if model_output.feature_importance:
                all_features.update(model_output.feature_importance.keys())

        aggregated = {}
        for feature in all_features:
            values = [
                model_output.feature_importance.get(feature, 0.0)
                for model_output in self.model_outputs
                if model_output.feature_importance
            ]
            aggregated[feature] = float(np.mean(values)) if values else 0.0

        return dict(sorted(aggregated.items(), key=lambda item: item[1], reverse=True))

    def get_ensemble_dict(self) -> Dict:
        ensemble_dict = {
            'fusion_method': self.fusion_method,
            'fusion_weights': self.fusion_weights,
            'feature_names': self.feature_names,
            'models': {},
            'model_metrics': {},
            'metadata': {
                'n_models': len(self.models),
                'model_names': list(self.models.keys()),
            }
        }

        for model_name, model_data in self.models.items():
            ensemble_dict['models'][model_name] = {
                'model': model_data['model'],
                'feature_importance': model_data['importance'],
            }
            if model_data['output']:
                ensemble_dict['model_metrics'][model_name] = {
                    'accuracy': model_data['output'].accuracy,
                    'precision': model_data['output'].precision,
                    'recall': model_data['output'].recall,
                    'f1_score': model_data['output'].f1_score,
                    'auc_roc': model_data['output'].auc_roc,
                }
            else:
                ensemble_dict['model_metrics'][model_name] = {}

        return ensemble_dict

    def save_ensemble(self, filepath: str) -> None:
        ensemble_dict = self.get_ensemble_dict()
        joblib.dump(ensemble_dict, filepath)
        print(f"[OK] Fused ensemble saved to {filepath}")

    def load_ensemble(self, filepath: str) -> None:
        ensemble_dict = joblib.load(filepath)
        self.fusion_method = ensemble_dict['fusion_method']
        self.fusion_weights = ensemble_dict['fusion_weights']
        self.feature_names = ensemble_dict['feature_names']
        self.ensemble_data = ensemble_dict
        self.model_metrics = ensemble_dict.get('model_metrics', {})

        for model_name, model_data in ensemble_dict['models'].items():
            self.models[model_name] = {
                'model': model_data['model'],
                'output': None,
                'predictions': None,
                'probabilities': None,
                'importance': model_data.get('feature_importance', {})
            }

        print(f"[OK] Fused ensemble loaded from {filepath}")

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise ValueError("No models in ensemble. Load or add models first.")

        fused_preds, _ = self.fuse_predictions(X_test)
        return fused_preds

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise ValueError("No models in ensemble. Load or add models first.")

        _, fused_probs = self.fuse_predictions(X_test)
        return fused_probs

    def get_model_info(self) -> Dict:
        if self.model_metrics:
            return self.model_metrics

        info = {}
        for model_name, model_data in self.models.items():
            if model_data['output']:
                info[model_name] = {
                    'accuracy': model_data['output'].accuracy,
                    'precision': model_data['output'].precision,
                    'recall': model_data['output'].recall,
                    'f1_score': model_data['output'].f1_score,
                    'auc_roc': model_data['output'].auc_roc,
                }
            else:
                info[model_name] = {}
        return info


class EnsembleFromModels:
    """
    Loads trained models and creates a unified ensemble.
    Bridges individual model .pkl files into a single ensemble.
    """

    @staticmethod
    def create_ensemble_from_models(xgb_model_path: str,
                                   rf_model_path: str,
                                   xgb_output: ModelOutput,
                                   rf_output: ModelOutput,
                                   fusion_method: str = "voting",
                                   fusion_weights: Optional[Dict] = None) -> REMFuser:
        raise NotImplementedError("This helper class is deprecated. Use REMFuser directly.")
        # Load individual models
        xgb = joblib.load(xgb_model_path)
        rf = joblib.load(rf_model_path)
        
        # Create fuser
        fuser = REMFuser(fusion_method=fusion_method, fusion_weights=fusion_weights)
        
        # Add models
        fuser.add_model('XGBoost', xgb, xgb_output)
        fuser.add_model('RandomForest', rf, rf_output)
        
        return fuser
