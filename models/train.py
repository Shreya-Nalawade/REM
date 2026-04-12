"""
REM Model Training Pipeline Orchestrator
Coordinates data loading, model training, fusion, and evaluation
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import json

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from dataset.preprocess import prepare_dataset
from models.xgb_model import XGBModel
from models.rf_model import RFModel
from models.fuser import REMFuser
from models.model_output import ModelOutput, ModalityResult


class REMTrainingPipeline:
    """
    Complete REM model training pipeline
    Handles: data loading → feature selection → model training → fusion → results
    """
    
    def __init__(self, data_dir: str = '.', output_dir: str = './output'):
        """
        Initialize training pipeline
        
        Args:
            data_dir: Directory containing raw datasets
            output_dir: Directory to save results
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.features = None
        self.labels = None
        self.test_features = None  # Hold-out test set
        self.test_labels = None    # Hold-out test labels
        self.models = {}
        self.modality_result: Optional[ModalityResult] = None
        self.fuser: Optional[REMFuser] = None
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
    
    def load_and_prepare_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load and preprocess data
        
        Returns:
            Tuple of (features, labels)
        """
        print("\n" + "="*60)
        print("STEP 1: DATA LOADING AND PREPROCESSING")
        print("="*60)
        
        self.features, self.labels = prepare_dataset(
            data_dir=self.data_dir,
            output_dir=os.path.join(self.output_dir, 'processed_data')
        )
        
        print(f"\n✓ Data prepared: {self.features.shape}")
        print(f"  Features: {self.features.shape[1]} columns")
        print(f"  Samples: {self.features.shape[0]} rows")
        print(f"  Labels distribution:\n{self.labels.value_counts()}")
        
        return self.features, self.labels
    
    def select_rem_features(self) -> pd.DataFrame:
        """
        Select REM-specific features for model training and create test split
        
        Returns:
            Selected training features dataframe
        """
        print("\n" + "="*60)
        print("STEP 2: REM FEATURE SELECTION & TEST SPLIT")
        print("="*60)
        
        from sklearn.model_selection import train_test_split
        
        # Create hold-out test set (20% of data)
        self.features, self.test_features, self.labels, self.test_labels = train_test_split(
            self.features, self.labels, test_size=0.2, random_state=42, stratify=self.labels
        )
        
        print(f"Created test split: Train {self.features.shape[0]}, Test {self.test_features.shape[0]}")
        
        # REM symptom features
        rem_symptoms = [col for col in self.features.columns 
                       if any(term in col for term in ['drm', 'slp', 'ptcg', 'awaken', 'remem', 'dstrb'])]
        
        # Comorbidity features
        comorbidity = [col for col in self.features.columns 
                      if any(term in col for term in ['stroke', 'hetra', 'parkism', 'rls', 'narclpsy', 'deprs', 'epilepsy'])]
        
        # Select top features based on variance
        selected_features = []
        
        # Add high-variance features
        for col in self.features.columns:
            if col in rem_symptoms or col in comorbidity:
                if self.features[col].std() > 0:
                    selected_features.append(col)
        
        # If too few features, include all available
        if len(selected_features) < 5:
            selected_features = [col for col in self.features.columns 
                               if self.features[col].std() > 0]
        
        selected_data = self.features[selected_features].copy()
        selected_test_data = self.test_features[selected_features].copy()
        
        print(f"\n✓ Selected {len(selected_features)} REM features:")
        for i, feat in enumerate(selected_features, 1):
            print(f"  {i}. {feat}")
        
        self.features = selected_data
        self.test_features = selected_test_data
        return selected_data
    
    def train_xgb_model(self) -> ModelOutput:
        """
        Train XGBoost model with proper train/val/test split
        
        Returns:
            ModelOutput object
        """
        print("\n" + "="*60)
        print("STEP 3A: TRAINING XGBoost MODEL")
        print("="*60)
        
        from sklearn.model_selection import train_test_split
        
        # Split training data further: 75% train, 25% validation (from the 80% training data)
        X_train, X_val, y_train, y_val = train_test_split(
            self.features, self.labels, test_size=0.25, random_state=42, stratify=self.labels
        )
        
        print(f"Training splits: Train {X_train.shape[0]}, Val {X_val.shape[0]}, Test {self.test_features.shape[0]}")
        
        xgb_params = {
            'n_estimators': 150,
            'max_depth': 7,
            'learning_rate': 0.1,
            'subsample': 0.85,
            'colsample_bytree': 0.8,
            'reg_lambda': 1.5,
            'reg_alpha': 0.8,
        }
        
        xgb_model = XGBModel(model_name="XGBoost", **xgb_params)
        
        # Train with validation monitoring
        train_result = xgb_model.train(X_train, y_train, validation_split=0.2)
        
        # Evaluate on different sets
        train_metrics = xgb_model.evaluate(X_train, y_train)
        val_metrics = xgb_model.evaluate(X_val, y_val)
        test_metrics = xgb_model.evaluate(self.test_features, self.test_labels)
        
        print(f"\nXGBoost Performance:")
        print(f"  Train - Accuracy: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1_score']:.4f}")
        print(f"  Val   - Accuracy: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1_score']:.4f}")
        print(f"  Test  - Accuracy: {test_metrics['accuracy']:.4f}, F1: {test_metrics['f1_score']:.4f}")
        
        # Check for overfitting
        train_acc = train_metrics['accuracy']
        val_acc = val_metrics['accuracy']
        test_acc = test_metrics['accuracy']
        
        if train_acc > val_acc + 0.05 or train_acc > test_acc + 0.05:
            print("  ⚠️  WARNING: Possible overfitting detected!")
            print(".4f")
        else:
            print("  ✓ No significant overfitting detected")
        
        # Get model output on test set for consistency
        model_output = xgb_model.get_model_output(self.test_features, self.test_labels)
        model_output.model_name = "XGBoost"  # Ensure correct name
        
        # Note: Model will be saved as part of final ensemble, not separately
        self.models['xgb'] = xgb_model
        return model_output
    
    def train_rf_model(self) -> ModelOutput:
        """
        Train Random Forest model with proper train/val/test split
        
        Returns:
            ModelOutput object
        """
        print("\n" + "="*60)
        print("STEP 3B: TRAINING RANDOM FOREST MODEL")
        print("="*60)
        
        from sklearn.model_selection import train_test_split
        
        # Split training data further: 75% train, 25% validation (from the 80% training data)
        X_train, X_val, y_train, y_val = train_test_split(
            self.features, self.labels, test_size=0.25, random_state=42, stratify=self.labels
        )
        
        print(f"Training splits: Train {X_train.shape[0]}, Val {X_val.shape[0]}, Test {self.test_features.shape[0]}")
        
        rf_params = {
            'n_estimators': 150,
            'max_depth': 25,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
        }
        
        rf_model = RFModel(model_name="RandomForest", **rf_params)
        
        # Train model
        train_result = rf_model.train(X_train, y_train, validation_split=0.2)
        
        # Evaluate on different sets
        train_metrics = rf_model.evaluate(X_train, y_train)
        val_metrics = rf_model.evaluate(X_val, y_val)
        test_metrics = rf_model.evaluate(self.test_features, self.test_labels)
        
        print(f"\nRandom Forest Performance:")
        print(f"  Train - Accuracy: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1_score']:.4f}")
        print(f"  Val   - Accuracy: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1_score']:.4f}")
        print(f"  Test  - Accuracy: {test_metrics['accuracy']:.4f}, F1: {test_metrics['f1_score']:.4f}")
        
        # Check for overfitting
        train_acc = train_metrics['accuracy']
        val_acc = val_metrics['accuracy']
        test_acc = test_metrics['accuracy']
        
        if train_acc > val_acc + 0.05 or train_acc > test_acc + 0.05:
            print("  ⚠️  WARNING: Possible overfitting detected!")
            print(".4f")
        else:
            print("  ✓ No significant overfitting detected")
        
        # Get model output on test set for consistency
        model_output = rf_model.get_model_output(self.test_features, self.test_labels)
        model_output.model_name = "RandomForest"  # Ensure correct name
        
        # Note: Model will be saved as part of final ensemble, not separately
        self.models['rf'] = rf_model
        return model_output
    
    def fuse_models(self, model_outputs: list, fusion_method: str = "voting",
                   fusion_weights: Optional[Dict[str, float]] = None) -> ModalityResult:
        """
        Fuse multiple models through the unified REMFuser module
        
        Args:
            model_outputs: List of ModelOutput objects
            fusion_method: 'voting' or 'averaging'
            fusion_weights: Optional weights for models
            
        Returns:
            ModalityResult with fused predictions
        """
        print("\n" + "="*60)
        print("STEP 4: INTRA-MODAL FUSION")
        print("="*60)
        
        self.fuser = REMFuser(fusion_method=fusion_method, fusion_weights=fusion_weights)
        self.fuser.add_model('XGBoost', self.models['xgb'], model_outputs[0])
        self.fuser.add_model('RandomForest', self.models['rf'], model_outputs[1])
        
        self.modality_result = self.fuser.create_modality_result(
            X_test=self.test_features,
            y_true=self.test_labels
        )
        
        print("\n" + "FUSED ENSEMBLE SUMMARY")
        print(f"  Fusion method: {self.modality_result.fusion_method}")
        print(f"  Models fused: {', '.join([m.model_name for m in self.modality_result.model_outputs])}")
        print(f"  Ensemble accuracy: {self.modality_result.ensemble_accuracy:.4f}")
        return self.modality_result
    
    def create_final_ensemble(self, xgb_output: ModelOutput, rf_output: ModelOutput,
                             fusion_method: str = "voting",
                             fusion_weights: Optional[Dict[str, float]] = None) -> None:
        """
        Create and save the final fused ensemble as a single .pkl file
        
        Args:
            xgb_output: ModelOutput from XGBoost
            rf_output: ModelOutput from RandomForest
            fusion_method: Method for fusing predictions
            fusion_weights: Optional weights for models
        """
        print("\nCreating final fused ensemble...")
        
        # Create fuser
        fuser = REMFuser(fusion_method=fusion_method, fusion_weights=fusion_weights)
        
        # Add models to fuser
        fuser.add_model('XGBoost', self.models['xgb'], xgb_output)
        fuser.add_model('RandomForest', self.models['rf'], rf_output)
        
        # Save as single ensemble .pkl file
        ensemble_pkl_path = os.path.join(self.output_dir, 'rem_ensemble.pkl')
        fuser.save_ensemble(ensemble_pkl_path)
        
        print(f"\n✓ Final fused ensemble saved: {ensemble_pkl_path}")
    
    def save_results(self) -> None:
        """Save final results to disk"""
        print("\n" + "="*60)
        print("STEP 5: SAVING RESULTS")
        print("="*60)
        
        if self.modality_result is None:
            print("No modality result to save")
            return
        
        # Save as JSON
        json_path = os.path.join(self.output_dir, 'modality_result.json')
        self.modality_result.save_to_json(json_path)
        
        # Save detailed report
        report_path = os.path.join(self.output_dir, 'training_report.txt')
        self._save_report(report_path)
        
        # Save the final fused ensemble as one pickled model package
        if self.fuser:
            ensemble_pkl_path = os.path.join(self.output_dir, 'rem_ensemble.pkl')
            self.fuser.save_ensemble(ensemble_pkl_path)
        else:
            print("⚠️  No fused ensemble available to save.")
        
        print(f"\n✓ All results saved to {self.output_dir}")
    
    def _save_report(self, filepath: str) -> None:
        """Save detailed training report"""
        with open(filepath, 'w') as f:
            f.write("="*70 + "\n")
            f.write("REM SLEEP BEHAVIOR DISORDER - MODEL TRAINING REPORT\n")
            f.write("="*70 + "\n\n")
            
            # Dataset info
            f.write("DATASET INFORMATION\n")
            f.write("-"*70 + "\n")
            f.write(f"Total Samples: {len(self.labels)}\n")
            f.write(f"Features Used: {self.features.shape[1]}\n")
            f.write(f"Feature Names:\n")
            for feat in self.features.columns:
                f.write(f"  - {feat}\n")
            f.write(f"\nLabel Distribution:\n")
            for label, count in self.labels.value_counts().items():
                f.write(f"  Label {label}: {count} samples ({count/len(self.labels)*100:.2f}%)\n")
            
            # Individual models
            f.write("\n" + "="*70 + "\n")
            f.write("INDIVIDUAL MODEL PERFORMANCE\n")
            f.write("="*70 + "\n\n")
            
            for model_output in self.modality_result.model_outputs:
                f.write(f"{model_output.model_name}\n")
                f.write("-"*70 + "\n")
                summary = model_output.get_summary()
                f.write(f"  Accuracy:  {summary['accuracy']:.4f}\n")
                f.write(f"  Precision: {summary['precision']:.4f}\n")
                f.write(f"  Recall:    {summary['recall']:.4f}\n")
                f.write(f"  F1-Score:  {summary['f1_score']:.4f}\n")
                if summary['auc_roc']:
                    f.write(f"  AUC-ROC:   {summary['auc_roc']:.4f}\n")
                f.write("\n")
            
            # Ensemble results
            f.write("\n" + "="*70 + "\n")
            f.write("ENSEMBLE RESULTS (Fused)\n")
            f.write("="*70 + "\n\n")
            f.write(f"Fusion Method: {self.modality_result.fusion_method}\n")
            f.write(f"Accuracy:  {self.modality_result.ensemble_accuracy:.4f}\n")
            f.write(f"Precision: {self.modality_result.ensemble_precision:.4f}\n")
            f.write(f"Recall:    {self.modality_result.ensemble_recall:.4f}\n")
            f.write(f"F1-Score:  {self.modality_result.ensemble_f1:.4f}\n")
            if self.modality_result.ensemble_auc_roc:
                f.write(f"AUC-ROC:   {self.modality_result.ensemble_auc_roc:.4f}\n")
            
            # Top features
            f.write("\n" + "="*70 + "\n")
            f.write("TOP 10 AGGREGATED FEATURES\n")
            f.write("="*70 + "\n\n")
            
            top_features = list(self.modality_result.aggregated_feature_importance.items())[:10]
            for i, (feat, importance) in enumerate(top_features, 1):
                f.write(f"{i}. {feat}: {importance:.4f}\n")
        
        print(f"✓ Report saved to {filepath}")
    
    def run_complete_pipeline(self, fusion_method: str = "voting",
                             fusion_weights: Optional[Dict[str, float]] = None) -> ModalityResult:
        """
        Execute complete training pipeline with proper overfitting checks
        
        Args:
            fusion_method: Method for fusing models
            fusion_weights: Optional weights for fusion
            
        Returns:
            Final ModalityResult
        """
        print("\n" + "#"*60)
        print("# REM MODEL TRAINING PIPELINE")
        print("#"*60)
        
        try:
            # Step 1: Load data
            self.load_and_prepare_data()
            
            # Step 2: Select features
            self.select_rem_features()
            
            # Step 3: Train models (they now handle their own train/val/test splits internally)
            xgb_output = self.train_xgb_model()
            rf_output = self.train_rf_model()
            
            model_outputs = [xgb_output, rf_output]
            
            # Step 4: Fuse models - Note: fusion now uses test set performance
            self.modality_result = self.fuse_models(
                model_outputs,
                fusion_method=fusion_method,
                fusion_weights=fusion_weights
            )
            
            # Step 5: Save results
            self.save_results()
            
            print("\n" + "#"*60)
            print("# ✓ PIPELINE COMPLETED SUCCESSFULLY")
            print("#"*60 + "\n")
            
            return self.modality_result
        
        except Exception as e:
            print(f"\n✗ Pipeline failed: {str(e)}")
            import traceback
            traceback.print_exc()
            raise


# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = REMTrainingPipeline(
        data_dir='../dataset',
        output_dir='./output'
    )
    
    # Run complete pipeline
    modality_result = pipeline.run_complete_pipeline(
        fusion_method="voting",  # or "averaging"
        fusion_weights=None  # or {'XGBoost': 0.6, 'RandomForest': 0.4}
    )
    
    # Access results
    print("\n" + "="*60)
    print("FINAL MODALITY RESULT")
    print("="*60)
    print(modality_result)



