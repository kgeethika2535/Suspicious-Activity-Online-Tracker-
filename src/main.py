import numpy as np
import pickle
import os
from src.data_loader import DataLoader
from src.pose_extractor import PoseExtractor
from src.feature_engineering import FeatureEngineer
from src.trainer import XGBoostTrainer
from src.evaluator import Evaluator
from src.config import MODELS_DIR, FEATURES_DIR
from src.utils import setup_logger

logger = setup_logger(__name__)

def main():
    logger.info("Starting training pipeline...")
    
    logger.info("Step 1: Loading data...")
    data_loader = DataLoader()
    video_paths, labels, categories, video_to_segments = data_loader.find_video_segments()
    
    if len(video_paths) == 0:
        logger.error("No videos found!")
        return
    
    train_paths, test_paths, train_labels, test_labels, train_cats, test_cats = data_loader.split_data_video_level(
        video_paths, labels, categories, video_to_segments
    )
    
    train_keypoints_file = FEATURES_DIR / "train_keypoints.pkl"
    test_keypoints_file = FEATURES_DIR / "test_keypoints.pkl"
    train_features_file = FEATURES_DIR / "train_features.pkl"
    test_features_file = FEATURES_DIR / "test_features.pkl"
    train_y_file = FEATURES_DIR / "train_y.pkl"
    test_y_file = FEATURES_DIR / "test_y.pkl"
    
    EXPECTED_FEATURE_DIM = 34 + (34 * 3) + (34 * 3) + 4
    X_train = None
    X_test = None
    
    if train_features_file.exists() and test_features_file.exists() and train_y_file.exists() and test_y_file.exists():
        logger.info("Loading cached features...")
        with open(train_features_file, 'rb') as f:
            X_train = pickle.load(f)
        with open(test_features_file, 'rb') as f:
            X_test = pickle.load(f)
        with open(train_y_file, 'rb') as f:
            y_train = pickle.load(f)
        with open(test_y_file, 'rb') as f:
            y_test = pickle.load(f)
        logger.info(f"Loaded cached features - Train: {X_train.shape}, Test: {X_test.shape}")
        
        expected_train_samples = len(train_paths)
        expected_test_samples = len(test_paths)
        
        should_regenerate = False
        
        if X_train.shape[1] != EXPECTED_FEATURE_DIM or X_test.shape[1] != EXPECTED_FEATURE_DIM:
            logger.warning(f"Feature dimensions mismatch! Expected {EXPECTED_FEATURE_DIM}, got {X_train.shape[1]}")
            should_regenerate = True
        elif len(X_train) > expected_train_samples or len(X_test) > expected_test_samples:
            logger.warning(f"Sample count mismatch! Expected train: {expected_train_samples}, got: {len(X_train)}. Expected test: {expected_test_samples}, got: {len(X_test)}")
            logger.info("Old cached features detected (multiple windows per video). Regenerating with new aggregation approach...")
            should_regenerate = True
        elif len(X_train) < expected_train_samples or len(X_test) < expected_test_samples:
            filtered_train = expected_train_samples - len(X_train)
            filtered_test = expected_test_samples - len(X_test)
            logger.info(f"Using cached features. {filtered_train} train and {filtered_test} test videos were filtered out due to insufficient keypoints.")
            logger.info(f"Train: {len(X_train)}/{expected_train_samples} ({len(X_train)/expected_train_samples*100:.1f}%), Test: {len(X_test)}/{expected_test_samples} ({len(X_test)/expected_test_samples*100:.1f}%)")
        
        if should_regenerate:
            logger.info("Deleting old cached features and regenerating...")
            if train_features_file.exists():
                os.remove(train_features_file)
            if test_features_file.exists():
                os.remove(test_features_file)
            if train_y_file.exists():
                os.remove(train_y_file)
            if test_y_file.exists():
                os.remove(test_y_file)
            X_train = None
            X_test = None
    
    if X_train is None or X_test is None:
        logger.info("Step 2: Extracting pose keypoints...")
        pose_extractor = PoseExtractor()
        
        if train_keypoints_file.exists() and test_keypoints_file.exists():
            logger.info("Loading cached keypoints...")
            with open(train_keypoints_file, 'rb') as f:
                train_keypoints = pickle.load(f)
            with open(test_keypoints_file, 'rb') as f:
                test_keypoints = pickle.load(f)
        else:
            logger.info("Extracting train keypoints...")
            train_keypoints = pose_extractor.extract_keypoints_batch(
                train_paths, frame_skip=1, cache_file=train_keypoints_file
            )
            
            logger.info("Extracting test keypoints...")
            test_keypoints = pose_extractor.extract_keypoints_batch(
                test_paths, frame_skip=1, cache_file=test_keypoints_file
            )
        
        logger.info("Step 3: Engineering features...")
        feature_engineer = FeatureEngineer()
        
        logger.info("Processing train features...")
        X_train, y_train = feature_engineer.process_all_videos(
            train_keypoints, train_labels, batch_size=100,
            cache_file_x=train_features_file, cache_file_y=train_y_file
        )
        
        logger.info("Processing test features...")
        X_test, y_test = feature_engineer.process_all_videos(
            test_keypoints, test_labels, batch_size=100,
            cache_file_x=test_features_file, cache_file_y=test_y_file
        )
    
    if len(X_train) == 0 or len(X_test) == 0:
        logger.error("No features extracted!")
        return
    
    logger.info(f"Train features shape: {X_train.shape}")
    logger.info(f"Test features shape: {X_test.shape}")
    
    split_idx = int(len(X_train) * 0.8)
    X_train_split = X_train[:split_idx]
    X_val_split = X_train[split_idx:]
    y_train_split = y_train[:split_idx]
    y_val_split = y_train[split_idx:]
    
    logger.info("Step 4: Training XGBoost model...")
    trainer = XGBoostTrainer()
    model = trainer.train(X_train_split, y_train_split, X_val_split, y_val_split)
    
    logger.info("Step 5: Evaluating model...")
    evaluator = Evaluator()
    
    y_test_pred = trainer.predict(X_test)
    y_test_proba = trainer.predict_proba(X_test)
    
    metrics = evaluator.evaluate(y_test, y_test_pred, y_test_proba)
    
    feature_importance = trainer.get_feature_importance()
    evaluator.plot_all(y_test, y_test_pred, y_test_proba, feature_importance, 
                      model=model, y_train=y_train_split)
    
    logger.info("Step 6: Performing cross-validation...")
    cv_results = trainer.cross_validate(X_train_split, y_train_split)
    logger.info(f"Cross-validation accuracy: {cv_results['mean']:.4f} (+/- {cv_results['std'] * 2:.4f})")
    
    logger.info("Step 7: Saving model...")
    model_path = MODELS_DIR / "xgboost_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    metadata_path = MODELS_DIR / "model_metadata.pkl"
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(scaler_path, 'wb') as f:
        pickle.dump(trainer.scaler, f)
    
    metadata = {
        'best_iteration': getattr(model, 'best_iteration', None),
        'best_score': getattr(model, 'best_score', None),
        'cv_mean': cv_results['mean'],
        'cv_std': cv_results['std'],
        'test_accuracy': metrics['accuracy'],
        'test_precision': metrics['precision'],
        'test_recall': metrics['recall'],
        'test_f1': metrics['f1_score'],
        'feature_count': X_train.shape[1],
        'train_samples': len(X_train_split),
        'val_samples': len(X_val_split),
        'test_samples': len(X_test)
    }
    
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    logger.info(f"Model saved to {model_path}")
    logger.info(f"Scaler saved to {scaler_path}")
    logger.info(f"Metadata saved to {metadata_path}")
    logger.info("Training pipeline completed!")

if __name__ == "__main__":
    main()
