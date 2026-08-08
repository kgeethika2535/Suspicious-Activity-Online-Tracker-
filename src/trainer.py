import numpy as np
import xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from scipy.stats import uniform, randint
try:
    from xgboost import callback
    XGBOOST_CALLBACKS_AVAILABLE = True
except ImportError:
    XGBOOST_CALLBACKS_AVAILABLE = False
from src.config import (
    N_ESTIMATORS, MAX_DEPTH, LEARNING_RATE, SUBSAMPLE, COLSAMPLE_BYTREE,
    MIN_CHILD_WEIGHT, GAMMA, REG_ALPHA, REG_LAMBDA, SCALE_POS_WEIGHT,
    EARLY_STOPPING_ROUNDS, N_JOBS, CV_FOLDS, RANDOM_STATE,
    USE_HYPERPARAMETER_TUNING, HYPERPARAMETER_TUNING_ITERATIONS
)
from src.utils import setup_logger

logger = setup_logger(__name__)

class XGBoostTrainer:
    def __init__(self, use_smote=False):
        self.model = None
        self.scaler = StandardScaler()
        self.use_smote = use_smote
        self.smote = SMOTE(random_state=RANDOM_STATE) if use_smote else None
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray) -> xgb.XGBClassifier:
        
        if self.use_smote:
            logger.info("Applying SMOTE for class imbalance (before scaling)...")
            try:
                X_train, y_train = self.smote.fit_resample(X_train, y_train)
                logger.info(f"After SMOTE - Normal: {np.sum(y_train == 0)}, Abnormal: {np.sum(y_train == 1)}")
            except Exception as e:
                logger.warning(f"SMOTE failed: {e}, continuing without SMOTE")
        
        logger.info("Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        normal_count = np.sum(y_train == 0)
        abnormal_count = np.sum(y_train == 1)
        calculated_scale_pos_weight = normal_count / abnormal_count if abnormal_count > 0 else SCALE_POS_WEIGHT
        
        logger.info(f"Training XGBoost model...")
        logger.info(f"Class distribution - Normal: {normal_count}, Abnormal: {abnormal_count}")
        logger.info(f"Using scale_pos_weight: {calculated_scale_pos_weight:.4f}")
        
        base_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': MAX_DEPTH,
            'learning_rate': LEARNING_RATE,
            'n_estimators': N_ESTIMATORS,
            'subsample': SUBSAMPLE,
            'colsample_bytree': COLSAMPLE_BYTREE,
            'min_child_weight': MIN_CHILD_WEIGHT,
            'gamma': GAMMA,
            'reg_alpha': REG_ALPHA,
            'reg_lambda': REG_LAMBDA,
            'scale_pos_weight': calculated_scale_pos_weight,
            'random_state': RANDOM_STATE,
            'n_jobs': N_JOBS,
            'tree_method': 'hist'
        }
        
        if USE_HYPERPARAMETER_TUNING:
            logger.info("Performing hyperparameter tuning...")
            param_distributions = {
                'max_depth': randint(6, 15),
                'learning_rate': uniform(0.005, 0.05),
                'n_estimators': randint(500, 2000),
                'subsample': uniform(0.7, 0.2),
                'colsample_bytree': uniform(0.7, 0.2),
                'min_child_weight': randint(3, 10),
                'gamma': uniform(0.1, 0.3),
                'reg_alpha': uniform(0.1, 1.0),
                'reg_lambda': uniform(5.0, 15.0)
            }
            
            base_model = xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='logloss',
                scale_pos_weight=calculated_scale_pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
                tree_method='hist'
            )
            
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
            
            random_search = RandomizedSearchCV(
                base_model,
                param_distributions,
                n_iter=HYPERPARAMETER_TUNING_ITERATIONS,
                cv=skf,
                scoring='accuracy',
                n_jobs=N_JOBS,
                random_state=RANDOM_STATE,
                verbose=1
            )
            
            random_search.fit(X_train_scaled, y_train)
            
            logger.info(f"Best parameters: {random_search.best_params_}")
            logger.info(f"Best CV score: {random_search.best_score_:.4f}")
            
            best_params_dict = random_search.best_params_.copy()
            for key, value in best_params_dict.items():
                if hasattr(value, 'item'):
                    best_params_dict[key] = value.item()
            
            self.model = xgb.XGBClassifier(
                objective='binary:logistic',
                eval_metric='logloss',
                scale_pos_weight=calculated_scale_pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
                tree_method='hist',
                **best_params_dict
            )
            params = best_params_dict
        else:
            self.model = xgb.XGBClassifier(**base_params)
            params = base_params
        
        try:
            if XGBOOST_CALLBACKS_AVAILABLE:
                early_stop = callback.EarlyStopping(
                    rounds=EARLY_STOPPING_ROUNDS,
                    save_best=True
                )
                self.model.fit(
                    X_train_scaled, y_train,
                    eval_set=[(X_val_scaled, y_val)],
                    callbacks=[early_stop],
                    verbose=False
                )
            else:
                fit_kwargs = {
                    'eval_set': [(X_val_scaled, y_val)],
                    'verbose': False
                }
                try:
                    fit_kwargs['early_stopping_rounds'] = EARLY_STOPPING_ROUNDS
                except:
                    pass
                self.model.fit(X_train_scaled, y_train, **fit_kwargs)
        except (TypeError, AttributeError):
            self.model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                verbose=False
            )
        
        if hasattr(self.model, 'best_iteration'):
            logger.info(f"Best iteration: {self.model.best_iteration}")
        if hasattr(self.model, 'best_score'):
            logger.info(f"Best score: {self.model.best_score}")
        
        return self.model
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray) -> dict:
        logger.info("Performing cross-validation...")
        
        X_scaled = self.scaler.transform(X)
        
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        
        cv_scores = cross_val_score(
            self.model, X_scaled, y,
            cv=skf,
            scoring='accuracy',
            n_jobs=N_JOBS
        )
        
        logger.info(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return {
            'mean': cv_scores.mean(),
            'std': cv_scores.std(),
            'scores': cv_scores
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def get_feature_importance(self) -> np.ndarray:
        if self.model is None:
            return np.array([])
        return self.model.feature_importances_

