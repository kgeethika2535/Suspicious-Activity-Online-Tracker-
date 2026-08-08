import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score
)
from src.config import PLOTS_DIR
from src.utils import setup_logger

logger = setup_logger(__name__)

class Evaluator:
    def __init__(self):
        self.plots_dir = PLOTS_DIR
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 12
        
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 y_proba: np.ndarray) -> dict:
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray):
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Abnormal'],
                   yticklabels=['Normal', 'Abnormal'])
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=14)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved confusion matrix plot")
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray):
        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=14)
        plt.ylabel('True Positive Rate', fontsize=14)
        plt.title('ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved ROC curve plot (AUC: {roc_auc:.4f})")
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_proba: np.ndarray):
        precision, recall, _ = precision_recall_curve(y_true, y_proba[:, 1])
        ap_score = average_precision_score(y_true, y_proba[:, 1])
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AP = {ap_score:.4f})')
        plt.xlabel('Recall', fontsize=14)
        plt.ylabel('Precision', fontsize=14)
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved Precision-Recall curve plot (AP: {ap_score:.4f})")
    
    def plot_feature_importance(self, feature_importance: np.ndarray, top_n: int = 30):
        if len(feature_importance) == 0:
            return
        
        indices = np.argsort(feature_importance)[::-1][:top_n]
        top_features = feature_importance[indices]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(indices)), top_features)
        plt.yticks(range(len(indices)), [f'Feature {i}' for i in indices])
        plt.xlabel('Importance', fontsize=14)
        plt.title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved feature importance plot")
    
    def plot_prediction_distribution(self, y_true: np.ndarray, y_proba: np.ndarray):
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.hist(y_proba[y_true == 0, 1], bins=50, alpha=0.7, label='Normal', color='green')
        plt.hist(y_proba[y_true == 1, 1], bins=50, alpha=0.7, label='Abnormal', color='red')
        plt.xlabel('Predicted Probability', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        normal_scores = y_proba[y_true == 0, 1]
        abnormal_scores = y_proba[y_true == 1, 1]
        plt.boxplot([normal_scores, abnormal_scores], labels=['Normal', 'Abnormal'])
        plt.ylabel('Predicted Probability', fontsize=12)
        plt.title('Probability Distribution by Class', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'prediction_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved prediction distribution plot")
    
    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray):
        report = classification_report(y_true, y_pred, 
                                     target_names=['Normal', 'Abnormal'],
                                     output_dict=True)
        
        report_path = self.plots_dir / 'classification_report.txt'
        with open(report_path, 'w') as f:
            f.write("Classification Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(classification_report(y_true, y_pred, 
                                        target_names=['Normal', 'Abnormal']))
            f.write("\n\nDetailed Metrics:\n")
            f.write(f"Accuracy: {report['accuracy']:.4f}\n")
            f.write(f"Macro Avg Precision: {report['macro avg']['precision']:.4f}\n")
            f.write(f"Macro Avg Recall: {report['macro avg']['recall']:.4f}\n")
            f.write(f"Macro Avg F1-Score: {report['macro avg']['f1-score']:.4f}\n")
            f.write(f"Weighted Avg Precision: {report['weighted avg']['precision']:.4f}\n")
            f.write(f"Weighted Avg Recall: {report['weighted avg']['recall']:.4f}\n")
            f.write(f"Weighted Avg F1-Score: {report['weighted avg']['f1-score']:.4f}\n")
        
        logger.info("Saved classification report")
        return report
    
    def plot_training_curves(self, model):
        if not hasattr(model, 'evals_result_') or model.evals_result_ is None:
            return
        
        evals_result = model.evals_result_
        if 'validation_0' not in evals_result:
            return
        
        train_loss = evals_result['validation_0']['logloss']
        epochs = range(1, len(train_loss) + 1)
        
        plt.figure(figsize=(12, 6))
        plt.plot(epochs, train_loss, 'b-', label='Validation Loss', linewidth=2)
        plt.xlabel('Iteration', fontsize=14)
        plt.ylabel('Log Loss', fontsize=14)
        plt.title('Training Curve', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'training_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved training curve plot")
    
    def plot_class_distribution(self, y_train: np.ndarray, y_test: np.ndarray):
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        train_counts = [np.sum(y_train == 0), np.sum(y_train == 1)]
        plt.bar(['Normal (0)', 'Abnormal (1)'], train_counts, color=['green', 'red'], alpha=0.7)
        plt.ylabel('Count', fontsize=12)
        plt.title('Training Set Class Distribution', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(train_counts):
            plt.text(i, v, str(v), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.subplot(1, 2, 2)
        test_counts = [np.sum(y_test == 0), np.sum(y_test == 1)]
        plt.bar(['Normal (0)', 'Abnormal (1)'], test_counts, color=['green', 'red'], alpha=0.7)
        plt.ylabel('Count', fontsize=12)
        plt.title('Test Set Class Distribution', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(test_counts):
            plt.text(i, v, str(v), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.plots_dir / 'class_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved class distribution plot")
    
    def plot_all(self, y_true: np.ndarray, y_pred: np.ndarray, 
                 y_proba: np.ndarray, feature_importance: np.ndarray, 
                 model=None, y_train: np.ndarray = None):
        self.plot_confusion_matrix(y_true, y_pred)
        self.plot_roc_curve(y_true, y_proba)
        self.plot_precision_recall_curve(y_true, y_proba)
        self.plot_feature_importance(feature_importance)
        self.plot_prediction_distribution(y_true, y_proba)
        self.generate_classification_report(y_true, y_pred)
        
        if model is not None:
            self.plot_training_curves(model)
        
        if y_train is not None:
            self.plot_class_distribution(y_train, y_true)

