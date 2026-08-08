import pandas as pd
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Tuple, Dict
from sklearn.model_selection import train_test_split
from collections import defaultdict
from src.config import (
    DATA_DIR, LABELS_DIR, ACTIVITY_CLASSES, RANDOM_STATE, TEST_SIZE,
    USE_BALANCED_SUBSET, MAX_SAMPLES_PER_CLASS, MAX_SAMPLES_PER_ACTIVITY, PLOTS_DIR
)
from src.utils import setup_logger

logger = setup_logger(__name__)

class DataLoader:
    def __init__(self):
        self.data_dir = DATA_DIR
        self.labels_dir = LABELS_DIR
        
    def load_labels(self) -> Dict[str, pd.DataFrame]:
        all_labels = {}
        for activity in ACTIVITY_CLASSES:
            csv_path = self.labels_dir / f"{activity}.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path, header=None, names=['video_name', 'class', 'label'])
                df = df.dropna(subset=['video_name', 'label'])
                df['label'] = pd.to_numeric(df['label'], errors='coerce')
                df = df.dropna(subset=['label'])
                df = df[df['label'].isin([0, 1])]
                all_labels[activity] = df
                logger.info(f"Loaded {len(df)} valid labels for {activity}")
        return all_labels
    
    def find_video_segments(self) -> Tuple[List[str], List[int], List[str], Dict[str, List[str]]]:
        all_labels = self.load_labels()
        video_paths = []
        labels = []
        categories = []
        video_to_segments = defaultdict(list)
        
        for activity, df in all_labels.items():
            activity_dir = self.data_dir / activity
            
            for _, row in df.iterrows():
                video_name = str(row['video_name']).strip()
                label = int(row['label'])
                
                base_video = video_name.rsplit('_', 1)[0] if '_' in video_name else video_name
                folder_name = f"{base_video}.mp4"
                
                segment_path = activity_dir / folder_name / f"{video_name}.mp4"
                if not segment_path.exists():
                    segment_path = activity_dir / video_name / f"{video_name}.mp4"
                if not segment_path.exists():
                    segment_path = activity_dir / f"{video_name}.mp4"
                
                if segment_path.exists():
                    video_paths.append(str(segment_path))
                    labels.append(label)
                    categories.append(activity)
                    video_to_segments[base_video].append(len(video_paths) - 1)
        
        logger.info(f"Found {len(video_paths)} video segments")
        logger.info(f"Normal (0): {labels.count(0)}, Abnormal (1): {labels.count(1)}")
        
        category_counts = {}
        for cat in categories:
            category_counts[cat] = category_counts.get(cat, 0) + 1
        logger.info(f"Category distribution: {category_counts}")
        logger.info(f"Unique base videos: {len(video_to_segments)}")
        
        original_paths = video_paths.copy()
        original_labels = labels.copy()
        original_categories = categories.copy()
        
        if USE_BALANCED_SUBSET:
            self._plot_class_distribution_before(original_labels, original_categories)
            video_paths, labels, categories, video_to_segments = self._create_balanced_subset(
                video_paths, labels, categories, video_to_segments
            )
            logger.info(f"After balancing: {len(video_paths)} video segments")
            logger.info(f"Normal (0): {labels.count(0)}, Abnormal (1): {labels.count(1)}")
            category_counts_after = {}
            for cat in categories:
                category_counts_after[cat] = category_counts_after.get(cat, 0) + 1
            logger.info(f"Balanced category distribution: {category_counts_after}")
            self._plot_class_distribution_after(labels, categories)
        
        return video_paths, labels, categories, video_to_segments
    
    def _plot_class_distribution_before(self, labels: List[int], categories: List[str]):
        plt.figure(figsize=(16, 10))
        
        plt.subplot(2, 2, 1)
        label_counts = [labels.count(0), labels.count(1)]
        plt.bar(['Normal (0)', 'Abnormal (1)'], label_counts, color=['green', 'red'], alpha=0.7)
        plt.ylabel('Count', fontsize=12)
        plt.title('Class Distribution (Before Balancing)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(label_counts):
            plt.text(i, v, str(v), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.subplot(2, 2, 2)
        category_counts = {}
        for cat in categories:
            category_counts[cat] = category_counts.get(cat, 0) + 1
        cats = list(category_counts.keys())
        counts = list(category_counts.values())
        plt.barh(cats, counts, alpha=0.7)
        plt.xlabel('Count', fontsize=12)
        plt.title('Activity Distribution (Before Balancing)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')
        
        plt.subplot(2, 2, 3)
        normal_by_cat = {}
        abnormal_by_cat = {}
        for cat in ACTIVITY_CLASSES:
            normal_by_cat[cat] = sum(1 for i, c in enumerate(categories) if c == cat and labels[i] == 0)
            abnormal_by_cat[cat] = sum(1 for i, c in enumerate(categories) if c == cat and labels[i] == 1)
        
        x = np.arange(len(ACTIVITY_CLASSES))
        width = 0.35
        normal_vals = [normal_by_cat.get(cat, 0) for cat in ACTIVITY_CLASSES]
        abnormal_vals = [abnormal_by_cat.get(cat, 0) for cat in ACTIVITY_CLASSES]
        
        plt.bar(x - width/2, normal_vals, width, label='Normal', color='green', alpha=0.7)
        plt.bar(x + width/2, abnormal_vals, width, label='Abnormal', color='red', alpha=0.7)
        plt.xlabel('Activity', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Class Distribution by Activity (Before)', fontsize=14, fontweight='bold')
        plt.xticks(x, ACTIVITY_CLASSES, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.subplot(2, 2, 4)
        imbalance_ratio = labels.count(0) / labels.count(1) if labels.count(1) > 0 else 0
        plt.text(0.5, 0.5, f'Imbalance Ratio: {imbalance_ratio:.2f}\nNormal: {labels.count(0)}\nAbnormal: {labels.count(1)}\nTotal: {len(labels)}',
                ha='center', va='center', fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        plt.axis('off')
        plt.title('Dataset Statistics (Before)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'class_distribution_before_balancing.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved class distribution plot (before balancing)")
    
    def _plot_class_distribution_after(self, labels: List[int], categories: List[str]):
        plt.figure(figsize=(16, 10))
        
        plt.subplot(2, 2, 1)
        label_counts = [labels.count(0), labels.count(1)]
        plt.bar(['Normal (0)', 'Abnormal (1)'], label_counts, color=['green', 'red'], alpha=0.7)
        plt.ylabel('Count', fontsize=12)
        plt.title('Class Distribution (After Balancing)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(label_counts):
            plt.text(i, v, str(v), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.subplot(2, 2, 2)
        category_counts = {}
        for cat in categories:
            category_counts[cat] = category_counts.get(cat, 0) + 1
        cats = list(category_counts.keys())
        counts = list(category_counts.values())
        plt.barh(cats, counts, alpha=0.7)
        plt.xlabel('Count', fontsize=12)
        plt.title('Activity Distribution (After Balancing)', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')
        
        plt.subplot(2, 2, 3)
        normal_by_cat = {}
        abnormal_by_cat = {}
        for cat in ACTIVITY_CLASSES:
            normal_by_cat[cat] = sum(1 for i, c in enumerate(categories) if c == cat and labels[i] == 0)
            abnormal_by_cat[cat] = sum(1 for i, c in enumerate(categories) if c == cat and labels[i] == 1)
        
        x = np.arange(len(ACTIVITY_CLASSES))
        width = 0.35
        normal_vals = [normal_by_cat.get(cat, 0) for cat in ACTIVITY_CLASSES]
        abnormal_vals = [abnormal_by_cat.get(cat, 0) for cat in ACTIVITY_CLASSES]
        
        plt.bar(x - width/2, normal_vals, width, label='Normal', color='green', alpha=0.7)
        plt.bar(x + width/2, abnormal_vals, width, label='Abnormal', color='red', alpha=0.7)
        plt.xlabel('Activity', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Class Distribution by Activity (After)', fontsize=14, fontweight='bold')
        plt.xticks(x, ACTIVITY_CLASSES, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.subplot(2, 2, 4)
        imbalance_ratio = labels.count(0) / labels.count(1) if labels.count(1) > 0 else 0
        balance_diff = abs(labels.count(0) - labels.count(1))
        plt.text(0.5, 0.5, f'Imbalance Ratio: {imbalance_ratio:.2f}\nNormal: {labels.count(0)}\nAbnormal: {labels.count(1)}\nBalance Diff: {balance_diff}',
                ha='center', va='center', fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        plt.axis('off')
        plt.title('Dataset Statistics (After)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'class_distribution_after_balancing.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved class distribution plot (after balancing)")
    
    def _create_balanced_subset(self, video_paths: List[str], labels: List[int], 
                                categories: List[str], video_to_segments: Dict[str, List[int]]) -> Tuple:
        np.random.seed(RANDOM_STATE)
        
        indices_by_label_and_category = {}
        for label in [0, 1]:
            for cat in ACTIVITY_CLASSES:
                key = (label, cat)
                indices_by_label_and_category[key] = []
        
        for i, (label, cat) in enumerate(zip(labels, categories)):
            key = (label, cat)
            if key in indices_by_label_and_category:
                indices_by_label_and_category[key].append(i)
        
        selected_indices = []
        samples_per_activity_per_class = MAX_SAMPLES_PER_ACTIVITY // 2
        
        for cat in ACTIVITY_CLASSES:
            normal_indices = indices_by_label_and_category.get((0, cat), [])
            abnormal_indices = indices_by_label_and_category.get((1, cat), [])
            
            if len(normal_indices) == 0 and len(abnormal_indices) == 0:
                continue
            
            np.random.shuffle(normal_indices)
            np.random.shuffle(abnormal_indices)
            
            min_available = min(len(normal_indices), len(abnormal_indices))
            take_per_class = min(min_available, samples_per_activity_per_class)
            
            selected_normal = normal_indices[:take_per_class]
            selected_abnormal = abnormal_indices[:take_per_class]
            
            selected_indices.extend(selected_normal)
            selected_indices.extend(selected_abnormal)
        
        selected_indices = sorted(list(set(selected_indices)))
        
        balanced_paths = [video_paths[i] for i in selected_indices]
        balanced_labels = [labels[i] for i in selected_indices]
        balanced_categories = [categories[i] for i in selected_indices]
        
        balanced_video_to_segments = defaultdict(list)
        old_to_new_idx = {old_idx: new_idx for new_idx, old_idx in enumerate(selected_indices)}
        
        for base_video, segment_list in video_to_segments.items():
            for old_idx in segment_list:
                if old_idx in old_to_new_idx:
                    new_idx = old_to_new_idx[old_idx]
                    balanced_video_to_segments[base_video].append(new_idx)
        
        normal_count = balanced_labels.count(0)
        abnormal_count = balanced_labels.count(1)
        logger.info(f"Created balanced subset: {len(balanced_paths)} segments")
        logger.info(f"Normal: {normal_count}, Abnormal: {abnormal_count}, Balance: {abs(normal_count - abnormal_count)}")
        
        return balanced_paths, balanced_labels, balanced_categories, balanced_video_to_segments
    
    def split_data_video_level(self, video_paths: List[str], labels: List[int], 
                               categories: List[str], video_to_segments: Dict[str, List[int]]) -> Tuple:
        unique_videos = list(video_to_segments.keys())
        video_labels = []
        video_categories = []
        
        for video in unique_videos:
            segment_indices = video_to_segments[video]
            video_label = max([labels[idx] for idx in segment_indices])
            video_cat = categories[segment_indices[0]]
            video_labels.append(video_label)
            video_categories.append(video_cat)
        
        train_videos, test_videos, train_video_labels, test_video_labels, train_video_cats, test_video_cats = train_test_split(
            unique_videos, video_labels, video_categories,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=video_labels
        )
        
        train_indices = []
        test_indices = []
        
        for video in train_videos:
            train_indices.extend(video_to_segments[video])
        
        for video in test_videos:
            test_indices.extend(video_to_segments[video])
        
        train_paths = [video_paths[i] for i in train_indices]
        test_paths = [video_paths[i] for i in test_indices]
        train_labels = [labels[i] for i in train_indices]
        test_labels = [labels[i] for i in test_indices]
        train_cats = [categories[i] for i in train_indices]
        test_cats = [categories[i] for i in test_indices]
        
        if USE_BALANCED_SUBSET:
            train_paths, train_labels, train_cats = self._balance_split(
                train_paths, train_labels, train_cats, "train"
            )
            test_paths, test_labels, test_cats = self._balance_split(
                test_paths, test_labels, test_cats, "test"
            )
            self._plot_train_test_distribution(train_labels, test_labels, train_cats, test_cats)
        
        logger.info(f"Train: {len(train_paths)} segments from {len(train_videos)} videos")
        logger.info(f"Test: {len(test_paths)} segments from {len(test_videos)} videos")
        logger.info(f"Train Normal (0): {train_labels.count(0)}, Abnormal (1): {train_labels.count(1)}")
        logger.info(f"Test Normal (0): {test_labels.count(0)}, Abnormal (1): {test_labels.count(1)}")
        
        return train_paths, test_paths, train_labels, test_labels, train_cats, test_cats
    
    def _plot_train_test_distribution(self, train_labels: List[int], test_labels: List[int],
                                      train_cats: List[str], test_cats: List[str]):
        plt.figure(figsize=(16, 8))
        
        plt.subplot(2, 2, 1)
        train_counts = [train_labels.count(0), train_labels.count(1)]
        plt.bar(['Normal (0)', 'Abnormal (1)'], train_counts, color=['green', 'red'], alpha=0.7)
        plt.ylabel('Count', fontsize=12)
        plt.title('Train Set Class Distribution', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(train_counts):
            plt.text(i, v, str(v), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.subplot(2, 2, 2)
        test_counts = [test_labels.count(0), test_labels.count(1)]
        plt.bar(['Normal (0)', 'Abnormal (1)'], test_counts, color=['green', 'red'], alpha=0.7)
        plt.ylabel('Count', fontsize=12)
        plt.title('Test Set Class Distribution', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(test_counts):
            plt.text(i, v, str(v), ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.subplot(2, 2, 3)
        train_cat_counts = {}
        for cat in train_cats:
            train_cat_counts[cat] = train_cat_counts.get(cat, 0) + 1
        test_cat_counts = {}
        for cat in test_cats:
            test_cat_counts[cat] = test_cat_counts.get(cat, 0) + 1
        
        x = np.arange(len(ACTIVITY_CLASSES))
        width = 0.35
        train_vals = [train_cat_counts.get(cat, 0) for cat in ACTIVITY_CLASSES]
        test_vals = [test_cat_counts.get(cat, 0) for cat in ACTIVITY_CLASSES]
        
        plt.bar(x - width/2, train_vals, width, label='Train', color='blue', alpha=0.7)
        plt.bar(x + width/2, test_vals, width, label='Test', color='orange', alpha=0.7)
        plt.xlabel('Activity', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title('Activity Distribution: Train vs Test', fontsize=14, fontweight='bold')
        plt.xticks(x, ACTIVITY_CLASSES, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.subplot(2, 2, 4)
        train_balance = abs(train_labels.count(0) - train_labels.count(1))
        test_balance = abs(test_labels.count(0) - test_labels.count(1))
        info_text = f'Train Balance: {train_balance}\nTest Balance: {test_balance}\n\nTrain: {len(train_labels)} samples\nTest: {len(test_labels)} samples'
        plt.text(0.5, 0.5, info_text, ha='center', va='center', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        plt.axis('off')
        plt.title('Split Statistics', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / 'train_test_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved train/test distribution plot")
    
    def _balance_split(self, paths: List[str], labels: List[int], 
                      categories: List[str], split_name: str) -> Tuple:
        np.random.seed(RANDOM_STATE + hash(split_name) % 1000)
        
        normal_indices = [i for i, label in enumerate(labels) if label == 0]
        abnormal_indices = [i for i, label in enumerate(labels) if label == 1]
        
        min_size = min(len(normal_indices), len(abnormal_indices))
        
        if min_size == 0:
            logger.warning(f"Cannot balance {split_name} set: one class is empty")
            return paths, labels, categories
        
        np.random.shuffle(normal_indices)
        np.random.shuffle(abnormal_indices)
        
        selected_normal = normal_indices[:min_size]
        selected_abnormal = abnormal_indices[:min_size]
        
        selected_indices = sorted(selected_normal + selected_abnormal)
        
        balanced_paths = [paths[i] for i in selected_indices]
        balanced_labels = [labels[i] for i in selected_indices]
        balanced_cats = [categories[i] for i in selected_indices]
        
        normal_count = balanced_labels.count(0)
        abnormal_count = balanced_labels.count(1)
        logger.info(f"Balanced {split_name} set: {len(balanced_paths)} segments "
                   f"(Normal: {normal_count}, Abnormal: {abnormal_count}, Balance: {abs(normal_count - abnormal_count)})")
        
        return balanced_paths, balanced_labels, balanced_cats
    
    def get_video_info(self, video_path: str) -> Tuple[int, float, int]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0, 0.0, 0
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        
        return frame_count, fps, duration
