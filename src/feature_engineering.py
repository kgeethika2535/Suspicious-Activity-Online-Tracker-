import numpy as np
import pickle
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import cpu_count
from typing import List, Optional, Tuple
from pathlib import Path
from src.config import TEMPORAL_WINDOW, STRIDE, NUM_WORKERS, ACTIVITY_CLASSES
from src.utils import setup_logger

logger = setup_logger(__name__)

def _process_single_video_worker(args):
    keypoints, label = args
    if keypoints is None or len(keypoints) == 0:
        return None, None
    
    try:
        all_raw_features = []
        valid_frames = []
        
        for frame_kp in keypoints:
            kp_coords = frame_kp[:, :2]
            kp_conf = frame_kp[:, 2]
            
            valid_kp = kp_conf > 0.5
            if np.sum(valid_kp) < 5:
                continue
            
            raw_features = []
            for kp_idx in range(17):
                if kp_idx < len(kp_coords):
                    raw_features.append(kp_coords[kp_idx][0])
                    raw_features.append(kp_coords[kp_idx][1])
                else:
                    raw_features.append(0.0)
                    raw_features.append(0.0)
            
            if len(raw_features) == 34:
                all_raw_features.append(raw_features)
                valid_frames.append(kp_coords)
        
        if len(all_raw_features) < 3:
            return None, None
        
        all_raw_features = np.array(all_raw_features)
        valid_frames = np.array(valid_frames)
        
        mean_feature = np.mean(all_raw_features, axis=0)
        
        velocity_features = []
        acceleration_features = []
        
        if len(all_raw_features) >= 2:
            velocities = np.diff(all_raw_features, axis=0)
            mean_velocity = np.mean(velocities, axis=0)
            std_velocity = np.std(velocities, axis=0)
            max_velocity = np.max(np.abs(velocities), axis=0)
            velocity_features = np.concatenate([mean_velocity, std_velocity, max_velocity])
        else:
            velocity_features = np.zeros(34 * 3)
        
        if len(all_raw_features) >= 3:
            accelerations = np.diff(velocities, axis=0)
            mean_acceleration = np.mean(accelerations, axis=0)
            std_acceleration = np.std(accelerations, axis=0)
            max_acceleration = np.max(np.abs(accelerations), axis=0)
            acceleration_features = np.concatenate([mean_acceleration, std_acceleration, max_acceleration])
        else:
            acceleration_features = np.zeros(34 * 3)
        
        trajectory_features = []
        if len(valid_frames) >= 2:
            center_of_mass = np.mean(valid_frames, axis=1)
            com_velocity = np.diff(center_of_mass, axis=0)
            com_speed = np.linalg.norm(com_velocity, axis=1)
            trajectory_features = [
                np.mean(com_speed) if len(com_speed) > 0 else 0.0,
                np.std(com_speed) if len(com_speed) > 0 else 0.0,
                np.max(com_speed) if len(com_speed) > 0 else 0.0,
                np.min(com_speed) if len(com_speed) > 0 else 0.0
            ]
        else:
            trajectory_features = [0.0, 0.0, 0.0, 0.0]
        
        final_feature = np.concatenate([
            mean_feature,
            velocity_features,
            acceleration_features,
            trajectory_features
        ])
        
        if len(final_feature.shape) == 1:
            final_feature = final_feature.reshape(1, -1)
        
        return final_feature, [label]
    except Exception as e:
        return None, None

class FeatureEngineer:
    def __init__(self):
        self.temporal_window = TEMPORAL_WINDOW
        self.stride = STRIDE
        
    def calculate_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        v1 = p1 - p2
        v2 = p3 - p2
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-8 or norm2 < 1e-8:
            return 0.0
        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        return np.degrees(angle)
    
    def calculate_joint_angle(self, kp1: np.ndarray, kp2: np.ndarray, kp3: np.ndarray) -> float:
        if len(kp1) < 2 or len(kp2) < 2 or len(kp3) < 2:
            return 0.0
        return self.calculate_angle(kp1[:2], kp2[:2], kp3[:2])
    
    def calculate_distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        return np.linalg.norm(p1 - p2)
    
    def extract_spatial_features(self, keypoints: np.ndarray) -> np.ndarray:
        if keypoints is None or len(keypoints) == 0:
            return np.zeros((1, 200))
        
        features = []
        
        for frame_kp in keypoints:
            frame_features = []
            
            kp_coords = frame_kp[:, :2]
            kp_conf = frame_kp[:, 2]
            
            valid_kp = kp_conf > 0.5
            if np.sum(valid_kp) < 5:
                frame_features.extend([0.0] * 200)
                features.append(frame_features)
                continue
            
            joint_angles = []
            
            if valid_kp[5] and valid_kp[7] and valid_kp[9]:
                elbow_angle_l = self.calculate_joint_angle(kp_coords[5], kp_coords[7], kp_coords[9])
                joint_angles.append(elbow_angle_l)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[6] and valid_kp[8] and valid_kp[10]:
                elbow_angle_r = self.calculate_joint_angle(kp_coords[6], kp_coords[8], kp_coords[10])
                joint_angles.append(elbow_angle_r)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[11] and valid_kp[13] and valid_kp[15]:
                knee_angle_l = self.calculate_joint_angle(kp_coords[11], kp_coords[13], kp_coords[15])
                joint_angles.append(knee_angle_l)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[12] and valid_kp[14] and valid_kp[16]:
                knee_angle_r = self.calculate_joint_angle(kp_coords[12], kp_coords[14], kp_coords[16])
                joint_angles.append(knee_angle_r)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[5] and valid_kp[6] and valid_kp[11]:
                shoulder_angle_l = self.calculate_joint_angle(kp_coords[5], kp_coords[6], kp_coords[11])
                joint_angles.append(shoulder_angle_l)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[5] and valid_kp[6] and valid_kp[12]:
                shoulder_angle_r = self.calculate_joint_angle(kp_coords[5], kp_coords[6], kp_coords[12])
                joint_angles.append(shoulder_angle_r)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[11] and valid_kp[12] and valid_kp[5]:
                hip_angle = self.calculate_joint_angle(kp_coords[11], kp_coords[12], kp_coords[5])
                joint_angles.append(hip_angle)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[0] and valid_kp[5] and valid_kp[6]:
                head_angle = self.calculate_joint_angle(kp_coords[0], kp_coords[5], kp_coords[6])
                joint_angles.append(head_angle)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[5] and valid_kp[11] and valid_kp[12]:
                torso_angle = self.calculate_joint_angle(kp_coords[5], kp_coords[11], kp_coords[12])
                joint_angles.append(torso_angle)
            else:
                joint_angles.append(0.0)
            
            if valid_kp[9] and valid_kp[10]:
                hand_distance = self.calculate_distance(kp_coords[9], kp_coords[10])
                joint_angles.append(hand_distance)
            else:
                joint_angles.append(0.0)
            
            limb_distances = []
            for i in range(len(kp_coords)):
                for j in range(i+1, len(kp_coords)):
                    if valid_kp[i] and valid_kp[j]:
                        dist = self.calculate_distance(kp_coords[i], kp_coords[j])
                        limb_distances.append(dist)
                    else:
                        limb_distances.append(0.0)
                    if len(limb_distances) >= 50:
                        break
                if len(limb_distances) >= 50:
                    break
            
            while len(limb_distances) < 50:
                limb_distances.append(0.0)
            
            body_proportions = []
            if valid_kp[5] and valid_kp[6]:
                shoulder_width = self.calculate_distance(kp_coords[5], kp_coords[6])
                body_proportions.append(shoulder_width)
            else:
                body_proportions.append(0.0)
            
            if valid_kp[11] and valid_kp[12]:
                hip_width = self.calculate_distance(kp_coords[11], kp_coords[12])
                body_proportions.append(hip_width)
            else:
                body_proportions.append(0.0)
            
            if valid_kp[5] and valid_kp[6] and valid_kp[11] and valid_kp[12]:
                shoulder_width = self.calculate_distance(kp_coords[5], kp_coords[6])
                hip_width = self.calculate_distance(kp_coords[11], kp_coords[12])
                if shoulder_width > 0:
                    body_proportions.append(hip_width / shoulder_width)
                else:
                    body_proportions.append(0.0)
            else:
                body_proportions.append(0.0)
            
            if valid_kp[11] and valid_kp[12] and valid_kp[13] and valid_kp[14]:
                torso_height = (self.calculate_distance(kp_coords[11], kp_coords[13]) +
                              self.calculate_distance(kp_coords[12], kp_coords[14])) / 2
                body_proportions.append(torso_height)
                if valid_kp[5] and valid_kp[6]:
                    shoulder_width = self.calculate_distance(kp_coords[5], kp_coords[6])
                    if shoulder_width > 0:
                        body_proportions.append(torso_height / shoulder_width)
                    else:
                        body_proportions.append(0.0)
                else:
                    body_proportions.append(0.0)
            else:
                body_proportions.append(0.0)
                body_proportions.append(0.0)
            
            if valid_kp[13] and valid_kp[14] and valid_kp[15] and valid_kp[16]:
                leg_length_l = self.calculate_distance(kp_coords[13], kp_coords[15])
                leg_length_r = self.calculate_distance(kp_coords[14], kp_coords[16])
                body_proportions.append(leg_length_l)
                body_proportions.append(leg_length_r)
                body_proportions.append((leg_length_l + leg_length_r) / 2)
            else:
                body_proportions.append(0.0)
                body_proportions.append(0.0)
                body_proportions.append(0.0)
            
            if valid_kp[5] and valid_kp[7] and valid_kp[9]:
                arm_length_l = (self.calculate_distance(kp_coords[5], kp_coords[7]) +
                              self.calculate_distance(kp_coords[7], kp_coords[9]))
                body_proportions.append(arm_length_l)
            else:
                body_proportions.append(0.0)
            
            if valid_kp[6] and valid_kp[8] and valid_kp[10]:
                arm_length_r = (self.calculate_distance(kp_coords[6], kp_coords[8]) +
                              self.calculate_distance(kp_coords[8], kp_coords[10]))
                body_proportions.append(arm_length_r)
            else:
                body_proportions.append(0.0)
            
            if valid_kp[0] and valid_kp[5] and valid_kp[6]:
                head_to_shoulder = (self.calculate_distance(kp_coords[0], kp_coords[5]) +
                                  self.calculate_distance(kp_coords[0], kp_coords[6])) / 2
                body_proportions.append(head_to_shoulder)
            else:
                body_proportions.append(0.0)
            
            while len(body_proportions) < 20:
                body_proportions.append(0.0)
            
            center_of_mass = np.mean(kp_coords[valid_kp], axis=0) if np.any(valid_kp) else np.array([0.0, 0.0])
            com_features = [center_of_mass[0], center_of_mass[1]]
            
            frame_features.extend(joint_angles[:10])
            frame_features.extend(limb_distances[:50])
            frame_features.extend(body_proportions[:20])
            frame_features.extend(com_features)
            
            normalized_coords = kp_coords.copy()
            if np.any(valid_kp):
                valid_coords = kp_coords[valid_kp]
                if len(valid_coords) > 0:
                    mean_coord = np.mean(valid_coords, axis=0)
                    std_coord = np.std(valid_coords, axis=0) + 1e-8
                    normalized_coords = (kp_coords - mean_coord) / std_coord
            
            frame_features.extend(normalized_coords.flatten()[:100])
            frame_features.extend(kp_conf[:17])
            
            if valid_kp[5] and valid_kp[6] and valid_kp[11] and valid_kp[12]:
                shoulder_center = (kp_coords[5] + kp_coords[6]) / 2
                hip_center = (kp_coords[11] + kp_coords[12]) / 2
                torso_vector = hip_center - shoulder_center
                torso_angle = np.arctan2(torso_vector[1], torso_vector[0])
                frame_features.append(np.degrees(torso_angle))
            else:
                frame_features.append(0.0)
            
            if valid_kp[9] and valid_kp[10]:
                arm_span = self.calculate_distance(kp_coords[9], kp_coords[10])
                frame_features.append(arm_span)
            else:
                frame_features.append(0.0)
            
            while len(frame_features) < 200:
                frame_features.append(0.0)
            
            features.append(frame_features[:200])
        
        if len(features) == 0:
            return np.zeros((1, 200))
        
        result = np.array(features)
        if len(result.shape) == 1:
            result = result.reshape(1, -1)
        return result
    
    def extract_temporal_features(self, keypoints: np.ndarray) -> np.ndarray:
        if keypoints is None or len(keypoints) < 2:
            return np.zeros(450)
        
        kp_coords = keypoints[:, :, :2]
        
        velocities = []
        accelerations = []
        jerk = []
        
        for i in range(1, len(kp_coords)):
            vel = kp_coords[i] - kp_coords[i-1]
            velocities.append(vel.flatten())
            
            if i > 1:
                prev_vel = velocities[i-2] if len(velocities) > 1 else np.zeros_like(vel.flatten())
                acc = velocities[i-1] - prev_vel
                accelerations.append(acc)
                
                if i > 2 and len(accelerations) > 1:
                    jerk_val = accelerations[-1] - accelerations[-2]
                    jerk.append(jerk_val)
        
        if len(velocities) == 0:
            velocities = [np.zeros(34)]
        if len(accelerations) == 0:
            accelerations = [np.zeros(34)]
        if len(jerk) == 0:
            jerk = [np.zeros(34)]
        
        vel_array = np.array(velocities)
        acc_array = np.array(accelerations)
        jerk_array = np.array(jerk) if len(jerk) > 0 else np.zeros((1, 34))
        
        vel_mean = np.mean(vel_array, axis=0) if len(vel_array) > 0 else np.zeros(34)
        vel_std = np.std(vel_array, axis=0) if len(vel_array) > 0 else np.zeros(34)
        vel_max = np.max(vel_array, axis=0) if len(vel_array) > 0 else np.zeros(34)
        vel_min = np.min(vel_array, axis=0) if len(vel_array) > 0 else np.zeros(34)
        vel_median = np.median(vel_array, axis=0) if len(vel_array) > 0 else np.zeros(34)
        
        acc_mean = np.mean(acc_array, axis=0) if len(acc_array) > 0 else np.zeros(34)
        acc_std = np.std(acc_array, axis=0) if len(acc_array) > 0 else np.zeros(34)
        acc_max = np.max(acc_array, axis=0) if len(acc_array) > 0 else np.zeros(34)
        acc_min = np.min(acc_array, axis=0) if len(acc_array) > 0 else np.zeros(34)
        
        jerk_mean = np.mean(jerk_array, axis=0) if len(jerk_array) > 0 else np.zeros(34)
        jerk_std = np.std(jerk_array, axis=0) if len(jerk_array) > 0 else np.zeros(34)
        
        movement_magnitude = np.linalg.norm(vel_array, axis=1) if len(vel_array) > 0 else np.zeros(1)
        movement_mean = np.mean(movement_magnitude) if len(movement_magnitude) > 0 else 0.0
        movement_std = np.std(movement_magnitude) if len(movement_magnitude) > 0 else 0.0
        movement_max = np.max(movement_magnitude) if len(movement_magnitude) > 0 else 0.0
        movement_min = np.min(movement_magnitude) if len(movement_magnitude) > 0 else 0.0
        movement_median = np.median(movement_magnitude) if len(movement_magnitude) > 0 else 0.0
        
        vel_25th = np.percentile(vel_array, 25, axis=0) if len(vel_array) > 0 else np.zeros(34)
        vel_75th = np.percentile(vel_array, 75, axis=0) if len(vel_array) > 0 else np.zeros(34)
        acc_25th = np.percentile(acc_array, 25, axis=0) if len(acc_array) > 0 else np.zeros(34)
        acc_75th = np.percentile(acc_array, 75, axis=0) if len(acc_array) > 0 else np.zeros(34)
        
        vel_range = vel_max - vel_min
        acc_range = acc_max - acc_min
        
        vel_cv = np.divide(vel_std, vel_mean + 1e-8, out=np.zeros_like(vel_std), where=(vel_mean + 1e-8) != 0)
        acc_cv = np.divide(acc_std, acc_mean + 1e-8, out=np.zeros_like(acc_std), where=(acc_mean + 1e-8) != 0)
        
        trajectory_length = np.sum(movement_magnitude) if len(movement_magnitude) > 0 else 0.0
        trajectory_complexity = np.sum(np.abs(np.diff(movement_magnitude))) if len(movement_magnitude) > 1 else 0.0
        
        if len(kp_coords) > 2:
            center_trajectory = np.mean(kp_coords, axis=1)
            center_vel = np.diff(center_trajectory, axis=0)
            center_vel_mag = np.linalg.norm(center_vel, axis=1) if len(center_vel) > 0 else np.zeros(1)
            center_vel_mean = np.mean(center_vel_mag) if len(center_vel_mag) > 0 else 0.0
            center_vel_std = np.std(center_vel_mag) if len(center_vel_mag) > 0 else 0.0
        else:
            center_vel_mean = 0.0
            center_vel_std = 0.0
        
        if len(movement_magnitude) > 4:
            try:
                fft_vals = np.fft.fft(movement_magnitude)
                fft_magnitude = np.abs(fft_vals[:len(fft_vals)//2])
                fft_mean = np.mean(fft_magnitude) if len(fft_magnitude) > 0 else 0.0
                fft_max = np.max(fft_magnitude) if len(fft_magnitude) > 0 else 0.0
                fft_std = np.std(fft_magnitude) if len(fft_magnitude) > 0 else 0.0
                dominant_freq_idx = np.argmax(fft_magnitude) if len(fft_magnitude) > 0 else 0
                dominant_freq = float(dominant_freq_idx) / len(movement_magnitude) if len(movement_magnitude) > 0 else 0.0
            except:
                fft_mean = 0.0
                fft_max = 0.0
                fft_std = 0.0
                dominant_freq = 0.0
        else:
            fft_mean = 0.0
            fft_max = 0.0
            fft_std = 0.0
            dominant_freq = 0.0
        
        if len(movement_magnitude) > 10:
            try:
                autocorr = np.correlate(movement_magnitude, movement_magnitude, mode='full')
                autocorr = autocorr[len(autocorr)//2:]
                autocorr = autocorr / (autocorr[0] + 1e-8)
                autocorr_mean = np.mean(autocorr[1:min(10, len(autocorr))]) if len(autocorr) > 1 else 0.0
                autocorr_max = np.max(autocorr[1:min(10, len(autocorr))]) if len(autocorr) > 1 else 0.0
            except:
                autocorr_mean = 0.0
                autocorr_max = 0.0
        else:
            autocorr_mean = 0.0
            autocorr_max = 0.0
        
        temporal_features = np.concatenate([
            vel_mean[:34], vel_std[:34], vel_max[:34], vel_min[:34], vel_median[:34],
            vel_25th[:34], vel_75th[:34], vel_range[:34], vel_cv[:34],
            acc_mean[:34], acc_std[:34], acc_max[:34], acc_min[:34],
            acc_25th[:34], acc_75th[:34], acc_range[:34], acc_cv[:34],
            jerk_mean[:34], jerk_std[:34],
            [movement_mean, movement_std, movement_max, movement_min, movement_median,
             trajectory_length, trajectory_complexity, center_vel_mean, center_vel_std,
             fft_mean, fft_max, fft_std, dominant_freq, autocorr_mean, autocorr_max]
        ])
        
        if len(temporal_features) < 450:
            temporal_features = np.pad(temporal_features, (0, 450 - len(temporal_features)))
        elif len(temporal_features) > 450:
            temporal_features = temporal_features[:450]
        
        return temporal_features
    
    def create_temporal_windows(self, keypoints: np.ndarray, labels: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        if keypoints is None or len(keypoints) == 0:
            return np.array([]), np.array([])
        
        window_features = []
        window_labels = []
        
        if len(keypoints) < self.temporal_window:
            spatial_feat = self.extract_spatial_features(keypoints)
            temporal_feat = self.extract_temporal_features(keypoints)
            
            if len(spatial_feat.shape) == 2:
                spatial_mean = np.mean(spatial_feat, axis=0)
            else:
                spatial_mean = spatial_feat.flatten()
            
            if len(spatial_mean) < 200:
                spatial_mean = np.pad(spatial_mean, (0, 200 - len(spatial_mean)))
            elif len(spatial_mean) > 200:
                spatial_mean = spatial_mean[:200]
            
            if len(temporal_feat) < 450:
                temporal_feat = np.pad(temporal_feat, (0, 450 - len(temporal_feat)))
            elif len(temporal_feat) > 450:
                temporal_feat = temporal_feat[:450]
            
            combined_feat = np.concatenate([spatial_mean, temporal_feat])
            if len(combined_feat) != 650:
                if len(combined_feat) < 650:
                    combined_feat = np.pad(combined_feat, (0, 650 - len(combined_feat)))
                else:
                    combined_feat = combined_feat[:650]
            window_features.append(combined_feat)
            window_labels.append(labels[0] if len(labels) > 0 else 0)
        else:
            for i in range(0, len(keypoints) - self.temporal_window + 1, self.stride):
                window_kp = keypoints[i:i+self.temporal_window]
                
                spatial_feat = self.extract_spatial_features(window_kp)
                temporal_feat = self.extract_temporal_features(window_kp)
                
                if len(spatial_feat.shape) == 2:
                    spatial_mean = np.mean(spatial_feat, axis=0)
                else:
                    spatial_mean = spatial_feat.flatten()
                
                if len(spatial_mean) < 200:
                    spatial_mean = np.pad(spatial_mean, (0, 200 - len(spatial_mean)))
                elif len(spatial_mean) > 200:
                    spatial_mean = spatial_mean[:200]
                
                if len(temporal_feat) < 450:
                    temporal_feat = np.pad(temporal_feat, (0, 450 - len(temporal_feat)))
                elif len(temporal_feat) > 450:
                    temporal_feat = temporal_feat[:450]
                
                combined_feat = np.concatenate([spatial_mean, temporal_feat])
                if len(combined_feat) != 650:
                    if len(combined_feat) < 650:
                        combined_feat = np.pad(combined_feat, (0, 650 - len(combined_feat)))
                    else:
                        combined_feat = combined_feat[:650]
                window_features.append(combined_feat)
                
                window_label = labels[i] if i < len(labels) else labels[0] if len(labels) > 0 else 0
                window_labels.append(window_label)
        
        if len(window_features) == 0:
            return np.array([]), np.array([])
        
        return np.array(window_features), np.array(window_labels)
    
    def process_all_videos(self, all_keypoints: List[Optional[np.ndarray]], 
                          all_labels: List[int], 
                          batch_size: int = 100,
                          cache_file_x: Optional[Path] = None,
                          cache_file_y: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
        EXPECTED_FEATURE_DIM = 34 + (34 * 3) + (34 * 3) + 4
        
        if cache_file_x and cache_file_x.exists() and cache_file_y and cache_file_y.exists():
            logger.info(f"Loading cached features from {cache_file_x}")
            with open(cache_file_x, 'rb') as f:
                X = pickle.load(f)
            with open(cache_file_y, 'rb') as f:
                y = pickle.load(f)
            logger.info(f"Loaded {len(X)} feature vectors with {X.shape[1]} features")
            
            if X.shape[1] != EXPECTED_FEATURE_DIM:
                logger.warning(f"Feature dimensions mismatch! Expected {EXPECTED_FEATURE_DIM}, got {X.shape[1]}")
                logger.info("Regenerating features with updated feature engineering...")
                if cache_file_x.exists():
                    cache_file_x.unlink()
                if cache_file_y.exists():
                    cache_file_y.unlink()
            else:
                return X, y
        
        num_workers = min(NUM_WORKERS, cpu_count(), len(all_keypoints))
        logger.info(f"Using {num_workers} workers for parallel feature engineering")
        
        args_list = [(kp, label) 
                     for kp, label in zip(all_keypoints, all_labels)]
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            pbar = tqdm(total=len(args_list), desc="Engineering features", unit="video")
            
            future_to_idx = {executor.submit(_process_single_video_worker, args): i 
                            for i, args in enumerate(args_list)}
            
            results = [None] * len(args_list)
            error_count = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()
                    results[idx] = result
                except Exception as e:
                    error_count += 1
                    results[idx] = (None, None)
                    if error_count <= 5:
                        logger.warning(f"Error processing video {idx}: {e}")
                
                pbar.update(1)
                valid_count = sum(1 for r in results if r is not None and r[0] is not None and len(r[0]) > 0)
                pbar.set_postfix({
                    'processed': pbar.n,
                    'total': len(args_list),
                    'valid': valid_count,
                    'speed': f"{(pbar.n)/(pbar.format_dict.get('elapsed', 1)+1e-6):.2f}vid/s"
                })
            
            pbar.close()
        
        all_features = []
        all_labels = []
        
        for result in results:
            if result is not None and result[0] is not None and result[1] is not None and len(result[0]) > 0:
                all_features.append(result[0])
                all_labels.extend(result[1])
        
        if len(all_features) == 0:
            logger.error(f"No features extracted from {len(args_list)} videos!")
            logger.error(f"Error count: {error_count}")
            return np.array([]), np.array([])
        
        X = np.vstack(all_features)
        y = np.array(all_labels)
        
        if cache_file_x and cache_file_y:
            with open(cache_file_x, 'wb') as f:
                pickle.dump(X, f)
            with open(cache_file_y, 'wb') as f:
                pickle.dump(y, f)
            logger.info(f"Saved all features to {cache_file_x}")
        
        logger.info(f"Extracted {len(X)} feature vectors with {X.shape[1]} features")
        
        return X, y
