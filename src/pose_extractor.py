import numpy as np
import cv2
import torch
import pickle
import shutil
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import cpu_count
from threading import Lock
from ultralytics import YOLO
from typing import List, Optional
from pathlib import Path
from src.config import (
    POSE_MODEL, CONF_THRESHOLD, IOU_THRESHOLD, MODELS_DIR, FRAME_BATCH_SIZE, 
    NUM_WORKERS, MAX_FRAMES_PER_VIDEO, MIN_KEYPOINTS_PER_VIDEO, 
    MAX_NO_PERSON_FRAMES, TARGET_KEYPOINTS_PER_VIDEO
)
from src.utils import setup_logger, get_device

logger = setup_logger(__name__)

def _extract_single_video(args):
    video_path, model_path, device_str, frame_skip, max_frames = args
    try:
        model = YOLO(str(model_path))
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        all_keypoints = []
        frame_count = 0
        frames_processed = 0
        no_person_count = 0
        valid_keypoint_count = 0
        
        while frames_processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip != 0:
                frame_count += 1
                continue
            
            results = model.predict(
                frame,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                device=device_str,
                verbose=False
            )
            
            has_person = False
            if len(results) > 0:
                result = results[0]
                
                if result.boxes is not None and len(result.boxes) > 0 and result.keypoints is not None:
                    boxes = result.boxes.xyxy
                    if hasattr(boxes, 'cpu'):
                        boxes = boxes.cpu().numpy()
                    else:
                        boxes = np.array(boxes)
                    
                    keypoints_xyn = result.keypoints.xyn
                    if hasattr(keypoints_xyn, 'cpu'):
                        keypoints_xyn = keypoints_xyn.cpu().numpy()
                    else:
                        keypoints_xyn = np.array(keypoints_xyn)
                    
                    keypoints_conf = result.keypoints.conf
                    if hasattr(keypoints_conf, 'cpu'):
                        keypoints_conf = keypoints_conf.cpu().numpy()
                    else:
                        keypoints_conf = np.array(keypoints_conf)
                    
                    if len(boxes) > 0 and len(keypoints_xyn) > 0:
                        bbox = boxes[0]
                        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                        
                        bbox_width = x2 - x1
                        bbox_height = y2 - y1
                        
                        if bbox_width > 0 and bbox_height > 0:
                            person_keypoints_xyn = keypoints_xyn[0]
                            person_keypoints_conf = keypoints_conf[0] if len(keypoints_conf) > 0 else np.zeros(17)
                            
                            if len(person_keypoints_xyn) >= 17:
                                normalized_kp = np.zeros((17, 3))
                                
                                for kp_idx in range(min(17, len(person_keypoints_xyn))):
                                    kp_x_norm = person_keypoints_xyn[kp_idx][0]
                                    kp_y_norm = person_keypoints_xyn[kp_idx][1]
                                    
                                    normalized_kp[kp_idx, 0] = kp_x_norm
                                    normalized_kp[kp_idx, 1] = kp_y_norm
                                    normalized_kp[kp_idx, 2] = person_keypoints_conf[kp_idx] if kp_idx < len(person_keypoints_conf) else 0.0
                                
                                if np.sum(normalized_kp[:, 2] > 0.5) >= 5:
                                    all_keypoints.append(normalized_kp)
                                    valid_keypoint_count += 1
                                    has_person = True
                                    no_person_count = 0
                                else:
                                    all_keypoints.append(np.zeros((17, 3)))
                            else:
                                all_keypoints.append(np.zeros((17, 3)))
                        else:
                            all_keypoints.append(np.zeros((17, 3)))
                    else:
                        all_keypoints.append(np.zeros((17, 3)))
                elif result.keypoints is not None:
                    keypoints = result.keypoints.data
                    if hasattr(keypoints, 'cpu'):
                        keypoints = keypoints.cpu().numpy()
                    else:
                        keypoints = np.array(keypoints)
                    
                    if len(keypoints) > 0 and keypoints.shape[1] >= 17:
                        person_keypoints = keypoints[0]
                        if person_keypoints.shape[0] >= 17:
                            kp_conf = person_keypoints[:, 2] if person_keypoints.shape[1] > 2 else np.zeros(17)
                            if np.sum(kp_conf > 0.5) >= 5:
                                all_keypoints.append(person_keypoints[:17])
                                valid_keypoint_count += 1
                                has_person = True
                                no_person_count = 0
                            else:
                                all_keypoints.append(np.zeros((17, 3)))
                        else:
                            padded = np.zeros((17, 3))
                            padded[:person_keypoints.shape[0]] = person_keypoints
                            all_keypoints.append(padded)
                            if np.sum(padded[:, 2] > 0.5) >= 5:
                                valid_keypoint_count += 1
                                has_person = True
                                no_person_count = 0
                    else:
                        all_keypoints.append(np.zeros((17, 3)))
                else:
                    all_keypoints.append(np.zeros((17, 3)))
            else:
                all_keypoints.append(np.zeros((17, 3)))
            
            if not has_person:
                no_person_count += 1
            else:
                no_person_count = 0
            
            if valid_keypoint_count >= TARGET_KEYPOINTS_PER_VIDEO:
                break
            
            if no_person_count >= MAX_NO_PERSON_FRAMES and valid_keypoint_count >= MIN_KEYPOINTS_PER_VIDEO:
                break
            
            frame_count += 1
            frames_processed += 1
        
        cap.release()
        
        if valid_keypoint_count < MIN_KEYPOINTS_PER_VIDEO:
            return None
        
        if len(all_keypoints) == 0:
            return None
        
        keypoints_array = np.array(all_keypoints)
        if keypoints_array.shape[1] < 17:
            padded = np.zeros((len(all_keypoints), 17, 3))
            padded[:, :keypoints_array.shape[1], :] = keypoints_array
            keypoints_array = padded
        
        return keypoints_array
    except Exception:
        return None

class PoseExtractor:
    def __init__(self):
        self.device = get_device()
        logger.info(f"Using device: {self.device}")
        pose_model_path = MODELS_DIR / POSE_MODEL
        if pose_model_path.exists():
            self.model_path = pose_model_path
            logger.info(f"Using pose model from {pose_model_path}")
        else:
            self.model = YOLO(POSE_MODEL)
            logger.info(f"Downloaded pose model, copying to {pose_model_path}")
            source_path = Path(POSE_MODEL)
            if source_path.exists():
                shutil.copy2(source_path, pose_model_path)
                logger.info(f"Saved pose model to {pose_model_path}")
            self.model_path = pose_model_path
        
        if self.device == "mps" and not torch.backends.mps.is_available():
            self.device = "cpu"
        
        device_str = "mps" if self.device == "mps" else ("cuda" if self.device == "cuda" else "cpu")
        self.device_str = device_str
        logger.info(f"YOLOv11n pose model ready on {self.device_str}")
        
        if self.device_str in ["cuda", "mps"]:
            self.model = YOLO(str(self.model_path))
            self.model_lock = Lock()
        else:
            self.model = None
            self.model_lock = None
        
    def extract_keypoints_from_video(self, video_path: str, frame_skip: int = 1) -> Optional[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        all_frames = []
        frame_count = 0
        
        while len(all_frames) < MAX_FRAMES_PER_VIDEO:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_skip == 0:
                all_frames.append(frame)
            
            frame_count += 1
        
        cap.release()
        
        if len(all_frames) == 0:
            return None
        
        all_keypoints = []
        valid_keypoint_count = 0
        no_person_count = 0
        
        for i in range(0, len(all_frames), FRAME_BATCH_SIZE):
            batch_frames = all_frames[i:i+FRAME_BATCH_SIZE]
            cropped_batch = []
            crop_offsets = []
            
            if self.model_lock:
                with self.model_lock:
                    results = self.model.predict(
                        batch_frames,
                        conf=CONF_THRESHOLD,
                        iou=IOU_THRESHOLD,
                        device=self.device_str,
                        verbose=False
                    )
            else:
                model = YOLO(str(self.model_path))
                results = model.predict(
                    batch_frames,
                    conf=CONF_THRESHOLD,
                    iou=IOU_THRESHOLD,
                    device=self.device_str,
                    verbose=False
                )
            
            for frame_idx, (frame, result) in enumerate(zip(batch_frames, results)):
                has_person = False
                
                if result.boxes is not None and len(result.boxes) > 0 and result.keypoints is not None:
                    boxes = result.boxes.xyxy
                    if hasattr(boxes, 'cpu'):
                        boxes = boxes.cpu().numpy()
                    else:
                        boxes = np.array(boxes)
                    
                    keypoints_xyn = result.keypoints.xyn
                    if hasattr(keypoints_xyn, 'cpu'):
                        keypoints_xyn = keypoints_xyn.cpu().numpy()
                    else:
                        keypoints_xyn = np.array(keypoints_xyn)
                    
                    keypoints_conf = result.keypoints.conf
                    if hasattr(keypoints_conf, 'cpu'):
                        keypoints_conf = keypoints_conf.cpu().numpy()
                    else:
                        keypoints_conf = np.array(keypoints_conf)
                    
                    if len(boxes) > 0 and len(keypoints_xyn) > 0:
                        bbox = boxes[0]
                        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                        
                        bbox_width = x2 - x1
                        bbox_height = y2 - y1
                        
                        if bbox_width > 0 and bbox_height > 0:
                            person_keypoints_xyn = keypoints_xyn[0]
                            person_keypoints_conf = keypoints_conf[0] if len(keypoints_conf) > 0 else np.zeros(17)
                            
                            if len(person_keypoints_xyn) >= 17:
                                normalized_kp = np.zeros((17, 3))
                                
                                for kp_idx in range(min(17, len(person_keypoints_xyn))):
                                    kp_x_norm = person_keypoints_xyn[kp_idx][0]
                                    kp_y_norm = person_keypoints_xyn[kp_idx][1]
                                    
                                    normalized_kp[kp_idx, 0] = kp_x_norm
                                    normalized_kp[kp_idx, 1] = kp_y_norm
                                    normalized_kp[kp_idx, 2] = person_keypoints_conf[kp_idx] if kp_idx < len(person_keypoints_conf) else 0.0
                                
                                if np.sum(normalized_kp[:, 2] > 0.5) >= 5:
                                    all_keypoints.append(normalized_kp)
                                    valid_keypoint_count += 1
                                    has_person = True
                                    no_person_count = 0
                                else:
                                    all_keypoints.append(np.zeros((17, 3)))
                            else:
                                all_keypoints.append(np.zeros((17, 3)))
                        else:
                            all_keypoints.append(np.zeros((17, 3)))
                    else:
                        all_keypoints.append(np.zeros((17, 3)))
                elif result.keypoints is not None:
                    keypoints = result.keypoints.data
                    if hasattr(keypoints, 'cpu'):
                        keypoints = keypoints.cpu().numpy()
                    else:
                        keypoints = np.array(keypoints)
                    
                    if len(keypoints) > 0 and keypoints.shape[1] >= 17:
                        person_keypoints = keypoints[0]
                        if person_keypoints.shape[0] >= 17:
                            kp_conf = person_keypoints[:, 2] if person_keypoints.shape[1] > 2 else np.zeros(17)
                            if np.sum(kp_conf > 0.5) >= 5:
                                all_keypoints.append(person_keypoints[:17])
                                valid_keypoint_count += 1
                                has_person = True
                                no_person_count = 0
                            else:
                                all_keypoints.append(np.zeros((17, 3)))
                        else:
                            padded = np.zeros((17, 3))
                            padded[:person_keypoints.shape[0]] = person_keypoints
                            all_keypoints.append(padded)
                            if np.sum(padded[:, 2] > 0.5) >= 5:
                                valid_keypoint_count += 1
                                has_person = True
                                no_person_count = 0
                    else:
                        all_keypoints.append(np.zeros((17, 3)))
                else:
                    all_keypoints.append(np.zeros((17, 3)))
                
                if not has_person:
                    no_person_count += 1
                else:
                    no_person_count = 0
                
                if valid_keypoint_count >= TARGET_KEYPOINTS_PER_VIDEO:
                    break
            
            if valid_keypoint_count >= TARGET_KEYPOINTS_PER_VIDEO:
                break
            
            if no_person_count >= MAX_NO_PERSON_FRAMES and valid_keypoint_count >= MIN_KEYPOINTS_PER_VIDEO:
                break
        
        if valid_keypoint_count < MIN_KEYPOINTS_PER_VIDEO:
            return None
        
        if len(all_keypoints) == 0:
            return None
        
        keypoints_array = np.array(all_keypoints)
        if keypoints_array.shape[1] < 17:
            padded = np.zeros((len(all_keypoints), 17, 3))
            padded[:, :keypoints_array.shape[1], :] = keypoints_array
            keypoints_array = padded
        
        return keypoints_array
    
    def extract_keypoints_batch(self, video_paths: List[str], frame_skip: int = 1, 
                                cache_file: Optional[Path] = None) -> List[Optional[np.ndarray]]:
        all_keypoints = []
        total = len(video_paths)
        
        if cache_file and cache_file.exists():
            logger.info(f"Loading cached keypoints from {cache_file}")
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        
        if self.device == "cpu":
            num_workers = min(NUM_WORKERS, cpu_count(), total)
            logger.info(f"Using {num_workers} workers for parallel processing")
            
            args_list = [(vp, self.model_path, self.device_str, frame_skip, MAX_FRAMES_PER_VIDEO) 
                         for vp in video_paths]
            
            all_keypoints = []
            valid_count = 0
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                pbar = tqdm(total=total, desc="Extracting keypoints", unit="video")
                
                future_to_idx = {executor.submit(_extract_single_video, args): i 
                                for i, args in enumerate(args_list)}
                
                results = [None] * total
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        result = future.result()
                        results[idx] = result
                        if result is not None:
                            valid_count += 1
                    except Exception as e:
                        results[idx] = None
                    
                    pbar.update(1)
                    pbar.set_postfix({
                        'processed': pbar.n,
                        'total': total,
                        'valid': valid_count,
                        'speed': f"{(pbar.n)/(pbar.format_dict.get('elapsed', 1)+1e-6):.2f}vid/s"
                    })
                    
                    if pbar.n % 100 == 0 and cache_file:
                        all_keypoints = results[:pbar.n]
                        with open(cache_file, 'wb') as f:
                            pickle.dump(all_keypoints, f)
                        pbar.write(f"Saved progress: {pbar.n}/{total} videos")
                
                all_keypoints = results
                pbar.close()
        else:
            logger.info(f"Using sequential processing on {self.device}")
            all_keypoints = []
            valid_count = 0
            
            pbar = tqdm(enumerate(video_paths), total=total, desc=f"Extracting keypoints ({self.device})", unit="video")
            for i, video_path in pbar:
                keypoints = self.extract_keypoints_from_video(video_path, frame_skip)
                all_keypoints.append(keypoints)
                
                if keypoints is not None:
                    valid_count += 1
                
                pbar.set_postfix({
                    'processed': i + 1,
                    'total': total,
                    'valid': valid_count,
                    'speed': f"{(i+1)/(pbar.format_dict.get('elapsed', 1)+1e-6):.2f}vid/s"
                })
                
                if (i + 1) % 100 == 0 and cache_file:
                    with open(cache_file, 'wb') as f:
                        pickle.dump(all_keypoints, f)
                    pbar.write(f"Saved progress: {i+1}/{total} videos")
            
            pbar.close()
        
        if cache_file:
            with open(cache_file, 'wb') as f:
                pickle.dump(all_keypoints, f)
            logger.info(f"Saved all keypoints to {cache_file}")
        
        logger.info(f"Extracted keypoints from {sum(1 for kp in all_keypoints if kp is not None)}/{total} videos")
        return all_keypoints
