from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import cv2
import numpy as np
import io
import pickle
import os
import time

import uvicorn
from pathlib import Path
from ultralytics import YOLO

import sys
sys.path.append(str(Path(__file__).parent.parent))
from src.config import MODELS_DIR, POSE_MODEL, CONF_THRESHOLD, IOU_THRESHOLD, KEYPOINT_PAIRS
from src.utils import get_device, setup_logger

logger = setup_logger(__name__)

app = FastAPI()

app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

class SuspiciousActivityDetector:
    def __init__(self):
        self.device = get_device()
        self.device_str = "mps" if self.device == "mps" else ("cuda" if self.device == "cuda" else "cpu")
        
        pose_model_path = MODELS_DIR / POSE_MODEL
        if not pose_model_path.exists():
            raise FileNotFoundError(f"Pose model not found at {pose_model_path}")
        
        self.pose_model = YOLO(str(pose_model_path))
        
        model_path = MODELS_DIR / "xgboost_model.pkl"
        scaler_path = MODELS_DIR / "scaler.pkl"
        
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Trained model or scaler not found")
        
        with open(model_path, 'rb') as f:
            self.classifier = pickle.load(f)
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        self.keypoint_history = []
        self.max_history = 50
    
    def extract_keypoints_from_frame(self, frame):
        results = self.pose_model.predict(
            frame,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            device=self.device_str,
            verbose=False
        )
        
        if len(results) == 0:
            return None, None
        
        result = results[0]
        
        if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
            return None, None
        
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
            person_keypoints_xyn = keypoints_xyn[0]
            person_keypoints_conf = keypoints_conf[0] if len(keypoints_conf) > 0 else np.zeros(17)
            
            if len(person_keypoints_xyn) >= 17:
                normalized_kp = np.zeros((17, 3))
                for kp_idx in range(min(17, len(person_keypoints_xyn))):
                    normalized_kp[kp_idx, 0] = person_keypoints_xyn[kp_idx][0]
                    normalized_kp[kp_idx, 1] = person_keypoints_xyn[kp_idx][1]
                    normalized_kp[kp_idx, 2] = person_keypoints_conf[kp_idx] if kp_idx < len(person_keypoints_conf) else 0.0
                
                return normalized_kp, bbox
        
        return None, None
    
    def compute_temporal_features(self, keypoint_history):
        if len(keypoint_history) < 3:
            return None
        
        all_raw_features = []
        valid_frames = []
        
        for frame_kp in keypoint_history:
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
            return None
        
        all_raw_features = np.array(all_raw_features)
        valid_frames = np.array(valid_frames)
        
        mean_feature = np.mean(all_raw_features, axis=0)
        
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
        
        return final_feature.reshape(1, -1)
    
    def predict(self, features):
        if features is None or features.shape[1] != 242:
            return None, 0.0
        
        features_scaled = self.scaler.transform(features)
        prediction = self.classifier.predict(features_scaled)[0]
        probability = self.classifier.predict_proba(features_scaled)[0][1]
        
        return prediction, probability

detector = SuspiciousActivityDetector()

video_storage = {}

@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    try:
        if not file.content_type or not file.content_type.startswith('video/'):
            raise HTTPException(status_code=400, detail="File must be a video")
        
        contents = await file.read()
        video_id = f"video_{np.random.randint(10000, 99999)}"
        
        file_ext = Path(file.filename).suffix if file.filename else '.mp4'
        if not file_ext:
            file_ext = '.mp4'
        
        temp_video_path = f"/tmp/temp_{video_id}{file_ext}"
        with open(temp_video_path, "wb") as f:
            f.write(contents)
        
        video_storage[video_id] = temp_video_path
        return {"video_id": video_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading video: {e}")
        raise HTTPException(status_code=500, detail=str(e))

prediction_storage = {}

@app.get("/stream/{video_id}")
async def stream_video(video_id: str):
    if video_id not in video_storage:
        raise HTTPException(status_code=404, detail="Video not found")
    
    temp_video_path = video_storage[video_id]
    
    def generate_frames():
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            return
        
        detector.keypoint_history = []
        prediction_label = "Processing..."
        prediction_prob = 0.0
        frame_counter = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            keypoints, bbox = detector.extract_keypoints_from_frame(frame)
            
            if keypoints is not None:
                detector.keypoint_history.append(keypoints)
                if len(detector.keypoint_history) > detector.max_history:
                    detector.keypoint_history.pop(0)
                
                if len(detector.keypoint_history) >= 3:
                    features = detector.compute_temporal_features(detector.keypoint_history)
                    if features is not None:
                        pred, prob = detector.predict(features)
                        if pred is not None:
                            prediction_label = "SUSPICIOUS" if pred == 1 else "NORMAL"
                            prediction_prob = prob
            
            annotated_frame = frame.copy()
            h, w = frame.shape[:2]
            
            if keypoints is not None:
                kp_coords = keypoints[:, :2]
                kp_conf = keypoints[:, 2]
                
                for i, (start_idx, end_idx) in enumerate(KEYPOINT_PAIRS):
                    if start_idx < len(kp_coords) and end_idx < len(kp_coords):
                        if kp_conf[start_idx] > 0.5 and kp_conf[end_idx] > 0.5:
                            pt1 = (int(kp_coords[start_idx][0] * w), int(kp_coords[start_idx][1] * h))
                            pt2 = (int(kp_coords[end_idx][0] * w), int(kp_coords[end_idx][1] * h))
                            cv2.line(annotated_frame, pt1, pt2, (0, 255, 255), 2)
                
                for i in range(min(17, len(kp_coords))):
                    if kp_conf[i] > 0.5:
                        x = int(kp_coords[i][0] * w)
                        y = int(kp_coords[i][1] * h)
                        cv2.circle(annotated_frame, (x, y), 4, (0, 0, 255), -1)
            
            if bbox is not None:
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                
                if prediction_label == "SUSPICIOUS":
                    color = (0, 0, 255)
                else:
                    color = (0, 255, 0)
                
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                label_text = f"{prediction_label}: {prediction_prob:.2f}"
                label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                label_y = max(y1 - 10, label_size[1] + 10)
                
                cv2.rectangle(annotated_frame, (x1, label_y - label_size[1] - 5), 
                            (x1 + label_size[0] + 10, label_y + 5), color, -1)
                cv2.putText(annotated_frame, label_text, (x1 + 5, label_y),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            frame_counter += 1
            
            prediction_storage[video_id] = {
                'label': prediction_label,
                'prob': float(prediction_prob)
            }
            
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        cap.release()
        

        
        prediction_storage[video_id] = {
            'label': 'COMPLETED',
            'prob': 0.0
        }
        
        time.sleep(3)
        
        try:
            if video_id in video_storage:
                os.remove(video_storage[video_id])
                del video_storage[video_id]
            if video_id in prediction_storage:
                del prediction_storage[video_id]
        except:
            pass
    
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/prediction/{video_id}")
async def get_prediction(video_id: str):
    if video_id in prediction_storage:
        return prediction_storage[video_id]
    return {"label": "Processing...", "prob": 0.0}

@app.get("/")
async def read_root():
    return FileResponse(str(Path(__file__).parent / "static" / "index.html"))


@app.post("/process_video_stream")
async def process_video_stream(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        temp_video_path = f"/tmp/temp_{np.random.randint(10000, 99999)}.mp4"
        with open(temp_video_path, "wb") as f:
            f.write(contents)
        
        def generate_frames():
            cap = cv2.VideoCapture(temp_video_path)
            if not cap.isOpened():
                return
            
            detector.keypoint_history = []
            prediction_label = "Processing..."
            prediction_prob = 0.0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                keypoints, bbox = detector.extract_keypoints_from_frame(frame)
                
                if keypoints is not None:
                    detector.keypoint_history.append(keypoints)
                    if len(detector.keypoint_history) > detector.max_history:
                        detector.keypoint_history.pop(0)
                    
                    if len(detector.keypoint_history) >= 3:
                        features = detector.compute_temporal_features(detector.keypoint_history)
                        if features is not None:
                            pred, prob = detector.predict(features)
                            if pred is not None:
                                prediction_label = "SUSPICIOUS" if pred == 1 else "NORMAL"
                                prediction_prob = prob
                
                annotated_frame = frame.copy()
                
                if bbox is not None:
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    
                    if prediction_label == "SUSPICIOUS":
                        color = (0, 0, 255)
                    else:
                        color = (0, 255, 0)
                    
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    label_text = f"{prediction_label}: {prediction_prob:.2f}"
                    label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    label_y = max(y1 - 10, label_size[1] + 10)
                    
                    cv2.rectangle(annotated_frame, (x1, label_y - label_size[1] - 5), 
                                (x1 + label_size[0] + 10, label_y + 5), color, -1)
                    cv2.putText(annotated_frame, label_text, (x1 + 5, label_y),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                _, buffer = cv2.imencode('.jpg', annotated_frame)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            cap.release()
            import os
            try:
                os.remove(temp_video_path)
            except:
                pass
        
        return StreamingResponse(
            generate_frames(),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )
    
    except Exception as e:
        logger.error(f"Error processing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process_video")
async def process_video(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        temp_video_path = f"/tmp/temp_{np.random.randint(10000, 99999)}.mp4"
        with open(temp_video_path, "wb") as f:
            f.write(contents)
        
        def generate_frames():
            cap = cv2.VideoCapture(temp_video_path)
            if not cap.isOpened():
                raise HTTPException(status_code=400, detail="Could not open video")
            
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            temp_output = f"/tmp/output_{np.random.randint(10000, 99999)}.mp4"
            out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))
            
            detector.keypoint_history = []
            prediction_label = "Processing..."
            prediction_prob = 0.0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                keypoints, bbox = detector.extract_keypoints_from_frame(frame)
                
                if keypoints is not None:
                    detector.keypoint_history.append(keypoints)
                    if len(detector.keypoint_history) > detector.max_history:
                        detector.keypoint_history.pop(0)
                    
                    if len(detector.keypoint_history) >= 3:
                        features = detector.compute_temporal_features(detector.keypoint_history)
                        if features is not None:
                            pred, prob = detector.predict(features)
                            if pred is not None:
                                prediction_label = "SUSPICIOUS" if pred == 1 else "NORMAL"
                                prediction_prob = prob
                
                annotated_frame = frame.copy()
                
                if bbox is not None:
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    
                    if prediction_label == "SUSPICIOUS":
                        color = (0, 0, 255)
                    else:
                        color = (0, 255, 0)
                    
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    label_text = f"{prediction_label}: {prediction_prob:.2f}"
                    label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    label_y = max(y1 - 10, label_size[1] + 10)
                    
                    cv2.rectangle(annotated_frame, (x1, label_y - label_size[1] - 5), 
                                (x1 + label_size[0] + 10, label_y + 5), color, -1)
                    cv2.putText(annotated_frame, label_text, (x1 + 5, label_y),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                out.write(annotated_frame)
            
            cap.release()
            out.release()
            
            with open(temp_output, "rb") as f:
                while True:
                    chunk = f.read(8192)
                    if not chunk:
                        break
                    yield chunk
            
            import os
            try:
                os.remove(temp_video_path)
                os.remove(temp_output)
            except:
                pass
        
        return StreamingResponse(
            generate_frames(),
            media_type="video/mp4",
            headers={"Content-Disposition": "attachment; filename=detected_video.mp4"}
        )
    
    except Exception as e:
        logger.error(f"Error processing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    
    uvicorn.run(app, host="127.0.0.1", port=8000)

