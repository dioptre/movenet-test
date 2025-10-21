"""
YOLO v11 Pose Detection Module
Handles video capture and pose estimation using YOLOv11 on CPU
"""
import cv2
import numpy as np
from ultralytics import YOLO


class PoseDetector:
    """
    Wrapper for YOLO v11 pose detection

    COCO Keypoint format (17 keypoints):
    0: nose
    1: left_eye, 2: right_eye
    3: left_ear, 4: right_ear
    5: left_shoulder, 6: right_shoulder
    7: left_elbow, 8: right_elbow
    9: left_wrist, 10: right_wrist
    11: left_hip, 12: right_hip
    13: left_knee, 14: right_knee
    15: left_ankle, 16: right_ankle
    """

    # Keypoint categories for different interaction strengths
    BODY_KEYPOINTS = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]  # Core body
    ARM_HAND_KEYPOINTS = [7, 8, 9, 10]  # Elbows and wrists

    KEYPOINT_NAMES = [
        'nose',
        'left_eye', 'right_eye',
        'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder',
        'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist',
        'left_hip', 'right_hip',
        'left_knee', 'right_knee',
        'left_ankle', 'right_ankle'
    ]

    def __init__(self, camera_id=0, model_size='n'):
        """
        Initialize pose detector

        Args:
            camera_id: Camera device ID (default 0 for default webcam)
            model_size: YOLO model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (extra large)
                       Nano is fastest for CPU, extra large is most accurate but slowest
        """
        self.camera_id = camera_id
        self.model_size = model_size

        # Initialize YOLO model for pose estimation
        model_name = f'yolo11{model_size}-pose.pt'
        print(f"Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)

        # Force CPU mode
        self.model.to('cpu')
        print("Model loaded on CPU")

        # Initialize video capture
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_id}")

        # Get camera properties
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera initialized: {self.frame_width}x{self.frame_height}")

    def detect_poses(self, confidence_threshold=0.3):
        """
        Detect poses in the current frame

        Args:
            confidence_threshold: Minimum confidence for keypoint detection (0-1)

        Returns:
            dict with:
                - frame: original frame as numpy array
                - poses: list of detected poses, each containing:
                    - keypoints: list of 17 keypoints, each with {x, y, confidence, name, category}
                    - bbox: bounding box [x1, y1, x2, y2]
        """
        ret, frame = self.cap.read()
        if not ret:
            return None

        # Run inference
        results = self.model(frame, verbose=False, device='cpu')

        poses = []
        for result in results:
            if result.keypoints is None:
                continue

            # Process each detected person
            for person_idx in range(len(result.keypoints)):
                keypoints_data = result.keypoints.data[person_idx].cpu().numpy()

                # Extract keypoints
                keypoints = []
                for kp_idx, (x, y, conf) in enumerate(keypoints_data):
                    if conf >= confidence_threshold:
                        category = 'arm_hand' if kp_idx in self.ARM_HAND_KEYPOINTS else 'body'
                        keypoints.append({
                            'x': float(x),
                            'y': float(y),
                            'confidence': float(conf),
                            'name': self.KEYPOINT_NAMES[kp_idx],
                            'index': kp_idx,
                            'category': category
                        })

                # Get bounding box if available
                bbox = None
                if result.boxes is not None and len(result.boxes) > person_idx:
                    box = result.boxes[person_idx].xyxy[0].cpu().numpy()
                    bbox = {
                        'x1': float(box[0]),
                        'y1': float(box[1]),
                        'x2': float(box[2]),
                        'y2': float(box[3])
                    }

                poses.append({
                    'keypoints': keypoints,
                    'bbox': bbox
                })

        return {
            'frame': frame,
            'frame_width': self.frame_width,
            'frame_height': self.frame_height,
            'poses': poses
        }

    def release(self):
        """Release camera resources"""
        if self.cap:
            self.cap.release()
            print("Camera released")
