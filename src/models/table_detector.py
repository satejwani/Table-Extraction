from pathlib import Path
from typing import Optional, Union
import numpy as np
from ultralytics import YOLO


class TableDetector:
    """
    A class for detecting tables in document images using YOLO models.
    
    Attributes:
        model_path (Path): Path to the YOLO model weights
        confidence (float): Confidence threshold for detection
        iou_threshold (float): IoU threshold for NMS
    """
    
    def __init__(
        self,
        confidence: float = 0.25,  # REDUCED from 0.50 to detect more tables
        iou_threshold: float = 0.45
    ) -> None:
        """
        Initialize the TableDetector with model and parameters.
        
        Args:
            model_path: Path to the YOLO model weights
            confidence: Confidence threshold for detection
            iou_threshold: IoU threshold for NMS
        """
        # self.model_path = 'src/models/table-detection-and-extraction.pt'
        self.model_path = 'src/models/best.pt'   # Added
        self.model = YOLO(str(self.model_path))
        self.min_conf = confidence
        self.iou = iou_threshold

    def detect(self, image_path: Union[str, Path], return_all: bool = True, expand_boxes: bool = True, expand_pixels: int = 10) -> Optional[np.ndarray]:
        """
        Detect tables in the given image.
        
        Args:
            image_path: Path to the input image
            return_all: If True, return all detected tables. If False, return only the largest.
            expand_boxes: If True, expand detected boxes by expand_pixels
            expand_pixels: Number of pixels to expand boxes on each side
            
        Returns:
            Array of bounding box coordinates or None if no tables detected
        """
        results = self.model.predict(str(image_path), verbose=False, iou=self.iou, conf=self.min_conf)
        if results and len(results[0].boxes) > 0:
            print(f'Detected {len(results[0].boxes)} table(s)')
            boxes = results[0].boxes.xyxy.numpy()
            
            # Expand boxes if requested
            if expand_boxes:
                boxes = self._expand_boxes(boxes, expand_pixels, image_path)
            
            cord = self.merge_boxes(boxes)
            print(f'After merging: {len(cord)} table(s)')
            
            if len(cord) == 0:
                return []
            
            # Sort by area (largest first)
            sorted_cords = sorted(cord, key=lambda x: (x[2]-x[0]) * (x[3]-x[1]), reverse=True)
            
            if return_all:
                return sorted_cords
            else:
                return [sorted_cords[0]]
        
        return []

    def _expand_boxes(self, boxes: np.ndarray, pixels: int, image_path: Union[str, Path]) -> np.ndarray:
        """
        Expand bounding boxes by specified pixels to capture table edges.
        
        Args:
            boxes: Array of bounding box coordinates
            pixels: Number of pixels to expand on each side
            image_path: Path to image to get dimensions
            
        Returns:
            Expanded bounding boxes
        """
        from PIL import Image
        
        # Get image dimensions
        with Image.open(image_path) as img:
            img_width, img_height = img.size
        
        expanded_boxes = []
        for box in boxes:
            expanded_box = [
                max(0, box[0] - pixels),  # x1
                max(0, box[1] - pixels),  # y1
                min(img_width, box[2] + pixels),  # x2
                min(img_height, box[3] + pixels)  # y2
            ]
            expanded_boxes.append(expanded_box)
        
        return np.array(expanded_boxes)

    def merge_boxes(self, boxes: np.ndarray, overlap_threshold: float = 35) -> np.ndarray:
        """
        Merge overlapping bounding boxes.
        
        Args:
            boxes: Array of bounding box coordinates
            overlap_threshold: Threshold for merging overlapping boxes
            
        Returns:
            Array of merged bounding box coordinates
        """
        if len(boxes) == 0:
            return np.array([])
        
        # Sort boxes by area in descending order
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        sorted_indices = np.argsort(-areas)
        boxes = boxes[sorted_indices]
        
        merged_boxes = []
        
        for box in boxes:
            if not merged_boxes:
                merged_boxes.append(box)
                continue
                
            overlap_found = False
            for i, merged_box in enumerate(merged_boxes):
                iou = self._calculate_overlap(box, merged_box)
                if iou > overlap_threshold:
                    # CHANGED: Merge boxes by taking union instead of keeping larger
                    merged_boxes[i] = self._union_boxes(box, merged_box)
                    overlap_found = True
                    break
                    
            if not overlap_found:
                merged_boxes.append(box)
        
        return np.array(merged_boxes).astype(int)

    def _union_boxes(self, box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
        """
        Create union of two boxes (take minimum x1,y1 and maximum x2,y2).
        
        Args:
            box1: First bounding box
            box2: Second bounding box
            
        Returns:
            Union bounding box
        """
        return np.array([
            min(box1[0], box2[0]),  # x1
            min(box1[1], box2[1]),  # y1
            max(box1[2], box2[2]),  # x2
            max(box1[3], box2[3])   # y2
        ])

    @staticmethod
    def _calculate_overlap(box1: np.ndarray, box2: np.ndarray) -> float:
        """
        Calculate the percentage overlap between two boxes.
        
        Args:
            box1: First bounding box coordinates
            box2: Second bounding box coordinates
            
        Returns:
            Percentage of overlap between the boxes
        """
        x_left = max(box1[0], box2[0])
        y_top = max(box1[1], box2[1])
        x_right = min(box1[2], box2[2])
        y_bottom = min(box1[3], box2[3])

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

        min_area = min(box1_area, box2_area)
        if min_area == 0:
            return 0.0
            
        return (intersection_area / min_area) * 100