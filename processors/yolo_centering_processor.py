from ultralytics import YOLO

class YoloCenteringProcessor:
    def __init__(self, model_path='yolo26s.pt'):
        print(f"Loading YOLO model: {model_path}...")
        self.model = YOLO(model_path)

    def process(self, frame):
        results = self.model(frame, stream=True, verbose=False, classes=[0])

        for r in results:
            annotated_frame = r.plot()
            if len(r.boxes) > 0:
                boxes = r.boxes.xyxy.cpu().numpy()
                largest_area = 0
                target_box = boxes[0]
                for box in boxes:
                    x1, y1, x2, y2 = box
                    area = (x2 - x1) * (y2 - y1)
                    if area > largest_area:
                        largest_area = area
                        target_box = box
                        print(target_box)
            return annotated_frame

        return frame # Fallback

if __name__ == "__main__":
    from video_stream_engine import VideoStreamEngine
    processor = YoloCenteringProcessor()
    engine = VideoStreamEngine(processor=processor)
    engine.start()