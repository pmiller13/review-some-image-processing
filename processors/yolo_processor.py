from ultralytics import YOLO

class YoloProcessor:
    def __init__(self, model_path='yolo26s.pt'):
        print(f"Loading YOLO model: {model_path}...")
        self.model = YOLO(model_path)

    def process(self, frame):
        # Run inference (person class only)
        results = self.model(frame, stream=True, verbose=False, classes=[0])

        # We only need the first result from the generator
        for r in results:
            annotated_frame = r.plot()
            # ... (You can paste your custom panning UI logic right here) ...
            return annotated_frame

        return frame # Fallback

if __name__ == "__main__":
    from video_stream_engine import VideoStreamEngine
    processor = YoloProcessor()
    engine = VideoStreamEngine(processor=processor)
    engine.start()