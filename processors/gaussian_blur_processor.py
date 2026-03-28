import cv2

class GaussianBlurProcessor:
    def __init__(self, min_threshold=25):
        self.window_name = "Gaussian Blur Stream"
        self.prev_frame = None
        self.min_threshold = min_threshold

    def process(self, frame):
        # Create a writable copy of the read-only network buffer so OpenCV can draw on it
        display_frame = frame.copy()

        # Convert to grayscale and blur to remove high-frequency noise
        gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)


        return gray

if __name__ == "__main__":
    from video_stream_engine import VideoStreamEngine
    processor = GaussianBlurProcessor()
    engine = VideoStreamEngine(processor=processor)
    engine.start()