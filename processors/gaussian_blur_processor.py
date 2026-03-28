import cv2

class GaussianBlurProcessor:
    def __init__(self, min_threshold=25):
        self.window_name = "Gaussian Blur Stream"
        self.prev_frame = None
        self.min_threshold = min_threshold

    def process(self, frame):
        # Create a writable copy of the read-only network buffer so OpenCV can draw on it
        display_frame = frame.copy()

        display_frame = cv2.GaussianBlur(display_frame, (21, 21), 0)


        return display_frame

if __name__ == "__main__":
    from video_stream_engine import VideoStreamEngine
    processor = GaussianBlurProcessor()
    engine = VideoStreamEngine(processor=processor)
    engine.start()