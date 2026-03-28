
class PassThroughVideoProcessor:
    def __init__(self, min_threshold=25):
        self.window_name = "Pass through Stream"
        self.prev_frame = None
        self.min_threshold = min_threshold

    def process(self, frame):
        display_frame = frame.copy()
        return display_frame

if __name__ == "__main__":
    from video_stream_engine import VideoStreamEngine
    processor = PassThroughVideoProcessor()
    engine = VideoStreamEngine(processor=processor)
    engine.start()