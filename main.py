


if __name__ == "__main__":
    from processors.yolo_processor import YoloProcessor
    from processors.video_stream_engine import VideoStreamEngine
    processor = YoloProcessor()
    engine = VideoStreamEngine(processor=processor)
    engine.start()