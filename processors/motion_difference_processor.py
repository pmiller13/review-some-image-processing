import cv2

class MotionDifferenceProcessor:
    def __init__(self, min_threshold=25):
        self.window_name = "Frame Differencing Stream"
        self.prev_frame = None
        self.min_threshold = min_threshold

    def process(self, frame):
        # Create a writable copy of the read-only network buffer so OpenCV can draw on it
        display_frame = frame.copy()

        # Convert to grayscale and blur to remove high-frequency noise
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        #gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame is None:
            self.prev_frame = gray
            return display_frame # Skip the first frame since we have nothing to compare it to

        # Calculate absolute difference between current and previous frame
        frame_delta = cv2.absdiff(self.prev_frame, gray)
        self.prev_frame = gray # Update for next loop

        # Threshold the delta image to reveal moving regions
        thresh = cv2.threshold(frame_delta, self.min_threshold, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        # Find contours of the thresholded image
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Draw bounding boxes around movement
        for c in contours:
            if cv2.contourArea(c) < 500: # Ignore small movements (noise)
                continue

            (x, y, w, h) = cv2.boundingRect(c)
            # Draw on the writable copy, NOT the original frame
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display_frame, "Motion", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return display_frame

if __name__ == "__main__":
    from video_stream_engine import VideoStreamEngine
    processor = MotionDifferenceProcessor()
    engine = VideoStreamEngine(processor=processor)
    engine.start()