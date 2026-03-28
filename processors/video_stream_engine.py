import cv2
import socket
import struct
import numpy as np
import threading
import queue
import time
import os

class VideoStreamEngine:
    """Handles all network I/O, queueing, rendering, and dual-recording."""
    def __init__(self, processor=None, host='127.0.0.1', port=9999, debug=True):
        self.host = host
        self.port = port
        self.processor = processor
        self.debug = debug

        self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.frame_queue = queue.Queue(maxsize=1)
        self.running = False

        # --- DUAL RECORDING STATE ---
        self.recording = False
        self.video_writer_raw = None
        self.video_writer_processed = None
        self.target_fps = 30.0
        self.recording_start_time = 0.0
        self.frames_written = 0
        # ----------------------------

        if self.debug:
            self.bytes_received = 0
            self.frames_displayed = 0
            self.last_log_time = time.time()

    def recvall(self, count):
        buf = bytearray()
        while len(buf) < count:
            packet = self.client_socket.recv(count - len(buf))
            if not packet:
                return None
            buf.extend(packet)
        return bytes(buf)

    def network_thread(self):
        try:
            self.client_socket.connect((self.host, self.port))
            print(f"Connected to video server at {self.host}:{self.port}")

            while self.running:
                header = self.recvall(4)
                if not header: break

                msg_size = struct.unpack(">L", header)[0]
                frame_data = self.recvall(msg_size)
                if not frame_data: break

                if self.debug:
                    self.bytes_received += (4 + msg_size)

                # Convert bytes to numpy array, then decode JPEG back to BGR image
                np_arr = np.frombuffer(frame_data, dtype=np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                # Protect against corrupted frames over the network
                if frame is None:
                    continue

                if self.frame_queue.full():
                    try: self.frame_queue.get_nowait()
                    except queue.Empty: pass

                self.frame_queue.put(frame)

        except Exception as e:
            print(f"Network error: {e}")
        finally:
            self.running = False

    def toggle_recording(self, frame_shape):
        """Starts or stops the synchronized video writers."""
        if self.recording:
            # Stop recording and clean up writers
            self.recording = False
            if self.video_writer_raw:
                self.video_writer_raw.release()
                self.video_writer_raw = None
            if self.video_writer_processed:
                self.video_writer_processed.release()
                self.video_writer_processed = None
            print(f"[INFO] Recording stopped. Total frames written: {self.frames_written}")
        else:
            # Initialize new recording session
            timestamp = int(time.time())
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            dimensions = (frame_shape[1], frame_shape[0])

            # Setup the RAW video writer
            filename_raw = f"scene_{timestamp}.mp4"
            self.video_writer_raw = cv2.VideoWriter(filename_raw, fourcc, self.target_fps, dimensions)
            print(f"[INFO] Recording raw source started: {filename_raw} at {self.target_fps} target FPS")

            # Setup the PROCESSED video writer (if a processor is active)
            if self.processor:
                processor_name = self.processor.__class__.__name__
                filename_processed = f"scene_{processor_name}_{timestamp}.mp4"
                self.video_writer_processed = cv2.VideoWriter(filename_processed, fourcc, self.target_fps, dimensions)
                print(f"[INFO] Recording processed stream started: {filename_processed} at {self.target_fps} target FPS")

            # Reset synchronization timers
            self.recording_start_time = time.time()
            self.frames_written = 0
            self.recording = True

    def start(self):
        self.running = True
        threading.Thread(target=self.network_thread, daemon=True).start()

        print("Starting video stream engine...")
        print("Controls: Press 'q' to quit | Press 'r' to toggle dual-recording")

        try:
            while self.running:
                try:
                    frame = self.frame_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                # 1. PROCESS THE FRAME FIRST
                # We do this before writing so we have both versions available to save
                if self.processor:
                    display_frame = self.processor.process(frame)
                else:
                    display_frame = frame

                # 2. SYNCHRONIZED REAL-TIME RECORDING (Dual Stream)
                if self.recording:
                    elapsed_time = time.time() - self.recording_start_time
                    target_frame_count = int(elapsed_time * self.target_fps)

                    frames_to_write = target_frame_count - self.frames_written

                    for _ in range(frames_to_write):
                        # Write to raw file
                        if self.video_writer_raw:
                            self.video_writer_raw.write(frame)

                        # Write to processed file
                        if self.video_writer_processed:
                            self.video_writer_processed.write(display_frame)

                        self.frames_written += 1

                # 3. ADD UI ELEMENTS (After saving, so they don't permanently bake into the video)
                if self.recording:
                    # Add a red recording indicator to the display
                    cv2.circle(display_frame, (30, 30), 10, (0, 0, 255), -1)

                cv2.imshow('Computer Vision Stream', display_frame)

                # 4. METRICS LOGGING
                if self.debug:
                    self.frames_displayed += 1
                    current_time = time.time()
                    if current_time - self.last_log_time >= 1.0:
                        recv_mb = self.bytes_received / (1024 * 1024)
                        print(f"[DEBUG] Display FPS: {self.frames_displayed} | Received: {recv_mb:.2f} MB/s")

                        self.frames_displayed = 0
                        self.bytes_received = 0
                        self.last_log_time = current_time

                # Handle Keyboard Input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                    break
                elif key == ord('r'):
                    self.toggle_recording(frame.shape)

        except KeyboardInterrupt:
            self.running = False
        finally:
            # Safely release resources
            if self.video_writer_raw:
                self.video_writer_raw.release()
            if self.video_writer_processed:
                self.video_writer_processed.release()

            self.client_socket.close()
            cv2.destroyAllWindows()
            print("Engine shutdown complete.")

if __name__ == "__main__":
    engine = VideoStreamEngine()
    engine.start()