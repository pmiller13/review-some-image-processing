import cv2
import socket
import struct
import numpy as np
import threading
import queue
import time

class VideoStreamEngine:
    """Handles all network I/O, queueing, and rendering."""
    def __init__(self, processor=None, host='127.0.0.1', port=9999, debug=True):
        self.host = host
        self.port = port
        self.processor = processor
        self.debug = debug

        self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.frame_queue = queue.Queue(maxsize=1)
        self.running = False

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

    def start(self):
        self.running = True
        threading.Thread(target=self.network_thread, daemon=True).start()

        print("Starting video stream engine...")
        try:
            while self.running:
                try:
                    frame = self.frame_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                if self.processor:
                    display_frame = self.processor.process(frame)
                else:
                    display_frame = frame

                cv2.imshow('Computer Vision Stream', display_frame)

                if self.debug:
                    self.frames_displayed += 1
                    current_time = time.time()
                    if current_time - self.last_log_time >= 1.0:
                        recv_mb = self.bytes_received / (1024 * 1024)
                        print(f"[DEBUG] Display FPS: {self.frames_displayed} | Received: {recv_mb:.2f} MB/s")

                        self.frames_displayed = 0
                        self.bytes_received = 0
                        self.last_log_time = current_time

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False
                    break

        except KeyboardInterrupt:
            self.running = False
        finally:
            self.client_socket.close()
            cv2.destroyAllWindows()
            print("Engine shutdown complete.")

if __name__ == "__main__":
    engine = VideoStreamEngine()
    engine.start()