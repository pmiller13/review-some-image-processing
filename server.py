import cv2
import socket
import struct
import threading
import time

class VideoServer:
    def __init__(self, host='0.0.0.0', port=9999, debug=True):
        self.host = host
        self.port = port
        self.debug = debug
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.clients = []
        self.camera = None
        self.streaming = False

    def start_camera(self):
        """Initialize the webcam."""
        self.camera = cv2.VideoCapture(0)  # Use default camera (webcam)
        if not self.camera.isOpened():
            raise ValueError("Could not open webcam")

    def stop_camera(self):
        """Release the camera."""
        if self.camera and self.camera.isOpened():
            self.camera.release()

    def start_server(self):
        """Start the server and begin streaming."""
        self.server_socket.listen(5)
        print(f"Server started on {self.host}:{self.port}")

        accept_thread = threading.Thread(target=self.accept_clients)
        accept_thread.daemon = True
        accept_thread.start()

        self.start_camera()
        self.streaming = True

        try:
            self.stream_video()
        except KeyboardInterrupt:
            self.stop_server()

    def accept_clients(self):
        """Accept incoming client connections."""
        while True:
            try:
                client_socket, addr = self.server_socket.accept()
                print(f"Connection from {addr} has been established!")

                self.clients.append(client_socket)

                # Start a thread to handle client disconnection
                client_thread = threading.Thread(target=self.handle_client, args=(client_socket, addr))
                client_thread.daemon = True
                client_thread.start()
            except Exception as e:
                print(f"Error accepting client: {str(e)}")
                if not self.streaming:
                    break

    def handle_client(self, client_socket, addr):
        """Handle client connection and detect disconnection."""
        try:
            while self.streaming:
                # Just check if the client is still connected
                data = client_socket.recv(1)
                if not data:
                    break
        except:
            # Client disconnected
            pass
        finally:
            print(f"Client {addr} disconnected")
            if client_socket in self.clients:
                self.clients.remove(client_socket)
            try:
                client_socket.close()
            except:
                pass

    def stream_video(self):
        """Capture frames from webcam and send to clients."""
        print("Starting video stream...")

        if self.debug:
            last_log_time = time.time()
            capture_bytes_sec = 0
            sent_bytes_sec = 0

        # Encode parameter for JPEG quality (0-100). 80 is a good balance.
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]

        while self.streaming:
            if not self.camera or not self.camera.isOpened():
                time.sleep(0.1)
                continue

            ret, frame = self.camera.read()
            if not ret:
                continue

            # Resize frame for efficiency
            frame = cv2.resize(frame, (640, 480))

            # Compress the frame into JPEG format
            result, encoded_frame = cv2.imencode('.jpg', frame, encode_param)
            if not result:
                continue

            # Convert the encoded image to bytes
            data = encoded_frame.tobytes()
            message_size = struct.pack(">L", len(data))

            if self.debug:
                capture_bytes_sec += len(data)

            clients_copy = self.clients.copy()
            for client in clients_copy:
                try:
                    client.sendall(message_size + data)
                    if self.debug:
                        sent_bytes_sec += len(message_size) + len(data)
                except:
                    try:
                        if client in self.clients:
                            self.clients.remove(client)
                        client.close()
                    except:
                        pass

            if self.debug:
                current_time = time.time()
                if current_time - last_log_time >= 1.0:
                    cap_mb = capture_bytes_sec / (1024 * 1024)
                    sent_mb = sent_bytes_sec / (1024 * 1024)
                    print(f"[DEBUG] Capture: {cap_mb:.2f} MB/s | Total Sent: {sent_mb:.2f} MB/s | Clients: {len(clients_copy)}")

                    capture_bytes_sec = 0
                    sent_bytes_sec = 0
                    last_log_time = current_time

            time.sleep(0.03)

    def stop_server(self):
        """Stop the server and clean up resources."""
        self.streaming = False
        self.stop_camera()

        clients_copy = self.clients.copy()
        for client in clients_copy:
            try:
                client.close()
            except:
                pass

        try:
            self.server_socket.close()
        except:
            pass

        print("Server stopped")

if __name__ == "__main__":
    server = VideoServer()
    try:
        server.start_server()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.stop_server()
        print("Server stopped by user")
    except Exception as e:
        print(f"Server error: {str(e)}")
        server.stop_server()