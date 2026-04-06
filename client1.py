import socket
import time
import cv2
import struct

# ---------------- CONFIG ----------------
SERVER_IP = ''  # IP of your Mac/PC
PORT = 5555
# Change this for each camera (Lane_1, Lane_2, etc.)
LANE_ID = "Lane_2"


def run_camera():
    # Initialize camera outside the loop to avoid re-opening lag
    cap = cv2.VideoCapture("./v1.mp4")

    while True:
        try:
            print(f"Connecting to {SERVER_IP}:{PORT} as {LANE_ID}...")
            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.settimeout(5)  # Don't hang forever on connect
            client.connect((SERVER_IP, PORT))

            # CRITICAL: Added \n so the server's recv_line() can find the ID
            client.sendall(f"{LANE_ID}\n".encode('utf-8'))
            print("Connected! Streaming video...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Camera error.")
                    break

                # Resize and compress to save bandwidth and reduce lag
                frame = cv2.resize(frame, (640, 480))
                _, encoded = cv2.imencode(
                    '.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                data = encoded.tobytes()

                # Send Size (8 bytes) then Image Data
                # This throws BrokenPipeError if the server stops
                timestamp = time.time()
                packet = struct.pack("d", timestamp) + data
                client.sendall(struct.pack("Q", len(packet)) + packet)

                # ~15 FPS is ideal for the YOLO/ResNet processing speed
                time.sleep(0.06)

        except (BrokenPipeError, ConnectionResetError, ConnectionRefusedError, socket.timeout):
            print("Server unreachable or disconnected. Retrying in 5 seconds...")
            time.sleep(5)
        except Exception as e:
            print(f"Unexpected error: {e}")
            time.sleep(5)
        finally:
            try:
                client.close()
            except:
                pass

    cap.release()


if __name__ == "__main__":
    try:
        run_camera()
    except KeyboardInterrupt:
        print("\nStreaming stopped by user.")
