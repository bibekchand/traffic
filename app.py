import socket
import time
import cv2
import struct

SERVER_IP = '10.101.88.18'  # <--- USE YOUR PC IP
PORT = 5555
LANE_ID = "Lane_4"         # <--- CHANGE TO Lane_1, Lane_2, etc.


def stream():
    while True:
        try:
            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.connect((SERVER_IP, PORT))
            client.sendall(LANE_ID.encode())

            cap = cv2.VideoCapture(0)
            print(f"✅ Connected as {LANE_ID}")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.resize(frame, (640, 480))
                _, encoded = cv2.imencode(
                    '.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                data = encoded.tobytes()
                client.sendall(struct.pack("Q", len(data)) + data)
                time.sleep(0.05)
        except Exception as e:
            print(f"Connection failed: {e}. Retrying...")
            time.sleep(5)
        finally:
            cap.release()
            client.close()


if __name__ == "__main__":
    stream()
