import cv2
import numpy as np
import threading
import socket
import struct
import time
from ultralytics import YOLO
import torch
import torch.nn as nn
from torchvision import transforms, models
import streamlit as st

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Traffic HUD", layout="wide")

# --- CONSTANTS ---
LANE_KEYS = ["Lane_1", "Lane_2", "Lane_3", "Lane_4"]
VEHICLE_CLASSES = [0, 1, 2, 3, 4, 5]

# Adaptive RR params
BASE_TIME = 5
ALPHA = 0.5
BETA = 0.8
MAX_TIME = 20

STARVATION_INCREMENT = 1
STARVATION_MAX = 10

EMERGENCY_THRESHOLD = 0.8
EMERGENCY_FRAMES_REQUIRED = 5
EMERGENCY_HISTORY_SIZE = 8
EMERGENCY_COOLDOWN = 1

VIDEO_PORT = 5555
CMD_PORT = 6666


# --- INITIALIZE MODELS ---
@st.cache_resource
def load_models():
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    yolo = YOLO("best.pt")
    try:
        yolo.to(device)
    except Exception:
        pass

    clf = models.resnet18(weights=None)
    clf.fc = nn.Linear(clf.fc.in_features, 2)

    try:
        clf.load_state_dict(
            torch.load(
                "./emergency_classifier_best.pth",
                map_location=device,
                weights_only=False
            )
        )
    except Exception as e:
        st.sidebar.error(f"Model Error: {e}")

    clf.to(device).eval()

    tfms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    return yolo, clf, tfms, device


model, classifier, clf_tfms, device = load_models()


# --- SHARED STATE ---
if "shared_state" not in st.session_state:
    st.session_state.shared_state = {
        "data": {
            l: {"img": None, "count": 0, "emergency": False, "starvation": 0}
            for l in LANE_KEYS
        },
        "winner": "Lane_1",
        "next_lane": "Lane_2",
        "last_decision_time": time.time(),
        "current_index": 0,   # 🔥 RR pointer

        "pi_ready": False,
        "pi_conn": None,

        "raw_buffer": {l: None for l in LANE_KEYS},
        "emergency_history": {l: [] for l in LANE_KEYS},
        "last_seen_emergency": {l: 0.0 for l in LANE_KEYS},

        "lock": threading.Lock(),
    }

ss = st.session_state.shared_state


# --- CLASSIFIER ---
def classify_crop(crop):
    x = clf_tfms(crop).unsqueeze(0).to(device)
    with torch.no_grad():
        out = classifier(x)
        probs = torch.softmax(out, dim=1)
        pred_id = int(torch.argmax(probs, dim=1).item())
        conf = float(probs[0][pred_id].item())

    return ("emergency" if pred_id == 0 else "normal"), conf


# --- SOCKET SERVER ---
@st.cache_resource
def start_server():
    v_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    v_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        v_sock.bind(("", VIDEO_PORT))
        v_sock.listen(5)
    except:
        pass

    c_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        c_sock.bind(("", CMD_PORT))
        c_sock.listen(1)
    except:
        pass

    def handle_pi():
        while True:
            conn, _ = c_sock.accept()
            with ss["lock"]:
                if ss["pi_conn"]:
                    ss["pi_conn"].close()
                ss["pi_conn"] = conn
                ss["pi_ready"] = True

    def handle_lane(conn):
        try:
            lane_id = conn.recv(1024).decode().strip()
            if lane_id not in LANE_KEYS:
                return

            while True:
                header = conn.recv(8)
                if not header:
                    return
                msglen = struct.unpack("Q", header)[0]

                data = b""
                while len(data) < msglen:
                    data += conn.recv(16384)

                img = cv2.imdecode(np.frombuffer(
                    data, dtype=np.uint8), cv2.IMREAD_COLOR)

                if img is not None:
                    with ss["lock"]:
                        ss["raw_buffer"][lane_id] = img
        finally:
            conn.close()

    def accept_loop():
        while True:
            client, _ = v_sock.accept()
            threading.Thread(target=handle_lane, args=(
                client,), daemon=True).start()

    threading.Thread(target=handle_pi, daemon=True).start()
    threading.Thread(target=accept_loop, daemon=True).start()


# --- AI LOOP ---
@st.cache_resource
def start_ai():
    def worker():
        while True:
            for lid in LANE_KEYS:
                with ss["lock"]:
                    img = ss["raw_buffer"][lid]
                    ss["raw_buffer"][lid] = None

                if img is None:
                    continue

                results = model(img, verbose=False, conf=0.25)
                boxes = results[0].boxes

                count = 0
                emergency_frame = False
                annotated = img.copy()

                if boxes:
                    for box in boxes:
                        cls = int(box.cls[0])
                        if cls not in VEHICLE_CLASSES:
                            continue

                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        crop = img[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue

                        count += 1
                        label, conf = classify_crop(crop)

                        if label == "emergency" and conf >= EMERGENCY_THRESHOLD:
                            emergency_frame = True
                            cv2.rectangle(annotated, (x1, y1),
                                          (x2, y2), (0, 0, 255), 3)
                        else:
                            cv2.rectangle(annotated, (x1, y1),
                                          (x2, y2), (0, 255, 0), 1)

                with ss["lock"]:
                    ss["data"][lid]["count"] = count
                    ss["data"][lid]["img"] = annotated

                    hist = ss["emergency_history"][lid]
                    hist.append(emergency_frame)
                    if len(hist) > EMERGENCY_HISTORY_SIZE:
                        hist.pop(0)

                    confirmed = sum(hist) >= EMERGENCY_FRAMES_REQUIRED
                    now = time.time()

                    if confirmed:
                        ss["data"][lid]["emergency"] = True
                        ss["last_seen_emergency"][lid] = now
                    elif now - ss["last_seen_emergency"][lid] > EMERGENCY_COOLDOWN:
                        ss["data"][lid]["emergency"] = False

            time.sleep(0.01)

    threading.Thread(target=worker, daemon=True).start()


# --- 🔥 ADAPTIVE ROUND ROBIN DECISION ---
@st.cache_resource
def start_decision():
    def worker():
        while True:
            now = time.time()

            with ss["lock"]:
                idx = ss["current_index"]
                current_lane = LANE_KEYS[idx]
                lane_data = ss["data"][current_lane]

                # 🚑 Emergency override
                emergencies = [
                    l for l in LANE_KEYS if ss["data"][l]["emergency"]]
                if emergencies:
                    winner = max(
                        emergencies, key=lambda l: ss["data"][l]["count"])
                    ss["winner"] = winner
                    ss["last_decision_time"] = now

                else:
                    dynamic_time = min(
                        BASE_TIME +
                        ALPHA * lane_data["count"] +
                        BETA * lane_data["starvation"],
                        MAX_TIME
                    )

                    if now - ss["last_decision_time"] >= dynamic_time:
                        ss["current_index"] = (idx + 1) % len(LANE_KEYS)
                        ss["winner"] = LANE_KEYS[ss["current_index"]]
                        ss["last_decision_time"] = now

                        ss["data"][ss["winner"]]["starvation"] = 0
                        for l in LANE_KEYS:
                            if l != ss["winner"]:
                                ss["data"][l]["starvation"] = min(
                                    ss["data"][l]["starvation"] +
                                    STARVATION_INCREMENT,
                                    STARVATION_MAX
                                )

                # send to Pi
                if ss["pi_conn"]:
                    try:
                        ss["pi_conn"].sendall(f"{ss['winner']}\n".encode())
                    except:
                        ss["pi_conn"] = None
                        ss["pi_ready"] = False

                ss["next_lane"] = LANE_KEYS[(
                    ss["current_index"] + 1) % len(LANE_KEYS)]

            time.sleep(0.1)

    threading.Thread(target=worker, daemon=True).start()


# --- START BACKEND ---
start_server()
start_ai()
start_decision()


# --- UI ---
st.title("🚦 AI SMART TRAFFIC HUD")

cols = st.columns(2)
for i, lid in enumerate(LANE_KEYS):
    with cols[i % 2]:
        with ss["lock"]:
            lane = ss["data"][lid].copy()
            winner = ss["winner"]
            next_lane = ss["next_lane"]

        is_green = (winner == lid)
        is_next = (next_lane == lid and not is_green)

        density = min(lane["count"] * 10, 100)
        time_left = "Active" if is_green else "Queue"

        st.subheader(lid)
        if lane["img"] is not None:
            st.image(lane["img"], channels="BGR")

        st.write("Density:", density)
        st.write("Starvation:", lane["starvation"])

        if is_green:
            st.success("GREEN")
        elif is_next:
            st.info("NEXT")
        else:
            st.error("STOP")

        if lane["emergency"]:
            st.warning("🚑 Emergency")

st.rerun()
