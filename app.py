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
st.set_page_config(page_title="AI Adaptive Starvation HUD", layout="wide")

# --- CONSTANTS & HYPERPARAMETERS ---
LANE_KEYS = ["Lane_1", "Lane_2", "Lane_3", "Lane_4"]
VEHICLE_CLASSES = [0, 1, 2, 3, 4, 5]

BASE_TIME = 8.0
ALPHA = 1.2
BETA = 4 
MAX_GREEN = 35.0

EMERGENCY_THRESHOLD = 0.8
EMERGENCY_FRAMES_REQUIRED = 5
EMERGENCY_HISTORY_SIZE = 8
EMERGENCY_COOLDOWN = 2

VIDEO_PORT = 5555
CMD_PORT = 6666

# --- INITIALIZE MODELS ---


@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo = YOLO("best.pt")
    try:
        yolo.to(device)
    except:
        pass

    clf = models.resnet18(weights=None)
    clf.fc = nn.Linear(clf.fc.in_features, 2)
    try:
        clf.load_state_dict(torch.load(
            "./emergency_classifier_best.pth", map_location=device, weights_only=False))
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
            l: {"img": None, "count": 0, "emergency": False,
                "starvation": 0, "score": 0.0}
            for l in LANE_KEYS
        },
        "winner": "Lane_1",
        "current_index": 0,
        "adaptive_interval": BASE_TIME,
        "last_decision_time": time.time(),
        "pi_conn": None,
        "raw_buffer": {l: None for l in LANE_KEYS},
        "emergency_history": {l: [] for l in LANE_KEYS},
        "last_seen_emergency": {l: 0.0 for l in LANE_KEYS},
        "lock": threading.Lock(),
    }

ss = st.session_state.shared_state


def classify_crop(crop):
    x = clf_tfms(crop).unsqueeze(0).to(device)
    with torch.no_grad():
        out = classifier(x)
        probs = torch.softmax(out, dim=1)
        pred_id = int(torch.argmax(probs, dim=1).item())
        conf = float(probs[0][pred_id].item())
    return ("emergency" if pred_id == 0 else "normal"), conf

# --- BACKEND THREADS ---


@st.cache_resource
def start_backend_threads():
    v_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    v_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    v_sock.bind(("", VIDEO_PORT))
    v_sock.listen(5)

    c_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    c_sock.bind(("", CMD_PORT))
    c_sock.listen(1)

    def handle_pi():
        while True:
            conn, _ = c_sock.accept()
            with ss["lock"]:
                if ss["pi_conn"]:
                    ss["pi_conn"].close()
                ss["pi_conn"] = conn

    def handle_lane(conn):
        try:
            lid = conn.recv(1024).decode().strip()
            if lid not in LANE_KEYS:
                return
            while True:
                h = conn.recv(8)
                if not h:
                    break
                sz = struct.unpack("Q", h)[0]
                b = b""
                while len(b) < sz:
                    b += conn.recv(min(sz-len(b), 16384))
                img = cv2.imdecode(np.frombuffer(
                    b, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    with ss["lock"]:
                        ss["raw_buffer"][lid] = img
        except:
            pass
        finally:
            conn.close()

    def accept_v():
        while True:
            c, _ = v_sock.accept()
            threading.Thread(target=handle_lane, args=(c,),
                             daemon=True).start()

    def ai_worker():
        while True:
            for lid in LANE_KEYS:
                with ss["lock"]:
                    img = ss["raw_buffer"].get(lid)
                    ss["raw_buffer"][lid] = None
                if img is None:
                    continue

                res = model(img, verbose=False, conf=0.1)
                v_cnt = 0
                em_frame = False
                annotated = img.copy()

                if res[0].boxes:
                    for box in res[0].boxes:
                        if int(box.cls[0]) not in VEHICLE_CLASSES:
                            continue
                        v_cnt += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        crop = img[max(0, y1):y2, max(0, x1):x2]
                        if crop.size == 0:
                            continue
                        lbl, conf = classify_crop(crop)
                        if lbl == "emergency" and conf >= EMERGENCY_THRESHOLD:
                            em_frame = True
                            cv2.rectangle(annotated, (x1, y1),
                                          (x2, y2), (0, 0, 255), 3)
                        else:
                            cv2.rectangle(annotated, (x1, y1),
                                          (x2, y2), (0, 255, 0), 1)

                with ss["lock"]:
                    ss["data"][lid]["count"] = v_cnt
                    ss["data"][lid]["img"] = annotated
                    # Only update emergency flag if it wasn't just cleared by the decision worker
                    hist = ss["emergency_history"][lid]
                    hist.append(em_frame)
                    if len(hist) > EMERGENCY_HISTORY_SIZE:
                        hist.pop(0)
                    now = time.time()
                    if sum(hist) >= EMERGENCY_FRAMES_REQUIRED:
                        ss["data"][lid]["emergency"] = True
                        ss["last_seen_emergency"][lid] = now
                    elif now - ss["last_seen_emergency"][lid] > EMERGENCY_COOLDOWN:
                        ss["data"][lid]["emergency"] = False
            time.sleep(0.01)

    threading.Thread(target=handle_pi, daemon=True).start()
    threading.Thread(target=accept_v, daemon=True).start()
    threading.Thread(target=ai_worker, daemon=True).start()
    return True

# --- DENSITY + EMERGENCY PRIORITY DECISION LOOP ---


@st.cache_resource
def start_decision_loop():
    def decision_worker():
        while True:
            now = time.time()
            with ss["lock"]:
                # 1. EMERGENCY PRIORITY
                active_ems = [
                    l for l in LANE_KEYS if ss["data"][l]["emergency"]]

                if active_ems:
                    target_lane = max(
                        active_ems, key=lambda l: ss["data"][l]["count"])
                    if ss["winner"] != target_lane:
                        ss["winner"] = target_lane
                        ss["last_decision_time"] = now
                        ss["adaptive_interval"] = MAX_GREEN
                else:
                    # 2. DENSITY + STARVATION SWITCHING
                    elapsed = now - ss["last_decision_time"]
                    if elapsed >= ss["adaptive_interval"]:
                        # TURN FINISHED: Reset Starvation AND Emergency flag for current lane
                        finished_lane = ss["winner"]
                        ss["data"][finished_lane]["starvation"] = 0
                        ss["data"][finished_lane]["emergency"] = False
                        # Clear history to stop re-triggering immediately
                        ss["emergency_history"][finished_lane] = []

                        # Increment others
                        for l in LANE_KEYS:
                            if l != finished_lane:
                                ss["data"][l]["starvation"] += 1

                        # Calculate scores for UI and selection
                        curr_idx = LANE_KEYS.index(finished_lane)
                        search_order = LANE_KEYS[curr_idx +
                                                 1:] + LANE_KEYS[:curr_idx+1]

                        best_lane = finished_lane
                        max_score = -1

                        for l in search_order:
                            score = (ALPHA * ss["data"][l]["count"]) + \
                                (BETA * ss["data"][l]["starvation"])
                            ss["data"][l]["score"] = score  # Store for UI
                            if score > max_score:
                                max_score = score
                                best_lane = l

                        v_count = ss["data"][best_lane]["count"]
                        v_starv = ss["data"][best_lane]["starvation"]
                        calc_time = BASE_TIME + \
                            (ALPHA * v_count) + (BETA * v_starv)

                        ss["winner"] = best_lane
                        ss["adaptive_interval"] = min(calc_time, MAX_GREEN)
                        ss["last_decision_time"] = now

                if ss["pi_conn"]:
                    try:
                        ss["pi_conn"].sendall(f"{ss['winner']}\n".encode())
                    except:
                        ss["pi_conn"] = None
            time.sleep(0.4)
    threading.Thread(target=decision_worker, daemon=True).start()


start_backend_threads()
start_decision_loop()

# --- DASHBOARD ---
st.title("🚦 Smart Traffic AI: Adaptive HUD")
cols = st.columns(2)
for i, lid in enumerate(LANE_KEYS):
    with cols[i % 2]:
        with ss["lock"]:
            lane = ss["data"][lid].copy()
            is_green = (ss["winner"] == lid)
            time_rem = max(
                0, int(ss["adaptive_interval"] - (time.time() - ss["last_decision_time"])))

        st.subheader(f"📍 {lid.replace('_', ' ')}")
        c1, c2 = st.columns([3, 2])
        with c1:
            if lane["img"] is not None:
                st.image(lane["img"], channels="BGR", use_container_width=True)
            else:
                st.info("Waiting for Feed...")
        with c2:
            color = "#00ff00" if is_green else "#ff4b4b"
            st.markdown(f"""
                <div style="background:#1e1e1e; padding:15px; border-radius:10px; border-left:8px solid {color};">
                    <b style="color:{color}; font-size:20px;">{"GREEN" if is_green else "RED"}</b><br>
                    Priority Score: <b style="color:#f39c12;">{lane['score']:.1f}</b><br>
                    Vehicles: <b>{lane['count']}</b> | Starvation: <b>{lane['starvation']}</b><br>
                    Timer: <span style="font-size:20px;"><b>{time_rem if is_green else '--'}s</b></span>
                </div>
            """, unsafe_allow_html=True)
            if lane["emergency"]:
                st.markdown('<div style="background:red; color:white; padding:5px; border-radius:5px; text-align:center; font-weight:bold; animation: blinker 1s linear infinite;">🚑 EMERGENCY DETECTED</div>', unsafe_allow_html=True)

st.divider()
time.sleep(0.3)
st.rerun()
