import socket
import threading
import cv2
import numpy as np
import struct
import time
import torch
import torch.nn as nn
from torchvision import transforms, models
from ultralytics import YOLO
import streamlit as st

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Adaptive Traffic Control", layout="wide")

# =========================================================
# CONFIG
# =========================================================
DEVICE = "mps"   # use "cpu", "cuda", or "mps"
VIDEO_PORT = 5555
CMD_PORT = 6666

LANE_ORDER = ["Lane_1", "Lane_2", "Lane_3", "Lane_4"]

# YOLO vehicle class ids
VEHICLE_CLASSES = [0, 1, 2, 3, 4, 5]

# Vehicle weights by class id
VEHICLE_WEIGHTS = {
    0: 1.0,   # car
    1: 0.5,   # motorcycle
    2: 3.0,   # bus
    3: 2.5,   # truck
    4: 1.5,   # van
    5: 0.3,   # bicycle
}

# Emergency classifier settings
EMERGENCY_THRESHOLD = 0.8
EMERGENCY_FRAMES_REQUIRED = 5
EMERGENCY_HISTORY_SIZE = 8
EMERGENCY_COOLDOWN = 15

# Adaptive Round Robin settings
STARVATION_INCREMENT = 1
STARVATION_MAX = 5

MIN_GREEN_EMPTY = 2
BASE_GREEN = 5
MAX_GREEN = 20
DENSITY_TIME_FACTOR = 1.5

MAX_CONSECUTIVE_WINS = 2
RECENT_SERVICE_PENALTY = 3.0

# Faster emergency response
DECISION_LOOP_SLEEP = 0.1

# =========================================================
# SESSION STATE INIT
# =========================================================
if "shared_state" not in st.session_state:
    st.session_state.shared_state = {
        "lane_counts": {l: 0 for l in LANE_ORDER},
        "lane_density": {l: 0.0 for l in LANE_ORDER},
        "emergency_lanes": {l: False for l in LANE_ORDER},
        "lane_frames": {l: None for l in LANE_ORDER},
        "raw_buffer": {l: None for l in LANE_ORDER},
        "emergency_history": {l: [] for l in LANE_ORDER},
        "last_seen_emergency": {l: 0 for l in LANE_ORDER},
        "starvation": {l: 0 for l in LANE_ORDER},
        "rr_index": -1,
        "current_lane": None,
        "last_lane": None,
        "consecutive_wins": 0,
        "current_mode": "IDLE",
        "current_green_time": 0,
        "green_end_time": 0,
        "system_started": False,
        "pi_connected": False,
        "pi_conn": None,
        "video_socket": None,
        "cmd_socket": None,
        "lock": threading.Lock(),
    }

state = st.session_state.shared_state

# =========================================================
# LOAD MODELS
# =========================================================


@st.cache_resource
def load_models():
    model = YOLO("best.pt").to(DEVICE)

    classifier = models.resnet18(weights=None)
    classifier.fc = nn.Linear(classifier.fc.in_features, 2)
    classifier.load_state_dict(
        torch.load("./emergency_classifier_best.pth", map_location=DEVICE)
    )
    classifier = classifier.to(DEVICE)
    classifier.eval()

    clf_tfms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    return model, classifier, clf_tfms


model, classifier, clf_tfms = load_models()
CLASSIFIER_CLASSES = ["emergency", "normal"]

# =========================================================
# HELPERS
# =========================================================


def classify_crop(crop):
    x = clf_tfms(crop).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = classifier(x)
        probs = torch.softmax(out, dim=1)
        pred_id = int(torch.argmax(probs, dim=1).item())
        conf = float(probs[0][pred_id].item())

    return CLASSIFIER_CLASSES[pred_id], conf


def recv_line(conn):
    data = b""
    while True:
        ch = conn.recv(1)
        if not ch:
            return None
        if ch == b"\n":
            break
        data += ch
    return data.decode("utf-8").strip()


def safe_recv_exact(conn, size):
    data = b""
    while len(data) < size:
        packet = conn.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data


def compute_green_time(weighted_density_value, is_emergency=False):
    if is_emergency:
        return MAX_GREEN

    if weighted_density_value <= 0:
        return MIN_GREEN_EMPTY

    green = BASE_GREEN + int(weighted_density_value * DENSITY_TIME_FACTOR)
    return max(BASE_GREEN, min(green, MAX_GREEN))


def get_best_emergency_lane():
    active_emergencies = [l for l in LANE_ORDER if state["emergency_lanes"][l]]

    if not active_emergencies:
        return None

    return max(
        active_emergencies,
        key=lambda l: state["lane_density"][l] + state["starvation"][l]
    )


def choose_lane_adaptive_rr():
    # Emergency priority
    emergency_lane = get_best_emergency_lane()
    if emergency_lane is not None:
        state["rr_index"] = LANE_ORDER.index(emergency_lane)
        return emergency_lane, True

    current_lane = state["current_lane"]
    consecutive_wins = state["consecutive_wins"]
    non_empty_lanes = [l for l in LANE_ORDER if state["lane_density"][l] > 0]

    # All lanes empty -> keep RR moving with minimum green
    if len(non_empty_lanes) == 0:
        winner = LANE_ORDER[(state["rr_index"] + 1) % len(LANE_ORDER)]
        state["rr_index"] = LANE_ORDER.index(winner)
        return winner, False

    blocked_lane = None
    if current_lane is not None and consecutive_wins >= MAX_CONSECUTIVE_WINS:
        others = [l for l in non_empty_lanes if l != current_lane]
        if others:
            blocked_lane = current_lane

    best_lane = None
    best_score = -1e9
    n = len(LANE_ORDER)

    # RR scan order + adaptive score
    for step in range(1, n + 1):
        idx = (state["rr_index"] + step) % n
        lane = LANE_ORDER[idx]

        if blocked_lane is not None and lane == blocked_lane:
            continue

        density = state["lane_density"][lane]
        starvation = state["starvation"][lane]

        # Prefer non-empty lanes
        if density <= 0:
            continue

        score = density + starvation

        # Reduce chance of same lane winning continuously
        if lane == current_lane:
            score -= RECENT_SERVICE_PENALTY

        if score > best_score:
            best_score = score
            best_lane = lane

    # Fallback
    if best_lane is None:
        for step in range(1, n + 1):
            idx = (state["rr_index"] + step) % n
            lane = LANE_ORDER[idx]
            if blocked_lane is not None and lane == blocked_lane:
                continue
            best_lane = lane
            break

    state["rr_index"] = LANE_ORDER.index(best_lane)
    return best_lane, False


# =========================================================
# SOCKET HANDLERS
# =========================================================
def handle_stream(conn):
    lane_id = "Unknown"

    try:
        lane_id = recv_line(conn)
        if lane_id is None:
            return

        print(f"[CONNECTED] {lane_id}")

        if lane_id not in LANE_ORDER:
            print(f"[WARNING] Unknown lane id: {lane_id}")
            return

        while True:
            header = safe_recv_exact(conn, 8)
            if header is None:
                print(f"[DISCONNECTED] {lane_id} header lost")
                return

            msglen = struct.unpack("Q", header)[0]

            data = safe_recv_exact(conn, msglen)
            if data is None:
                print(f"[DISCONNECTED] {lane_id} frame lost")
                return
            timestamp = struct.unpack("d", data[:8])[0]
            img_data = data[8:]

            img = cv2.imdecode(np.frombuffer(
                img_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            latency = time.time() - timestamp
            print("Network latency", latency)

            if img is not None:
                with state["lock"]:
                    state["raw_buffer"][lane_id] = img
            else:
                print(f"[WARN] Failed to decode frame from {lane_id}")

    except Exception as e:
        print(f"[DISCONNECTED] {lane_id} ({e})")

    finally:
        try:
            conn.close()
        except:
            pass


def accept_video_loop():
    while True:
        try:
            conn, addr = state["video_socket"].accept()
            print(f"[VIDEO CONNECTED] {addr}")
            threading.Thread(target=handle_stream,
                             args=(conn,), daemon=True).start()
        except Exception as e:
            print(f"[VIDEO ACCEPT ERROR] {e}")
            break


def accept_pi_loop():
    while True:
        try:
            conn, addr = state["cmd_socket"].accept()
            print(f"[PI CONNECTED] {addr}")
            with state["lock"]:
                if state["pi_conn"] is not None:
                    try:
                        state["pi_conn"].close()
                    except:
                        pass
                state["pi_conn"] = conn
                state["pi_connected"] = True
        except Exception as e:
            print(f"[PI ACCEPT ERROR] {e}")
            break


# =========================================================
# AI PROCESS
# =========================================================
def process_ai():
    fps_counter = {l: 0 for l in LANE_ORDER}
    fps_timer = {l: time.time() for l in LANE_ORDER}
    while True:
        for lid in LANE_ORDER:
            with state["lock"]:
                img = state["raw_buffer"].get(lid)
                state["raw_buffer"][lid] = None

            if img is None:
                continue

            try:
                start_time = time.time()
                results = model(img, verbose=False, conf=0.15)
                fps_counter[lid] += 1
                if fps_counter[lid] >= 30:
                    now = time.time()
                    fps = fps_counter[lid] / (now - fps_timer[lid])

                    print(f"[FPS] {lid}: {fps:.2f}")

                    fps_counter[lid] = 0
                    fps_timer[lid] = now
                inference_time = time.time() - start_time
                print("Inference time", inference_time, "s")
                boxes = results[0].boxes

                raw_count = 0
                weighted_density_value = 0.0
                emergency_detected_frame = False

                annotated_img = img.copy()

                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        cls = int(box.cls[0])
                        det_conf = float(box.conf[0])

                        if cls not in VEHICLE_CLASSES:
                            continue

                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(img.shape[1], x2)
                        y2 = min(img.shape[0], y2)

                        if x2 <= x1 or y2 <= y1:
                            continue

                        crop = img[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue

                        raw_count += 1
                        weight = VEHICLE_WEIGHTS.get(cls, 1.0)
                        weighted_density_value += weight

                        clf_start = time.time()

                        label, pred_conf = classify_crop(crop)
                        clf_time = time.time() - clf_start
                        print("Classifier time", clf_time)

                        if label == "emergency" and pred_conf >= EMERGENCY_THRESHOLD:
                            emergency_detected_frame = True
                            color = (0, 0, 255)
                            text = f"EMERGENCY {pred_conf:.2f}"
                            thickness = 3
                        else:
                            color = (0, 255, 0)
                            text = f"W:{weight:.1f} {det_conf:.2f}"
                            thickness = 2

                        cv2.rectangle(annotated_img, (x1, y1),
                                      (x2, y2), color, thickness)
                        cv2.putText(
                            annotated_img,
                            text,
                            (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            2,
                        )

                with state["lock"]:
                    state["lane_counts"][lid] = raw_count
                    state["lane_density"][lid] = weighted_density_value

                    hist = state["emergency_history"][lid]
                    hist.append(emergency_detected_frame)
                    if len(hist) > EMERGENCY_HISTORY_SIZE:
                        hist.pop(0)

                    confirmed = sum(hist) >= EMERGENCY_FRAMES_REQUIRED
                    now = time.time()

                    if confirmed:
                        state["emergency_lanes"][lid] = True
                        state["last_seen_emergency"][lid] = now
                    elif now - state["last_seen_emergency"][lid] > EMERGENCY_COOLDOWN:
                        state["emergency_lanes"][lid] = False

                    cv2.putText(
                        annotated_img,
                        f"{lid} | Count: {raw_count} | Density: {
                            weighted_density_value:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )

                    if state["emergency_lanes"][lid]:
                        cv2.putText(
                            annotated_img,
                            "EMERGENCY ACTIVE",
                            (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                        )

                    state["lane_frames"][lid] = annotated_img

            except Exception as e:
                print(f"[AI ERROR {lid}] {e}")

        time.sleep(0.01)


# =========================================================
# DECISION LOOP
# =========================================================
def decision_loop():
    while True:
        try:
            now = time.time()

            with state["lock"]:
                current_lane = state["current_lane"]
                green_end_time = state["green_end_time"]

                emergency_winner = get_best_emergency_lane()
                emergency_preempt = (
                    emergency_winner is not None and emergency_winner != current_lane
                )

                need_switch = (now >= green_end_time) or emergency_preempt

            if need_switch:
                with state["lock"]:
                    if emergency_preempt:
                        winner = emergency_winner
                        emergency_mode = True
                    else:
                        winner, emergency_mode = choose_lane_adaptive_rr()

                    density_value = state["lane_density"][winner]
                    green_time = compute_green_time(
                        density_value, emergency_mode)

                    previous_lane = state["current_lane"]

                    state["current_lane"] = winner
                    state["current_mode"] = "EMERGENCY" if emergency_mode else "NORMAL"
                    state["current_green_time"] = green_time
                    state["green_end_time"] = now + green_time

                    if winner == previous_lane:
                        state["consecutive_wins"] += 1
                    else:
                        state["consecutive_wins"] = 1

                    state["last_lane"] = previous_lane

                    # starvation update
                    for lane in LANE_ORDER:
                        if lane == winner:
                            state["starvation"][lane] = 0
                        else:
                            if state["lane_density"][lane] > 0:
                                state["starvation"][lane] = min(
                                    state["starvation"][lane] +
                                    STARVATION_INCREMENT,
                                    STARVATION_MAX
                                )
                            else:
                                state["starvation"][lane] = 0

                    pi_conn = state["pi_conn"]
                    current_mode = state["current_mode"]
                    consecutive_wins = state["consecutive_wins"]

                if emergency_preempt:
                    print(
                        f"[EMERGENCY PREEMPT] {winner} | density={
                            density_value:.1f} | "
                        f"green={green_time}s"
                    )
                else:
                    print(
                        f"[DECISION] {winner} | mode={current_mode} | "
                        f"density={density_value:.1f} | green={green_time}s | "
                        f"consecutive={consecutive_wins}"
                    )

                if pi_conn is not None:
                    try:
                        pi_conn.sendall(f"{winner}\n".encode())
                    except Exception as e:
                        print(f"[PI SEND ERROR] {e}")
                        with state["lock"]:
                            state["pi_connected"] = False
                            state["pi_conn"] = None

            time.sleep(DECISION_LOOP_SLEEP)

        except Exception as e:
            print(f"[DECISION LOOP ERROR] {e}")
            time.sleep(1)


# =========================================================
# START SYSTEM
# =========================================================
def start_background_system():
    if state["system_started"]:
        return

    try:
        video_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        video_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        video_socket.bind(("", VIDEO_PORT))
        video_socket.listen(8)

        cmd_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cmd_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        cmd_socket.bind(("", CMD_PORT))
        cmd_socket.listen(2)

        with state["lock"]:
            state["video_socket"] = video_socket
            state["cmd_socket"] = cmd_socket
            state["system_started"] = True

        threading.Thread(target=accept_video_loop, daemon=True).start()
        threading.Thread(target=accept_pi_loop, daemon=True).start()
        threading.Thread(target=process_ai, daemon=True).start()
        threading.Thread(target=decision_loop, daemon=True).start()

        print("[SYSTEM] Started successfully.")

    except OSError as e:
        st.error(f"Socket bind failed: {e}")
        print(f"[SYSTEM ERROR] {e}")


start_background_system()

# =========================================================
# UI
# =========================================================
st.title("Adaptive Round Robin Traffic Control System")

with state["lock"]:
    current_lane = state["current_lane"]
    current_mode = state["current_mode"]
    pi_connected = state["pi_connected"]
    time_left = max(0, int(state["green_end_time"] - time.time()))
    lane_counts = state["lane_counts"].copy()
    lane_density = state["lane_density"].copy()
    emergency_lanes = state["emergency_lanes"].copy()
    starvation = state["starvation"].copy()
    lane_frames = state["lane_frames"].copy()
    current_green_time = state["current_green_time"]
    consecutive_wins = state["consecutive_wins"]

top1, top2, top3, top4 = st.columns(4)
top1.metric("Current Green Lane", current_lane if current_lane else "None")
top2.metric("Mode", current_mode)
top3.metric("Green Time Left", f"{time_left}s")
top4.metric("Pi Status", "Connected" if pi_connected else "Waiting")

m1, m2 = st.columns(2)
m1.metric("Current Green Duration", f"{current_green_time}s")
m2.metric("Consecutive Wins", f"{consecutive_wins}")

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    st.subheader("Lane 1")
    frame1 = lane_frames["Lane_1"]
    if frame1 is None:
        blank = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.putText(blank, "Lane_1 waiting...", (70, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        st.image(blank, channels="BGR", width=300)
    else:
        st.image(frame1, channels="BGR", width=300)
    st.caption(
        f"Count: {lane_counts['Lane_1']} | "
        f"Density: {lane_density['Lane_1']:.1f} | "
        f"Starvation: {starvation['Lane_1']} | "
        f"Emergency: {emergency_lanes['Lane_1']}"
    )

    st.subheader("Lane 3")
    frame3 = lane_frames["Lane_3"]
    if frame3 is None:
        blank = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.putText(blank, "Lane_3 waiting...", (70, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        st.image(blank, channels="BGR", width=300)
    else:
        st.image(frame3, channels="BGR", width=300)
    st.caption(
        f"Count: {lane_counts['Lane_3']} | "
        f"Density: {lane_density['Lane_3']:.1f} | "
        f"Starvation: {starvation['Lane_3']} | "
        f"Emergency: {emergency_lanes['Lane_3']}"
    )

with c2:
    st.subheader("Lane 2")
    frame2 = lane_frames["Lane_2"]
    if frame2 is None:
        blank = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.putText(blank, "Lane_2 waiting...", (70, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        st.image(blank, channels="BGR", width=300)
    else:
        st.image(frame2, channels="BGR", width=300)
    st.caption(
        f"Count: {lane_counts['Lane_2']} | "
        f"Density: {lane_density['Lane_2']:.1f} | "
        f"Starvation: {starvation['Lane_2']} | "
        f"Emergency: {emergency_lanes['Lane_2']}"
    )

    st.subheader("Lane 4")
    frame4 = lane_frames["Lane_4"]
    if frame4 is None:
        blank = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.putText(blank, "Lane_4 waiting...", (70, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        st.image(blank, channels="BGR", width=300)
    else:
        st.image(frame4, channels="BGR", width=300)
    st.caption(
        f"Count: {lane_counts['Lane_4']} | "
        f"Density: {lane_density['Lane_4']:.1f} | "
        f"Starvation: {starvation['Lane_4']} | "
        f"Emergency: {emergency_lanes['Lane_4']}"
    )

st.markdown("---")
st.subheader("Lane Summary")

summary_data = []
for lane in LANE_ORDER:
    summary_data.append({
        "Lane": lane,
        "Vehicle Count": lane_counts[lane],
        "Weighted Density": round(lane_density[lane], 2),
        "Starvation": starvation[lane],
        "Emergency": emergency_lanes[lane],
        "Current Green": lane == current_lane,
    })

st.dataframe(summary_data, use_container_width=True)

time.sleep(0.5)
st.rerun()
