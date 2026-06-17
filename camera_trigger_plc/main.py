import cv2
import time
import os
import socket
import logging
from pathlib import Path
from datetime import datetime
from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException

# ─── Logging Setup ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# ─── PLC / Modbus TCP Configuration ─────────────────────────────────────────
PLC_IP           = '192.168.1.124'   # H40S2T-E Ethernet IP — update to match your network
PLC_PORT         = 502              # Standard Modbus TCP port
SLAVE_ID         = 1                # Haiwell default slave/unit ID

# BRP100-DDT wired to PLC Digital Input X0
# Haiwell Modbus address for X0 (Discrete Input) = 0x0000 → address 0
# Function Code 02 — Read Discrete Inputs
SENSOR_DI_ADDRESS = 0               # X0 = address 0 (0-based, Haiwell addressing from 0)

POLL_INTERVAL_S  = 0.05            # 50 ms polling interval

# ─── Camera Configuration ────────────────────────────────────────────────────
# Set this to a local device index (for example 0) or to an RTSP/HTTP URL
# for an IP camera, such as:
# CAMERA_SOURCE = 'rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101'
CAMERA_SOURCE    = "http://192.168.1.196:8080/video"
IMAGE_SAVE_DIR   = './captured_images'
IMAGE_PREFIX     = 'bottle'
IMAGE_FORMAT     = '.jpg'
# ─── ML Model Configuration ─────────────────────────────────────────────────
# Set this to your trained model path once you know the exact file location.
# Examples: .onnx, .pt, .pth, .h5, .keras, .joblib, .pkl
ML_MODEL_PATH    = r"C:\Users\Pc\Desktop\chandira\chandira\cap_detector_best.pt"  # <- replace with the real model file path
# IMPORTANT: keep these labels in the same order as your training classes.
# If your model uses class index 0 = cap_left, 1 = cap_right, 2 = no_cap,
# then this list must match exactly.
ML_MODEL_LABELS  = ["cap_left", "cap_right", "no_cap"]
ML_MODEL_SIZE    = (224, 224)
# ─── Trigger Logic ───────────────────────────────────────────────────────────
DEBOUNCE_COUNT   = 3                # Consecutive HIGH reads to confirm bottle presence
COOLDOWN_S       = 1.5             # Seconds before re-enabling trigger


# ─── PLC Connection ──────────────────────────────────────────────────────────
def test_tcp_reachability(ip: str, port: int) -> None:
    """Run a quick raw TCP check to give clearer diagnostics."""
    try:
        info = socket.getaddrinfo(ip, port, proto=socket.IPPROTO_TCP)
        logger.info(f"Resolved PLC address for {ip}:{port} -> {info[0][4]}")
    except socket.gaierror as e:
        logger.warning(f"Could not resolve PLC host {ip}: {e}")

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)
        sock.connect((ip, port))
        logger.info(f"TCP reachability check succeeded for {ip}:{port}")
    except OSError as e:
        logger.error(f"TCP reachability check failed for {ip}:{port} -> {e}")
        raise
    finally:
        try:
            sock.close()
        except Exception:
            pass


def connect_plc(ip: str, port: int) -> ModbusTcpClient:
    """Connect to Haiwell H40S2T-E via Modbus TCP."""
    try:
        test_tcp_reachability(ip, port)
        client = ModbusTcpClient(host=ip, port=port, timeout=3)
        connected = client.connect()

        if connected:
            logger.info(f"Modbus TCP connected → {ip}:{port}")
            return client

        raise ConnectionError(
            f"Pymodbus reported connection failure for {ip}:{port}. "
            f"Check that the PLC is powered on, reachable on the network, and has Modbus TCP enabled."
        )

    except Exception as e:
        logger.error(f"Connection to ({ip}, {port}) failed: {e}")
        raise


def load_model():
    """
    Load the trained model once at startup.
    Supports common model formats when the required library is available.
    Returns None when no model path is configured.
    """
    if not ML_MODEL_PATH:
        logger.info("ML model path is not configured; skipping inference.")
        return None

    model_path = Path(ML_MODEL_PATH)
    if not model_path.exists():
        logger.warning(f"ML model file not found: {model_path}")
        return None

    suffix = model_path.suffix.lower()

    try:
        if suffix == '.onnx':
            model = cv2.dnn.readNetFromONNX(str(model_path))
            logger.info(f"Loaded ONNX model from {model_path}")
            return {"type": "onnx", "model": model, "labels": ML_MODEL_LABELS}

        if suffix in ('.pt', '.pth'):
            import torch
            model = torch.load(str(model_path), map_location='cpu')
            model.eval()
            logger.info(f"Loaded PyTorch model from {model_path}")
            return {"type": "torch", "model": model, "labels": ML_MODEL_LABELS}

        if suffix in ('.h5', '.keras'):
            import tensorflow as tf
            model = tf.keras.models.load_model(str(model_path))
            logger.info(f"Loaded Keras/TensorFlow model from {model_path}")
            return {"type": "keras", "model": model, "labels": ML_MODEL_LABELS}

        if suffix in ('.joblib', '.pkl'):
            import joblib
            model = joblib.load(str(model_path))
            logger.info(f"Loaded joblib/pickle model from {model_path}")
            return {"type": "joblib", "model": model, "labels": ML_MODEL_LABELS}

        logger.warning(
            f"Unsupported model extension '{suffix}'. "
            f"Please use .onnx, .pt, .pth, .h5, .keras, .joblib, or .pkl."
        )
        return None

    except Exception as e:
        logger.error(f"Failed to load model from {model_path}: {e}")
        return None


def preprocess_image(image: cv2.Mat) -> cv2.Mat:
    """Resize and normalize image for common ML inference workflows."""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, ML_MODEL_SIZE)
    image = image.astype('float32')
    image = image / 255.0
    return image


def predict_bottle_orientation(model_info, image: cv2.Mat) -> str:
    """Run inference on one image and return a label string."""
    if model_info is None:
        return "unknown"

    model_type = model_info.get("type")
    model = model_info.get("model")
    labels = model_info.get("labels", [])

    try:
        if model_type == "onnx":
            blob = cv2.dnn.blobFromImage(
                image,
                scalefactor=1.0,
                size=ML_MODEL_SIZE,
                swapRB=True,
                crop=False
            )
            model.setInput(blob)
            outputs = model.forward()
            if outputs.ndim > 1:
                outputs = outputs[0]
            index = int(outputs.argmax())
            return labels[index] if index < len(labels) else str(index)

        if model_type == "torch":
            import torch
            with torch.no_grad():
                tensor = torch.tensor(preprocess_image(image)).permute(2, 0, 1).unsqueeze(0)
                outputs = model(tensor)
                if hasattr(outputs, "logits"):
                    outputs = outputs.logits
                probs = outputs.softmax(dim=1) if hasattr(outputs, "softmax") else outputs
                index = int(probs.argmax(dim=1).item())
                return labels[index] if index < len(labels) else str(index)

        if model_type == "keras":
            import numpy as np
            batch = np.expand_dims(preprocess_image(image), axis=0)
            outputs = model.predict(batch, verbose=0)
            index = int(outputs[0].argmax())
            return labels[index] if index < len(labels) else str(index)

        if model_type == "joblib":
            import numpy as np
            batch = np.asarray(preprocess_image(image)).reshape(1, -1)
            outputs = model.predict(batch)
            label = outputs[0] if hasattr(outputs, 'tolist') else outputs
            return str(label)

        return "unknown"

    except Exception as e:
        logger.error(f"Inference error: {e}")
        return "unknown"


def predict_orientation_from_file(model_info, image_path: str) -> str:
    """Load image from disk and classify its orientation."""
    img = cv2.imread(image_path)
    if img is None:
        logger.warning(f"Could not read image for inference: {image_path}")
        return "unknown"
    return predict_bottle_orientation(model_info, img)


# ─── Sensor Read ─────────────────────────────────────────────────────────────
def read_sensor(client: ModbusTcpClient) -> bool:
    """
    Read BRP100-DDT sensor state from PLC Digital Input X0.
    Uses Modbus Function Code 02 — Read Discrete Inputs.
    Returns True if bottle detected (input HIGH / sensor active).

    Haiwell DI address mapping:
        X0  → Discrete Input address 0
        X1  → address 1
        X2  → address 2  ... and so on
    Adjust SENSOR_DI_ADDRESS above if BRP100-DDT is wired to a different input (e.g., X1 → address 1).
    """
    try:
        result = client.read_discrete_inputs(
            address=SENSOR_DI_ADDRESS,
            count=1,
            device_id=SLAVE_ID
        )
        if result.isError():
            logger.warning(f"Modbus read error: {result}")
            return False
        return bool(result.bits[0])

    except ModbusException as e:
        logger.error(f"ModbusException during sensor read: {e}")
        return False
    except Exception as e:
        logger.error(f"Unexpected read error: {e}")
        return False


# ─── Camera Init ─────────────────────────────────────────────────────────────
def initialize_camera(source: int | str) -> cv2.VideoCapture:
    """Open either a local webcam or an IP camera stream."""
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        source_label = f"index {source}"
    else:
        cap = cv2.VideoCapture(source)
        source_label = f"URL {source}"

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera source {source_label}. "
            f"Check the device index, camera URL, network access, and authentication."
        )

    # Reduce stale-frame delay for IP/web cameras.
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    logger.info(f"Camera initialized → {source_label}")
    return cap


# ─── Image Capture ───────────────────────────────────────────────────────────
def capture_image(cap: cv2.VideoCapture, save_dir: str, prefix: str, fmt: str) -> str:
    """
    Flush stale buffer frames then capture a fresh frame.
    Returns saved filepath, or empty string on failure.
    """
    # Drop old buffered frames to reduce lag from IP cameras.
    for _ in range(5):
        cap.grab()

    ret, frame = cap.read()
    if not ret or frame is None:
        # Try one or two more reads in case the first read was stale.
        for _ in range(2):
            ret, frame = cap.read()
            if ret and frame is not None:
                break

    if not ret or frame is None:
        logger.error("Capture failed — no frame returned from camera.")
        return ""

    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    filename  = f"{prefix}_{timestamp}{fmt}"
    filepath  = os.path.join(save_dir, filename)
    cv2.imwrite(filepath, frame)
    logger.info(f"Image saved → {filepath}")
    return filepath


# ─── Main Detection Loop ─────────────────────────────────────────────────────
def run_detection_loop(
    plc_client: ModbusTcpClient,
    cap: cv2.VideoCapture,
    model_info
):
    """
    Polling loop:
      1. Poll PLC discrete input X0 (BRP100-DDT output) via Modbus TCP FC02.
      2. Debounce — require DEBOUNCE_COUNT consecutive HIGH reads.
      3. Confirmed presence → capture image and run inference if a model is loaded.
      4. Cooldown to prevent multiple triggers per bottle.
    """
    logger.info("Detection loop running. Press Ctrl+C to stop.")

    debounce_counter = 0
    in_cooldown      = False
    cooldown_start   = 0.0

    while True:
        try:
            current_time = time.time()

            # ── Cooldown phase ───────────────────────────────────────────────
            if in_cooldown:
                if (current_time - cooldown_start) >= COOLDOWN_S:
                    in_cooldown      = False
                    debounce_counter = 0
                    logger.debug("Cooldown complete — ready for next bottle.")
                else:
                    time.sleep(POLL_INTERVAL_S)
                    continue

            # ── Poll sensor via Modbus TCP ───────────────────────────────────
            sensor_high = read_sensor(plc_client)

            if sensor_high:
                debounce_counter += 1
                logger.debug(f"Sensor HIGH → debounce {debounce_counter}/{DEBOUNCE_COUNT}")

                if debounce_counter >= DEBOUNCE_COUNT:
                    logger.info("Bottle confirmed — triggering camera.")
                    filepath = capture_image(
                        cap, IMAGE_SAVE_DIR, IMAGE_PREFIX, IMAGE_FORMAT
                    )
                    if filepath:
                        orientation = predict_orientation_from_file(model_info, filepath)
                        logger.info(
                            f"Image captured → {filepath} | predicted orientation: {orientation}"
                        )

                    in_cooldown    = True
                    cooldown_start = time.time()
            else:
                debounce_counter = 0  # Reset on LOW signal

            time.sleep(POLL_INTERVAL_S)

        except KeyboardInterrupt:
            logger.info("Detection loop stopped by user.")
            break

        except Exception as e:
            logger.error(f"Loop error: {e} — retrying in 1 s.")
            time.sleep(1.0)


# ─── Entry Point ─────────────────────────────────────────────────────────────
def main():
    plc_client = None
    cap        = None
    model_info = load_model()

    try:
        plc_client = connect_plc(PLC_IP, PLC_PORT)
        cap        = initialize_camera(CAMERA_SOURCE)
        run_detection_loop(plc_client, cap, model_info)

    except Exception as e:
        logger.error(f"Fatal error: {e}")

    finally:
        if cap and cap.isOpened():
            cap.release()
            logger.info("Camera released.")
        if plc_client:
            plc_client.close()
            logger.info("Modbus TCP connection closed.")


if __name__ == '__main__':
    main()