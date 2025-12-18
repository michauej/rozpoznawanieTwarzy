import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import numpy as np
import math
import socket
from pythonosc import udp_client

# --- UNREAL ENGINE COMMUNICATION SETUP ---
UDP_IP = "127.0.0.1"  # Lokalny adres IP (ten sam komputer)
UDP_PORT = 8000       # Numer portu (musi być taki sam w UE)

# Tworzenie gniazda UDP
try:
    client = udp_client.SimpleUDPClient("127.0.0.1", 8000)
    print(f"UDP Sender ready to send to {UDP_IP}:{UDP_PORT}")
except socket.error as e:
    print(f"Error creating socket: {e}")
    client = None

# --- 1. PnP CONSTANTS AND HELPER FUNCTIONS ---

# MediaPipe Face Landmark indices used for PnP
FACE_3D_MODEL_KEY_POINTS = [1, 33, 263, 61, 291, 152]

# The corresponding 3D canonical model coordinates (in millimeters)
OBJECT_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),  # Nose Tip (1)
    (-225.0, 170.0, -135.0),  # Left Eye Corner (33)
    (225.0, 170.0, -135.0),  # Right Eye Corner (263)
    (-150.0, -150.0, -125.0),  # Left Mouth Corner (61)
    (150.0, -150.0, -125.0),  # Right Mouth Corner (291)
    (0.0, -330.0, -65.0)  # Chin (152)
], dtype="float64")

# Assuming no lens distortion
DIST_COEFFS = np.zeros((4, 1))


def rotation_matrix_to_euler_angles(R):
    """
    Converts a 3x3 rotation matrix (R) into Euler angles (Pitch, Yaw, Roll) in degrees.
    """
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])  # Roll
        y = np.arctan2(-R[2, 0], sy)  # Pitch
        z = np.arctan2(R[1, 0], R[0, 0])  # Yaw
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])  # Roll
        y = np.arctan2(-R[2, 0], sy)  # Pitch
        z = 0  # Yaw

    pitch = np.degrees(y)
    yaw = np.degrees(z)
    roll = np.degrees(x)
    return pitch, yaw, roll


def get_landmark_coords(landmarks, width, height):
    """
    Converts normalized coordinates (x, y, z) to pixel coordinates (x_pix, y_pix, z_rel).
    """
    coords = []
    for lm in landmarks:
        x_px = int(lm.x * width)
        y_px = int(lm.y * height)
        z_rel = lm.z * width
        coords.append((x_px, y_px, z_rel))
    return coords


# --- 2. SYNCHRONOUS PROCESSING FUNCTION ---

def process_frame(frame, result):
    """
    Processes the MediaPipe result, runs PnP, and draws results on the frame.
    Returns the annotated frame.
    """
    img = frame.copy()
    h, w, _ = img.shape

    # Camera Intrinsics Setup
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    if result.face_landmarks:
        for face_landmarks in result.face_landmarks:
            pts = get_landmark_coords(face_landmarks, w, h)

            try:
                # Prepare 2D Image Points for PnP
                image_points_2d = np.array([
                    (pts[i][0], pts[i][1]) for i in FACE_3D_MODEL_KEY_POINTS
                ], dtype="double")
            except IndexError:
                continue

            # Solve PnP
            (success, rvec, tvec) = cv2.solvePnP(
                OBJECT_POINTS_3D,
                image_points_2d,
                camera_matrix,
                DIST_COEFFS,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                # Extract Angles (Pitch, Yaw, Roll)
                R, _ = cv2.Rodrigues(rvec)
                pitch, yaw, roll = rotation_matrix_to_euler_angles(R)

                # Get X, Y, Z Position and Nose Tip Coords
                X_pos, Y_pos, Z_pos = tvec[0, 0], tvec[1, 0], tvec[2, 0]
                # --- WYSYLANIE DANYCH UDP DO UNREAL ENGINE --- <-- TUTAJ
                if client:
                    # Pitch, Yaw, Roll, X_pos, Y_pos, Z_pos
                    data_string = f"{pitch:.4f},{yaw:.4f},{roll:.4f},{X_pos:.4f},{Y_pos:.4f},{Z_pos:.4f}"
                    
                    message = data_string.encode('utf-8')
                    try:
                        client.send_message("/camera/data", [
                            float(pitch), float(yaw), float(roll), 
                            float(X_pos), float(Y_pos), float(Z_pos)
                        ])
                    except Exception as e:
                        print(f"OSC send error: {e}")
                # --- KONIEC WYSYLANIA UDP ---

                # Display Text (Position)
                text_y_offset = 30
                Nose_x, Nose_y = int(image_points_2d[0][0]), int(image_points_2d[0][1])

                # Display Text (Position)
                text_y_offset = 30
                cv2.putText(img, f"X: {X_pos:.2f} mm", (10, text_y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0),
                            2)
                cv2.putText(img, f"Y: {Y_pos:.2f} mm", (10, text_y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)
                cv2.putText(img, f"Z: {Z_pos:.2f} mm", (10, text_y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)

                # Display Text (Angle)
                cv2.putText(img, f"Pitch: {pitch:.1f}", (Nose_x + 20, Nose_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 0, 0), 2)
                cv2.putText(img, f"Yaw: {yaw:.1f}", (Nose_x + 20, Nose_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 0, 0), 2)
                cv2.putText(img, f"Roll: {roll:.1f}", (Nose_x + 20, Nose_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 0, 0), 2)

                # Draw 3D projection axis (gaze direction)
                (nose_end_point2D, _) = cv2.projectPoints(
                    np.array([(0.0, 0.0, 1000.0)]), rvec, tvec, camera_matrix, DIST_COEFFS
                )
                p1 = (Nose_x, Nose_y)
                p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
                cv2.line(img, p1, p2, (255, 0, 255), 3)

            # Draw all face landmarks
            for (x, y, _) in pts:
                cv2.circle(img, (x, y), radius=1, color=(0, 255, 0), thickness=1)

    return img


# --- 3. MAIN EXECUTION FUNCTION (CORRECTED FOR VIDEO MODE) ---

def run_face_landmarker_on_camera(model_path: str, camera_id=0):
    """
    Runs real-time face landmark detection and pose estimation using the camera in synchronous VIDEO mode.
    """
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at '{model_path}'")
        return

    # --- LANDMARKER SETUP ---
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        # VisionRunningMode.VIDEO is correct for synchronous video processing
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # --- CAMERA LOOP ---
    # Using CAP_DSHOW for Windows stability
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(
            f"FATAL ERROR: Unable to open camera with ID {camera_id}. Try changing the camera_id or ensuring the camera is available.")
        return

    try:
        with FaceLandmarker.create_from_options(options) as landmarker:

            # --- FIX: Initialize and calculate timestamp increment ---
            timestamp_ms = 0
            # Get FPS or default to 30 FPS for timestamp calculation
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            ms_per_frame = int(1000 / fps)
            # --------------------------------------------------------

            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    print("Error: Unable to read frame from camera")
                    break

                # 1. Convert BGR (OpenCV) → RGB for MediaPipe
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # 2. SYNCHRONOUS Detection Call (FIXED)
                # Must use detect_for_video() with a timestamp in VIDEO mode
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                # Increment the timestamp for the next frame
                timestamp_ms += ms_per_frame

                # 3. Process Result and Draw on Frame
                annotated_frame = process_frame(frame, result)

                # 4. Display Frame and Check for Exit
                cv2.imshow("FaceLandmarker Pose Estimation", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Update this path to your actual model file!
    path_to_model = "C:\\Users\\oliwi\\Desktop\\ISA\\Grafika\\rozpoznawanieTwarzy\\face_landmarker.task"
    run_face_landmarker_on_camera(path_to_model, camera_id=0)