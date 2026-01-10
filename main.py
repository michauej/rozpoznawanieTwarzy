import cv2
import mediapipe as mp
import numpy as np
import time
import os
from pythonosc import udp_client

# --- KONFIGURACJA ---
UDP_IP = "127.0.0.1"
UDP_PORT = 8000
# ZMIEŃ ŚCIEŻKĘ NA SWOJĄ:
MODEL_PATH = "C:\\Users\\oliwi\\Desktop\\ISA\\Grafika\\rozpoznawanieTwarzy\\face_landmarker.task"

# Współczynnik wygładzania (0.1 = duży lag/płynnie, 0.9 = szybko/drgania)
SMOOTHING_FACTOR = 0.3 

# --- SETUP OSC ---
client = udp_client.SimpleUDPClient(UDP_IP, UDP_PORT)

# --- MEDIA PIPE & PnP SETUP ---
# Punkty charakterystyczne twarzy (Nos, Oczy, Usta, Broda)
FACE_POINTS = [1, 33, 263, 61, 291, 152]

# Model 3D twarzy (w milimetrach)
OBJECT_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),             # Nos
    (-225.0, 170.0, -135.0),     # Lewe oko
    (225.0, 170.0, -135.0),      # Prawe oko
    (-150.0, -150.0, -125.0),    # Lewe usta
    (150.0, -150.0, -125.0),     # Prawe usta
    (0.0, -330.0, -65.0)         # Broda
], dtype="float64")

DIST_COEFFS = np.zeros((4, 1))

def run_tracker():
    if not os.path.exists(MODEL_PATH):
        print(f"BŁĄD: Nie znaleziono pliku modelu: {MODEL_PATH}")
        return

    # Inicjalizacja MediaPipe
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    # Zmienne do wygładzania
    prev_x, prev_y, prev_z = 0, 0, 0

    with FaceLandmarker.create_from_options(options) as landmarker:
        print("Tracker uruchomiony. Naciśnij 'q' aby wyjść.")
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break

            h, w, _ = frame.shape
            
            # Macierz kamery (przybliżona)
            focal_length = w
            camera_matrix = np.array([
                [focal_length, 0, w / 2],
                [0, focal_length, h / 2],
                [0, 0, 1]
            ], dtype="double")

            # Detekcja
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                
                # Pobierz współrzędne 2D kluczowych punktów
                image_points = np.array([
                    (landmarks[i].x * w, landmarks[i].y * h) for i in FACE_POINTS
                ], dtype="double")

                # Oblicz pozycję głowy (SolvePnP)
                success_pnp, _, tvec = cv2.solvePnP(OBJECT_POINTS_3D, image_points, camera_matrix, DIST_COEFFS)

                if success_pnp:
                    # 1. Pobierz surowe dane (w mm) i zamień na cm (/10)
                    # Uwaga: tvec[0] to X, tvec[1] to Y, tvec[2] to Z
                    raw_x = tvec[0][0] / 10.0
                    raw_y = tvec[1][0] / 10.0
                    raw_z = tvec[2][0] / 10.0

                    # 2. Mapowanie na układ ekranu:
                    # X: Ruch w lewo/prawo (OpenCV X jest OK, ale czasem trzeba odwrócić znak w zależności od kamery)
                    # Y: Ruch w górę/dół (OpenCV Y rośnie w dół, więc odwracamy znak dla Unreal)
                    # Z: Odległość (OpenCV Z jest OK)
                    
                    target_x = raw_x
                    target_y = -raw_y  # Odwracamy Y (żeby góra była górą)
                    target_z = raw_z

                    # 3. Wygładzanie (Linear Interpolation)
                    prev_x = (SMOOTHING_FACTOR * target_x) + ((1 - SMOOTHING_FACTOR) * prev_x)
                    prev_y = (SMOOTHING_FACTOR * target_y) + ((1 - SMOOTHING_FACTOR) * prev_y)
                    prev_z = (SMOOTHING_FACTOR * target_z) + ((1 - SMOOTHING_FACTOR) * prev_z)

                    # 4. Wyślij do Unreal Engine
                    client.send_message("/head/pos", [float(prev_x), float(prev_y), float(prev_z)])

                    # Wizualizacja na ekranie
                    cv2.putText(frame, f"X: {prev_x:.1f} cm", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Y: {prev_y:.1f} cm", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(frame, f"Z: {prev_z:.1f} cm", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Head Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_tracker()