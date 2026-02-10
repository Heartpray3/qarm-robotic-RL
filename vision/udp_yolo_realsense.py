import os
import socket 
import struct
import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO
import pyrealsense2 as rs

# -----------------------------------------------------------------
# VARIABLES À CONFIGURER
# -----------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "my_model.pt")
USER_RESOLUTION = "1920x1080"  
MIN_CONFIDENCE = 0.7

# --- Configuration UDP ---
UDP_IP = "127.0.0.1"
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(f"Envoi des données UDP vers {UDP_IP}:{UDP_PORT}")
# ---------------------------------

# --- Chargement du modèle YOLO  ---
if not os.path.exists(MODEL_PATH):
    print(f"ERREUR: Le fichier modèle n'a pas été trouvé à : {MODEL_PATH}")
    sys.exit(0)

model = YOLO(MODEL_PATH, task='detect')
labels = model.names
print("Modèle YOLO chargé.")
# ---------------------------------

# --- (RealSense D415) ---
print("Initialisation de la caméra RealSense D415...")
pipeline = rs.pipeline()
config = rs.config()

resW, resH = 0, 0
if USER_RESOLUTION:
    try:
        resW, resH = map(int, USER_RESOLUTION.split('x'))
    except ValueError:
        print(f"ERREUR: Format de USER_RESOLUTION incorrect. Doit être 'LargeurxHauteur'.")
        sys.exit(0)
else:
    resW, resH = 640, 480 
    print(f"AVERTISSEMENT: USER_RESOLUTION non définie. Utilisation de {resW}x{resH}.")

try:
    print(f"Tentative de démarrage du flux couleur {resW}x{resH} @ 30fps...")
    config.enable_stream(rs.stream.color, resW, resH, rs.format.bgr8, 30)
except RuntimeError as e:
    print(f"ERREUR: Échec de la configuration {resW}x{resH}. {e}")
    print("Vérifiez si la caméra est branchée en USB 3.0.")
    print("Tentative avec une résolution inférieure (1280x720)...")
    try:
        resW, resH = 1280, 720
        config.enable_stream(rs.stream.color, resW, resH, rs.format.bgr8, 30)
    except Exception as e2:
        print(f"ERREUR FATALE: Impossible de démarrer le flux RealSense. {e2}")
        sys.exit(0)
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
print("[INFO] Démarrage du pipeline RealSense...")
pipeline.start(config)
print("Pipeline démarré. En attente des premières images...")
# --- FIN DE L'INITIALISATION REALSENSE ---

# ... (Variables pour FPS et couleurs de BBox - OK) ...
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
               (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]
frame_rate_buffer = []
fps_avg_len = 100
avg_frame_rate = 0

print("\nAppuyez sur 'q' pour quitter.")
print("-" * 30)

# Boucle d'inférence principale
try:
    while True:
        t_start = time.perf_counter()

        # ---  Obtenir l'image depuis RealSense ---
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        align = rs.align(rs.stream.color)
        aligned_frames = align.process(frames)
        aligned_depth_frame = aligned_frames.get_depth_frame()
        aligned_color_frame = aligned_frames.get_color_frame()
        intr = aligned_color_frame.profile.as_video_stream_profile().intrinsics
    
        if not color_frame:
            print("Frame manquée, on continue...")
            continue

        # Convertir l'image RealSense en tableau NumPy (pour OpenCV)
        frame = np.asanyarray(color_frame.get_data())

        #boucle principale
        results = model(frame, verbose=False)
        detections = results[0].boxes
        object_count = 0
        
        data_to_send = [0, 0, 0, 0] # xmin, ymin, largeur, hauteur

        for i in range(len(detections)):
            conf = detections[i].conf.item()
            if conf > MIN_CONFIDENCE:
                xyxy_tensor = detections[i].xyxy.cpu()
                xyxy = xyxy_tensor.numpy().squeeze()
                xmin, ymin, xmax, ymax = xyxy.astype(int)
                classidx = int(detections[i].cls.item())
                classname = labels[classidx]

                largeur = xmax - xmin
                hauteur = ymax - ymin
                
                # print(f"Classe: {classname} | (x,y): ({xmin},{ymin}) | (w,h): ({largeur},{hauteur})")
                
                if object_count == 0: # Ne prend que le premier objet
                    data_to_send = [xmin, ymin, largeur, hauteur]

                # ... (Dessin des boîtes ) ...
                color = bbox_colors[classidx % 10]
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
                label = f'{classname}: {int(conf*100)}%'
                labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                label_ymin = max(ymin, labelSize[1] + 10)
                cv2.rectangle(frame, (xmin, label_ymin - labelSize[1] - 10), 
                              (xmin + labelSize[0], label_ymin + baseLine - 10), color, cv2.FILLED)
                cv2.putText(frame, label, (xmin, label_ymin - 7), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                object_count += 1
                u = int(xmin + largeur/2)
                v = int(ymin + hauteur/2)
                pixel_align_distance_in_meters = aligned_depth_frame.get_distance(u,v)
                point_3d = rs.rs2_deproject_pixel_to_point(intr, [u, v], pixel_align_distance_in_meters)
                print(f"Pixel: ({u}, {v}) -> {pixel_align_distance_in_meters:.3f}m -> 3D: {point_3d}")
                print("align", pixel_align_distance_in_meters)
                #test = aligned_frames.rs2_deproject_pixel_to_point(rs.stream.color, [640,480], {int(xmin + largeur/2),int(ymin + hauteur/2)}, pixel_align_distance_in_meters)
        # --- Envoi UDP ---
        try:
            message_bytes = struct.pack('fff', point_3d[0], point_3d[1], point_3d[2])
            #message_bytes = struct.pack('ffff', data_to_send[0], data_to_send[1], data_to_send[2], data_to_send[3])
            sock.sendto(message_bytes, (UDP_IP, UDP_PORT))
        except Exception as e:
            print(f"Erreur UDP : {e}")
        # ----------------------------------------------------

        # ... (Calcul FPS et affichage ) ...
        t_stop = time.perf_counter()
        frame_rate_calc = 1.0 / (t_stop - t_start)
        frame_rate_buffer.append(frame_rate_calc)
        if len(frame_rate_buffer) > fps_avg_len:
            frame_rate_buffer.pop(0)
        avg_frame_rate = np.mean(frame_rate_buffer)
        
        cv2.putText(frame, f'FPS: {avg_frame_rate:.2f}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        cv2.putText(frame, f'Objets: {object_count}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        cv2.imshow('Détection YOLO RealSense', frame)

        key = cv2.waitKey(5)
        if key == ord('q') or key == ord('Q'):
            break

finally:
    # --- Nettoyage propre ---
    print(f"\nFermeture... FPS moyen final: {avg_frame_rate:.2f}")
    print("Arrêt du pipeline RealSense...")
    pipeline.stop()  
    cv2.destroyAllWindows()
    sock.close() 
    print("Terminé.")