import cv2
import mediapipe as mp
import math
import os

NOMBRE_VIDEO_ENTRADA = 'VIDEO.mov' 
NOMBRE_VIDEO_SALIDA = 'EmpatIA_Resultado.mp4'

mp_drawing = mp.solutions.drawing_utils
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def calcular_distancia(p1, p2):
    return int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

def analizar_emocion(frame, face_landmarks):
    h, w, _ = frame.shape
    frame_out = frame.copy()

    mesh_points = [(int(pt.x * w), int(pt.y * h)) for pt in face_landmarks.landmark]

    l_eye_top, l_eye_bottom = mesh_points[159], mesh_points[145]
    r_eye_top, r_eye_bottom = mesh_points[386], mesh_points[374]
    
    mouth_left, mouth_right = mesh_points[78], mesh_points[308]
    lip_top, lip_bottom = mesh_points[13], mesh_points[14]

    eye_height_l = calcular_distancia(l_eye_top, l_eye_bottom)
    eye_height_r = calcular_distancia(r_eye_top, r_eye_bottom)
    avg_eye_open = (eye_height_l + eye_height_r) / 2

    mouth_width = calcular_distancia(mouth_left, mouth_right)
    mouth_open = calcular_distancia(lip_top, lip_bottom)

    detected_emotion = ""

    if avg_eye_open < 18 and mouth_width < 90 and mouth_open < 5:
        detected_emotion = 'Enfadado'
    elif mouth_width > 100 and mouth_open < 15:
        detected_emotion = 'Feliz'
    elif avg_eye_open > 20 and mouth_open > 25:
        detected_emotion = 'Asombrado'
    elif 80 < mouth_width < 95 and mouth_open < 5:
        detected_emotion = 'Triste'

    if detected_emotion:
        font = cv2.FONT_HERSHEY_TRIPLEX
        font_scale = 1.5
        font_thickness = 2
        color_texto = (255, 255, 255)
        color_fondo = (0, 0, 0)

        (text_width, text_height), baseline = cv2.getTextSize(detected_emotion, font, font_scale, font_thickness)

        text_x = (w - text_width) // 2
        text_y = h - 50

        cv2.rectangle(frame_out, 
                      (text_x - 10, text_y - text_height - 10),
                      (text_x + text_width + 10, text_y + baseline + 10),
                      color_fondo, 
                      -1)

        cv2.putText(frame_out, detected_emotion, (text_x, text_y),
                    font, font_scale, color_texto, font_thickness, cv2.LINE_AA)
    return frame_out

def main():
    if not os.path.exists(NOMBRE_VIDEO_ENTRADA):
        print(f"Error: No se encuentra el archivo '{NOMBRE_VIDEO_ENTRADA}' en la carpeta.")
        return

    cap = cv2.VideoCapture(NOMBRE_VIDEO_ENTRADA)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(NOMBRE_VIDEO_SALIDA, fourcc, fps, (width, height))

    print(f"Procesando video... Presiona 'q' para salir antes.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            final_frame = analizar_emocion(frame, results.multi_face_landmarks[0])
        else:
            final_frame = frame

        video_writer.write(final_frame)
        cv2.imshow('EmpatIA - Vista Previa', final_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
    print(f"Proceso finalizado. Video guardado como: {NOMBRE_VIDEO_SALIDA}")

if __name__ == "__main__":
    main()


#  Cabe mencionar que, para la ejecución del codigo funcionase fuera de Google Colab,
#  tuve que realizar una configuración específica en mi equipo local.
#  Al descubrir que las librerías de visión artificial requeridas no eran compatibles con mi versión actual de Python (3.14),
#  procedí a instalar Python 3.11 y a encapsular las dependencias dentro de un entorno virtual (venv).
#  Esto aseguró que el proyecto funcionara de manera aislada y correcta, 
# replicando las condiciones necesarias para que OpenCV y MediaPipe funcionasen.
