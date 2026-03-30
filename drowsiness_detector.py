import cv2
import dlib
import threading
from scipy.spatial import distance
import pygame
import time
import smtplib
from email.message import EmailMessage

# --- Constants ---
EYE_AR_THRESH = 0.25
EYE_AR_CLOSE_DURATION = 5.0  # seconds eyes closed triggers alert
EYE_ALERT_EMAIL_THRESHOLD = 2  # send email after 2 eye alerts
YAWN_THRESH = 0.6
YAWN_LIMIT = 4  # send email and alert every 4 yawns
ALARM_SOUND = r"C:\Users\lenovo\Downloads\python1\alarm.mp3"  # your alarm sound file

# --- Email Setup ---
EMAIL_ADDRESS = 'pravalikapriya89@gmail.com'
EMAIL_PASSWORD = 'oefdauxmzfgbunwm'
TO_EMAILS = ['projectw542@gmail.com']

# --- Global Variables ---
alarm_on = False
eye_closed_start = None
yawn_count = 0
last_yawn_time = time.time()
last_email_alert_yawn_count = 0
eye_alert_count = 0
eye_email_sent = False

# --- Initialize pygame alarm ---
pygame.mixer.init()
alarm_sound = pygame.mixer.Sound(ALARM_SOUND)

# --- Functions ---
def sound_alarm():
    global alarm_on
    if not alarm_on:
        alarm_sound.play(-1)  # Loop continuously
        alarm_on = True

def stop_alarm():
    global alarm_on
    if alarm_on:
        alarm_sound.stop()
        alarm_on = False

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[2], mouth[6])
    B = distance.euclidean(mouth[0], mouth[4])
    return A / B

def send_email(subject, content):
    try:
        msg = EmailMessage()
        msg['Subject'] = subject
        msg['From'] = EMAIL_ADDRESS
        msg['To'] = ', '.join(TO_EMAILS)
        msg.set_content(content)

        print(f"[DEBUG] Attempting to send email to: {TO_EMAILS}")
        print(f"[DEBUG] Email subject: {subject}")
        
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            print("[DEBUG] Attempting to login to Gmail SMTP...")
            smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            print("[DEBUG] Successfully logged in to Gmail SMTP")
            smtp.send_message(msg)
            print("[DEBUG] Email sent successfully")

        print(f"[INFO] Email alert sent: {subject}")
        return True
    except smtplib.SMTPAuthenticationError:
        print("[ERROR] Failed to authenticate with Gmail. Check your email credentials.")
        print("[ERROR] Make sure you've enabled 'Less secure app access' in your Gmail account settings.")
        return False
    except Exception as e:
        print(f"[ERROR] Failed to send email: {str(e)}")
        return False

def send_yawn_email():
    send_email(
        '⚠ Yawn Alert: Driver Showing Signs of Fatigue',
        "The driver has yawned multiple times, indicating possible fatigue.\n"
        "Please consider taking a break for safety."
    )

def send_eye_alert_email():
    send_email(
        '⚠ Drowsiness Alert: Driver Eye Closure Detected Multiple Times',
        "The driver has closed their eyes for extended periods multiple times.\n"
        "It's recommended to take a rest for safety."
    )

# --- Load models ---
print("[INFO] Loading facial landmark predictor...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))
MOUTH = list(range(60, 68))

# --- Start Video Capture ---
cap = cv2.VideoCapture(0)
time.sleep(1.0)

eye_alert_active = False  # If currently in an eye alert period
eye_closed = False        # If eyes currently closed below threshold
eye_alert_triggered = False  # To avoid multiple alerts during same eye closure

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    eye_alert_active = False
    yawn_alert_active = False

    for rect in rects:
        shape = predictor(gray, rect)
        shape_points = [(shape.part(i).x, shape.part(i).y) for i in range(68)]

        leftEye = [shape_points[i] for i in LEFT_EYE]
        rightEye = [shape_points[i] for i in RIGHT_EYE]
        mouth = [shape_points[i] for i in MOUTH]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        mar = mouth_aspect_ratio(mouth)

        for (x, y) in leftEye + rightEye + mouth:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # Eye drowsiness detection: monitor continuous eye closure
        if ear < EYE_AR_THRESH:
            if not eye_closed:
                eye_closed_start = time.time()
                eye_closed = True
                eye_alert_triggered = False  # Reset alert trigger on new closure

            else:
                # Check duration of closure
                if (time.time() - eye_closed_start) > EYE_AR_CLOSE_DURATION:
                    if not eye_alert_triggered:
                        eye_alert_count += 1
                        eye_alert_triggered = True
                        print(f"[DEBUG] Eye alert count incremented: {eye_alert_count}")
                    eye_alert_active = True

        else:
            # Eyes are open now
            eye_closed = False
            eye_closed_start = None
            eye_alert_triggered = False

        # Yawn detection
        if mar > YAWN_THRESH:
            if time.time() - last_yawn_time > 1.5:
                yawn_count += 1
                last_yawn_time = time.time()
                print(f"[DEBUG] Yawn #{yawn_count}")

        # Yawn alert email & alarm every 4 yawns
        if yawn_count >= last_email_alert_yawn_count + YAWN_LIMIT:
            yawn_alert_active = True
            last_email_alert_yawn_count += YAWN_LIMIT
            threading.Thread(target=send_yawn_email, daemon=True).start()
            cv2.putText(frame, "YAWN ALERT!", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(frame, "Please take a 10-20 min rest!", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Send email if eye alert count >= 2 and email not sent yet
        if eye_alert_count >= EYE_ALERT_EMAIL_THRESHOLD and not eye_email_sent:
            threading.Thread(target=send_eye_alert_email, daemon=True).start()
            eye_email_sent = True

        # Reset yawn count if no yawns for 10 seconds
        if time.time() - last_yawn_time > 10:
            yawn_count = 0
            last_email_alert_yawn_count = 0

        # Reset eye alert count and email sent if no eye alert for 30 seconds
        if not eye_alert_active:
            if eye_alert_count > 0:
                if time.time() - last_yawn_time > 30:
                    eye_alert_count = 0
                    eye_email_sent = False

        # Display info
        cv2.putText(frame, f"Yawns: {yawn_count}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"EAR: {ear:.3f}", (500, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Eye Alerts: {eye_alert_count}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Manage alarm sound
    if eye_alert_active or yawn_alert_active:
        if not alarm_on:
            threading.Thread(target=sound_alarm, daemon=True).start()
    else:
        stop_alarm()

    cv2.imshow("Driver Drowsiness and Yawn Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
