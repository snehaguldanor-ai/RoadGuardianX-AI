from ultralytics import YOLO
import cv2
import pyttsx3
import yagmail
import os
import time
from datetime import datetime

# -----------------------------
# RoadGuardian AI
# Smart Traffic Monitoring System
# -----------------------------

# Voice Alert System
voice_engine = pyttsx3.init()

# Email Configuration
my_email = "roadguardianai@gmail.com"
app_key = "your_app_password"

# Demo receiver mail
control_room_email = "yourmail@gmail.com"

mailer = yagmail.SMTP(my_email, app_key)

# Load YOLOv8 Model
traffic_model = YOLO("yolov8n.pt")

# Open CCTV / Traffic Video
video = cv2.VideoCapture("videos/traffic.mp4")

# Create folder for storing evidence
os.makedirs("screenshots", exist_ok=True)

# Timer for repeated alerts
last_alert_time = 0

while video.isOpened():

    success, frame = video.read()

    if not success:
        print("Traffic video completed")
        break

    # AI Detection
    detection_results = traffic_model(frame)

    # Draw detections
    output_frame = detection_results[0].plot()

    total_vehicles = 0
    total_people = 0

    # COCO classes
    for detected_box in detection_results[0].boxes:

        object_class = int(detected_box.cls[0])

        # Person
        if object_class == 0:
            total_people += 1

        # Vehicle classes
        if object_class in [2, 3, 5, 7]:
            total_vehicles += 1

    # Traffic intelligence score
    danger_score = (total_vehicles * 2) + (total_people * 3)

    # Traffic density
    if total_vehicles < 5:
        traffic_status = "LOW TRAFFIC"

    elif total_vehicles < 15:
        traffic_status = "MEDIUM TRAFFIC"

    else:
        traffic_status = "HEAVY TRAFFIC"

    # Risk prediction
    if danger_score < 20:

        alert_level = "LOW RISK"
        display_color = (0, 255, 0)

    elif danger_score < 40:

        alert_level = "MEDIUM RISK"
        display_color = (0, 255, 255)

    else:

        alert_level = "HIGH RISK"
        display_color = (0, 0, 255)

        # Save evidence image
        current_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        image_path = f"screenshots/highrisk_{current_stamp}.jpg"

        cv2.imwrite(image_path, output_frame)

        # Repeat alert every 5 seconds
        current_time = time.time()

        if current_time - last_alert_time > 5:

            # Voice warning
            voice_engine.say(
                "Warning. Dangerous traffic condition detected."
            )

            voice_engine.runAndWait()

            # Send emergency mail
            mail_subject = "RoadGuardian AI - Emergency Traffic Alert"

            mail_content = f"""
RoadGuardian AI detected a high-risk traffic situation.

Alert Level : HIGH RISK
Vehicle Count : {total_vehicles}
People Count : {total_people}
Traffic Density : {traffic_status}
Time : {current_stamp}

Evidence image attached.
"""

            mailer.send(
                to=control_room_email,
                subject=mail_subject,
                contents=mail_content,
                attachments=image_path
            )

            print("Emergency notification sent")

            last_alert_time = current_time

    # Dashboard UI
    cv2.putText(
        output_frame,
        f"Vehicles : {total_vehicles}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        3
    )

    cv2.putText(
        output_frame,
        f"People : {total_people}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        3
    )

    cv2.putText(
        output_frame,
        f"Traffic : {traffic_status}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        3
    )

    cv2.putText(
        output_frame,
        f"Risk Score : {danger_score}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        display_color,
        3
    )

    cv2.putText(
        output_frame,
        f"Alert Level : {alert_level}",
        (20, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        display_color,
        3
    )

    # Emergency banner
    if alert_level == "HIGH RISK":

        cv2.putText(
            output_frame,
            "EMERGENCY TRAFFIC ALERT",
            (20, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            4
        )

    # Display system
    cv2.imshow("RoadGuardian AI", output_frame)

    # Exit button
    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

# Cleanup
video.release()
cv2.destroyAllWindows()