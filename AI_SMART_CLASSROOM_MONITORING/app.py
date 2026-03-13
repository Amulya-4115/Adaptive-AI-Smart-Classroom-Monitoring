from flask import Flask, render_template, Response, jsonify
import cv2
import face_recognition
import numpy as np
import os
import winsound
import requests
from ultralytics import YOLO
import csv
from datetime import datetime
import atexit

app = Flask(__name__)

# ---------------- YOLO MODEL ----------------
yolo_model = YOLO("yolov8n.pt")

# ---------------- LOAD STUDENT FACES ----------------
known_face_encodings = []
known_face_names = []

STUDENTS_PATH = "students"

for file in os.listdir(STUDENTS_PATH):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        image = face_recognition.load_image_file(f"{STUDENTS_PATH}/{file}")
        encodings = face_recognition.face_encodings(image)

        if encodings:
            known_face_encodings.append(encodings[0])
            known_face_names.append(file.split(".")[0])

print("Loaded students:", known_face_names)

# ---------------- DATA STORAGE ----------------
attention_status = {}
beep_played = {}
alerts = []
student_data = {}

LOG_FOLDER = "student_logs"

if not os.path.exists(LOG_FOLDER):
    os.makedirs(LOG_FOLDER)

# ---------------- SEND ALERT ----------------
def send_alert(name, reason):
    try:
        url = "http://127.0.0.1:5001/send_alert"
        data = {"name": name, "reason": reason}
        requests.post(url, json=data)
    except:
        pass


# ---------------- UPDATE STUDENT DATA ----------------
def update_student_data(name, status):

    if name == "Unknown":
        return

    if name not in student_data:
        student_data[name] = {
            "attentive": 0,
            "inattentive": 0,
            "alerts": 0
        }

    if status == "ACTIVE":
        student_data[name]["attentive"] += 1
    else:
        student_data[name]["inattentive"] += 1


# ---------------- SAVE STUDENT DATA ----------------
def save_student_data():

    date = datetime.now().strftime("%Y-%m-%d")

    for student, data in student_data.items():

        file_path = os.path.join(LOG_FOLDER, f"{student}.csv")

        file_exists = os.path.isfile(file_path)

        with open(file_path, "a", newline="") as f:

            writer = csv.writer(f)

            if not file_exists:
                writer.writerow([
                    "Date",
                    "Attentive_Time",
                    "Inattentive_Time",
                    "Alerts",
                    "Attention_Score"
                ])

            total = data["attentive"] + data["inattentive"]

            score = 0
            if total > 0:
                score = round((data["attentive"] / total) * 100)

            writer.writerow([
                date,
                data["attentive"],
                data["inattentive"],
                data["alerts"],
                str(score) + "%"
            ])


# ---------------- CAMERA ----------------
camera = cv2.VideoCapture(0)

def generate_frames():

    global attention_status, beep_played, alerts

    while True:

        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # -------- FACE DETECTION --------
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        # -------- YOLO MOBILE DETECTION --------
        yolo_results = yolo_model(frame, stream=True)
        mobile_boxes = []

        for r in yolo_results:
            for box in r.boxes:

                cls = int(box.cls[0])

                if yolo_model.names[cls] == "cell phone":

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    mobile_boxes.append((x1, y1, x2, y2))

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)

                    cv2.putText(
                        frame,
                        "MOBILE DETECTED",
                        (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,0,255),
                        2
                    )

        inactive_students = []

        total_students = 0
        active_students = 0
        inactive_count = 0

        # -------- FACE LOOP --------
        for (top,right,bottom,left),face_encoding in zip(face_locations,face_encodings):

            name="Unknown"

            matches=face_recognition.compare_faces(
                known_face_encodings,
                face_encoding,
                tolerance=0.5
            )

            distances=face_recognition.face_distance(
                known_face_encodings,
                face_encoding
            )

            if len(distances)>0:
                best=np.argmin(distances)

                if matches[best]:
                    name=known_face_names[best]

            total_students += 1

            face_center_x=(left+right)//2
            frame_center_x=frame.shape[1]//2

            looking_away=abs(face_center_x-frame_center_x)>120

            using_mobile=False

            for (x1,y1,x2,y2) in mobile_boxes:
                if left<x2 and right>x1 and top<y2 and bottom>y1:
                    using_mobile=True

            inattentive=looking_away or using_mobile

            if name not in attention_status:
                attention_status[name]="ACTIVE"
                beep_played[name]=False

            if inattentive:
                attention_status[name]="INACTIVE"
                inactive_count += 1
            else:
                attention_status[name]="ACTIVE"
                active_students += 1
                beep_played[name]=False

            update_student_data(name, attention_status[name])

            # -------- ALERT --------
            if attention_status[name]=="INACTIVE":

                inactive_students.append(name)

                if not beep_played[name]:

                    winsound.Beep(1200,800)

                    send_alert(name,"Student Using Mobile / Looking Away")

                    alerts.append(name)

                    if name in student_data:
                        student_data[name]["alerts"] += 1

                    beep_played[name]=True

            color=(0,255,0) if attention_status[name]=="ACTIVE" else (0,0,255)

            cv2.rectangle(frame,(left,top),(right,bottom),color,2)

            cv2.putText(
                frame,
                f"{name}:{attention_status[name]}",
                (left,top-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        # -------- TOP ALERT --------
        if len(inactive_students)>0:

            student=inactive_students[0]

            cv2.rectangle(frame,(0,0),(frame.shape[1],60),(0,0,255),-1)

            cv2.putText(
                frame,
                f"ALERT: {student} INATTENTIVE",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,255),
                3
            )

        # -------- DASHBOARD --------
        cv2.rectangle(frame,(20,frame.shape[0]-120),(320,frame.shape[0]-20),(0,0,0),-1)

        cv2.putText(frame,f"Students : {total_students}",
        (40,frame.shape[0]-90),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

        cv2.putText(frame,f"Attentive : {active_students}",
        (40,frame.shape[0]-60),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        cv2.putText(frame,f"Inattentive : {inactive_count}",
        (40,frame.shape[0]-30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

        ret,buffer=cv2.imencode('.jpg',frame)
        frame=buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'+frame+b'\r\n')


# -------- ROUTES --------
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route("/alerts")
def get_alerts():
    global alerts
    data = alerts.copy()
    alerts.clear()
    return jsonify(data)


# ⭐ TEACHER DASHBOARD API
@app.route("/dashboard")
def dashboard():

    results = []

    for student, data in student_data.items():

        total = data["attentive"] + data["inattentive"]

        score = 0
        if total > 0:
            score = round((data["attentive"] / total) * 100)

        results.append({
            "student": student,
            "score": score,
            "alerts": data["alerts"]
        })

    return jsonify(results)


# -------- SAVE DATA WHEN SERVER STOPS --------
atexit.register(save_student_data)

# -------- MAIN --------
if __name__=="__main__":
    app.run(debug=True)