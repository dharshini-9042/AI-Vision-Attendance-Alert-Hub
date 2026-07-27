import os
import cv2
import sqlite3
import pandas as pd
import numpy as np
import threading
import time
import io
from datetime import datetime
from flask import Flask, render_template, Response, request, redirect, url_for, send_file

app = Flask(__name__)
app.secret_key = "secret_key_attendance"

# File & Folder Paths
DB_PATH = os.path.join("database", "system.db")
CASCADE_PATH = "haarcascade_frontalface_default.xml"
TRAINER_PATH = os.path.join("trainer", "trainer.yml")

# Global Variables for Camera Control
capture_roll = None
capture_count = 0
global_frame = None

# Create required directories
for folder in ["dataset", "trainer", "attendance", "database"]:
    os.makedirs(folder, exist_ok=True)

def get_db_connection():
    return sqlite3.connect(DB_PATH, timeout=10.0)

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS students (roll_no TEXT PRIMARY KEY, name TEXT, department TEXT, year TEXT, phone TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS attendance (id INTEGER PRIMARY KEY AUTOINCREMENT, roll_no TEXT, name TEXT, department TEXT, date TEXT, time TEXT, UNIQUE(roll_no, date))''')
    conn.commit()
    conn.close()

init_db()

def train_model_logic():
    """Helper function to train the AI model"""
    dataset_path = "dataset"
    if not os.path.exists(dataset_path):
        return

    image_paths = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path) if f.endswith(".jpg")]
    faces, ids = [], []
    for path in image_paths:
        try:
            gray_img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            roll_id = int(os.path.basename(path).split(".")[1])
            faces.append(gray_img)
            ids.append(roll_id)
        except Exception:
            continue

    if len(faces) > 0:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(faces, np.array(ids))
        recognizer.write(TRAINER_PATH)
        print("--> AI Auto-Training Completed!")

# Background Thread for OpenCV Camera
def video_capture_thread():
    global capture_roll, capture_count, global_frame
    
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    last_logged = ""

    while True:
        success, frame = cap.read()
        if not success:
            time.sleep(0.01)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(100, 100))

        recognizer = None
        if os.path.exists(TRAINER_PATH):
            try:
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                recognizer.read(TRAINER_PATH)
            except Exception:
                recognizer = None

        for (x, y, w, h) in faces:
            # Capturing 30 samples for new registration
            if capture_roll is not None and capture_count < 30:
                capture_count += 1
                cv2.imwrite(f"dataset/User.{capture_roll}.{capture_count}.jpg", gray[y:y+h, x:x+w])
                cv2.putText(frame, f"Capturing: {capture_count}/30", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                
                # Automatically Train AI when 30 samples are captured
                if capture_count >= 30:
                    capture_roll = None
                    train_model_logic()  # Auto Train

            display_text = "Unknown"
            color = (0, 0, 255)
            roi_gray = gray[y:y+h, x:x+w]

            if recognizer is not None and capture_roll is None:
                try:
                    roll_no, confidence = recognizer.predict(roi_gray)
                    if confidence < 70:
                        conn = get_db_connection()
                        cursor = conn.cursor()
                        cursor.execute("SELECT name, department FROM students WHERE roll_no=?", (str(roll_no),))
                        student = cursor.fetchone()
                        conn.close()

                        if student:
                            name, dept = student
                            display_text = f"{name} ({roll_no})"
                            color = (0, 255, 0)

                            if last_logged != str(roll_no):
                                today = datetime.now().strftime("%Y-%m-%d")
                                cur_time = datetime.now().strftime("%H:%M:%S")
                                
                                conn = get_db_connection()
                                c = conn.cursor()
                                c.execute("INSERT OR IGNORE INTO attendance (roll_no, name, department, date, time) VALUES (?,?,?,?,?)",
                                          (str(roll_no), name, dept, today, cur_time))
                                conn.commit()
                                conn.close()
                                last_logged = str(roll_no)
                except Exception:
                    pass

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, display_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if ret:
            global_frame = buffer.tobytes()
        
        time.sleep(0.03)

# Start Camera Background Thread
t = threading.Thread(target=video_capture_thread, daemon=True)
t.start()

def gen_frames():
    global global_frame
    while True:
        if global_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + global_frame + b'\r\n')
        time.sleep(0.04)

@app.route('/')
def index():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT roll_no, name, department, date, time FROM attendance ORDER BY id DESC")
        records = cursor.fetchall()
        
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute("SELECT COUNT(DISTINCT roll_no) FROM attendance WHERE date=?", (today,))
        present_count = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM students")
        total_students = cursor.fetchone()[0]
        
        cursor.execute("SELECT roll_no, name, department, year, phone FROM students")
        registered_list = cursor.fetchall()
        
        students_dict = {s[0]: {'name': s[1], 'phone': s[4]} for s in registered_list}
        conn.close()
    except Exception:
        records, present_count, total_students, registered_list, students_dict = [], 0, 0, [], {}

    return render_template('index.html', records=records, present=present_count, total=total_students, students=students_dict, registered_students=registered_list)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register', methods=['POST'])
def register():
    global capture_roll, capture_count
    roll_no = request.form['roll_no']
    name = request.form['name']
    dept = request.form['department']
    year = request.form['year']
    phone = request.form['phone']

    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO students VALUES (?,?,?,?,?)", (roll_no, name, dept, year, phone))
        conn.commit()
        conn.close()
        
        capture_roll = roll_no
        capture_count = 0
    except Exception as e:
        print("Registration Error:", e)

    return redirect(url_for('index', registered='success'))

@app.route('/delete_student/<roll_no>')
def delete_student(roll_no):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM students WHERE roll_no=?", (roll_no,))
        cursor.execute("DELETE FROM attendance WHERE roll_no=?", (roll_no,))
        conn.commit()
        conn.close()

        dataset_path = "dataset"
        if os.path.exists(dataset_path):
            for file in os.listdir(dataset_path):
                if file.startswith(f"User.{roll_no}."):
                    os.remove(os.path.join(dataset_path, file))
        
        train_model_logic()
    except Exception as e:
        print("Delete Error:", e)

    return redirect(url_for('index'))

@app.route('/train')
def train():
    train_model_logic()
    return redirect(url_for('index'))

@app.route('/clear_attendance')
def clear_attendance():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM attendance")
    conn.commit()
    conn.close()
    return redirect(url_for('index'))

# Direct Excel/CSV Browser Download Route
@app.route('/export')
def export():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT roll_no, name, department, date, time FROM attendance")
        records = cursor.fetchall()
        conn.close()

        if records:
            df = pd.DataFrame(records, columns=["Roll No", "Name", "Department", "Date", "Time"])
            output = io.BytesIO()
            df.to_csv(output, index=False)
            output.seek(0)
            
            return send_file(
                output,
                mimetype="text/csv",
                as_attachment=True,
                download_name=f"Attendance_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
    except Exception as e:
        print("Export Error:", e)

    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)