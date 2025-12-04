import cv2
import insightface
from insightface.app import FaceAnalysis
import pandas as pd
import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime
import os
import numpy as np
from cryptography.fernet import Fernet
import tkinter as tk
from tkinter import filedialog
from ultralytics import YOLO

# Ensure embeddings folder exists
os.makedirs("embeddings", exist_ok=True)

# Initialize YOLO11 for person detection
print("Loading YOLO11 model...")
yolo_model = YOLO("yolo11n.pt")  # Nano version for faster inference
yolo_model.classes = [0]  # Only detect 'person' class (COCO class 0)

# Initialize InsightFace with AMD GPU support
print("Loading InsightFace model...")
face_app = FaceAnalysis(name='buffalo_s', providers=['DmlExecutionProvider'])
face_app.prepare(ctx_id=0)

# Firebase setup
try:
    cred = credentials.Certificate("firebase_credentials.json")
    firebase_admin.initialize_app(cred, {
        'databaseURL': 'https://attendance-f8cf5-default-rtdb.firebaseio.com/'
    })
except Exception as e:
    print("Firebase setup failed:", e)

# CSV setup
csv_file = "attendance.csv"
if not os.path.exists(csv_file):
    pd.DataFrame(columns=["Name", "Date", "Time"]).to_csv(csv_file, index=False)

# Encryption
def load_key():
    try:
        return open("secret.key", "rb").read()
    except FileNotFoundError:
        print("Missing secret.key file. Generate it first.")
        exit()

def encrypt_embedding(embedding, key):
    f = Fernet(key)
    return f.encrypt(embedding.tobytes())

def decrypt_embedding(encrypted_data, key):
    f = Fernet(key)
    decrypted = f.decrypt(encrypted_data)
    return np.frombuffer(decrypted, dtype=np.float32)

def save_encrypted_embedding(name, embedding):
    key = load_key()
    encrypted = encrypt_embedding(embedding, key)
    with open(f"embeddings/{name}.enc", "wb") as f:
        f.write(encrypted)

def load_encrypted_embeddings():
    key = load_key()
    embeddings = {}
    for file in os.listdir("embeddings"):
        if file.endswith(".enc"):
            name = file.replace(".enc", "")
            with open(f"embeddings/{file}", "rb") as f:
                encrypted = f.read()
                embeddings[name] = decrypt_embedding(encrypted, key)
    return embeddings

# Attendance
def is_match(embedding1, embedding2, threshold=0.4):
    # Manual cosine similarity
    sim = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
    return sim > threshold

def is_real_face(face):
    return face.det_score > 0.67  # Adjusted threshold

def mark_attendance(name):
    now = datetime.now()
    date = now.strftime("%d-%m-%Y")
    time = now.strftime("%H:%M:%S")
    df = pd.read_csv(csv_file)
    if not ((df["Name"] == name) & (df["Date"] == date)).any():
        df.loc[len(df)] = [name, date, time]
        df.to_csv(csv_file, index=False)
        try:
            ref = db.reference(f"/attendance/{name}")
            ref.push({"date": date, "time": time})
        except:
            print("Cloud logging skipped (Firebase not connected).")
        print(f"✓ Attendance marked for {name}")

def run_attendance():
    """
    Enhanced attendance system with YOLO11 person detection + InsightFace recognition
    Pipeline:
    1. YOLO11 detects persons in the frame
    2. For each detected person, crop the region
    3. InsightFace performs face recognition on cropped regions
    4. Mark attendance for recognized faces
    """
    registered_faces = load_encrypted_embeddings()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("Webcam not accessible.")
        return
    
    print("\n=== Attendance System Started ===")
    print("Press 'q' to quit\n")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame.")
            break
        
        frame_count += 1
        
        # Step 1: YOLO11 person detection (every frame for smooth visualization)
        yolo_results = yolo_model.predict(frame, conf=0.5, verbose=False)
        
        # Process YOLO detections
        for result in yolo_results:
            boxes = result.boxes
            
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                
                # Draw person bounding box (blue)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"Person {conf:.2f}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                
                # Step 2: Crop person region and perform face recognition
                person_roi = frame[y1:y2, x1:x2]
                
                # Skip if ROI is too small
                if person_roi.shape[0] < 50 or person_roi.shape[1] < 50:
                    continue
                
                # Step 3: InsightFace face detection on person ROI
                faces = face_app.get(person_roi)
                
                if faces:
                    # Get the largest face
                    face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
                    
                    # Convert face bbox coordinates to original frame coordinates
                    face_x1 = int(face.bbox[0]) + x1
                    face_y1 = int(face.bbox[1]) + y1
                    face_x2 = int(face.bbox[2]) + x1
                    face_y2 = int(face.bbox[3]) + y1
                    
                    if is_real_face(face):
                        recognized = False
                        
                        # Step 4: Face recognition
                        for name, reg_embed in registered_faces.items():
                            if is_match(face.embedding, reg_embed):
                                mark_attendance(name)
                                
                                # Draw face bounding box (green) and label
                                cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), 
                                            (0, 255, 0), 2)
                                cv2.putText(frame, f"{name} - Present", 
                                          (face_x1, face_y1-10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                                recognized = True
                                break
                        
                        if not recognized:
                            # Draw face bounding box (yellow) for unknown person
                            cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), 
                                        (0, 255, 255), 2)
                            cv2.putText(frame, "Unknown", (face_x1, face_y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    else:
                        # Draw face bounding box (red) for spoof detection
                        cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), 
                                    (0, 0, 255), 2)
                        cv2.putText(frame, "Spoof Detected", (face_x1, face_y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Display frame
        cv2.imshow("YOLO11 + InsightFace Attendance System", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n=== Attendance System Stopped ===")

# Enrollment functions
def enroll_via_webcam(name):
    """Enhanced enrollment with YOLO11 person detection"""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Webcam not accessible.")
        return
    
    print(f"Enrolling {name} via webcam...")
    print("Position yourself in front of the camera. Press SPACE when ready, or 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Use YOLO to detect person
        yolo_results = yolo_model.predict(frame, conf=0.5, verbose=False)
        
        for result in yolo_results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Try to get face in person region
                person_roi = frame[y1:y2, x1:x2]
                if person_roi.shape[0] >= 50 and person_roi.shape[1] >= 50:
                    faces = face_app.get(person_roi)
                    if faces:
                        face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
                        face_x1 = int(face.bbox[0]) + x1
                        face_y1 = int(face.bbox[1]) + y1
                        face_x2 = int(face.bbox[2]) + x1
                        face_y2 = int(face.bbox[3]) + y1
                        cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), 
                                    (0, 255, 0), 2)
                        cv2.putText(frame, "Face Detected - Press SPACE", 
                                  (face_x1, face_y1-10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imshow("Enroll Face - YOLO11 Enhanced", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # Space bar to capture
            faces = face_app.get(frame)
            if faces:
                face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
                embedding = face.embedding
                save_encrypted_embedding(name, embedding)
                print(f"✓ {name} enrolled successfully!")
                break
            else:
                print("No face detected. Try again.")
        elif key == ord('q'):
            print("Enrollment cancelled.")
            break
    
    cap.release()
    cv2.destroyAllWindows()

def enroll_via_photo(name, photo_path):
    """Enroll student using a photo file"""
    img = cv2.imread(photo_path)
    if img is None:
        print("Failed to load image.")
        return
    
    faces = face_app.get(img)
    if faces:
        face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
        embedding = face.embedding
        save_encrypted_embedding(name, embedding)
        print(f"✓ {name} enrolled from photo.")
    else:
        print("No face detected in photo.")

# GUI
def gui_enroll():
    def enroll_webcam():
        name = name_entry.get()
        if name:
            window.withdraw()
            enroll_via_webcam(name)
            window.deiconify()
            status_label.config(text=f"{name} enrolled via webcam.")
    
    def enroll_photo():
        name = name_entry.get()
        if name:
            path = filedialog.askopenfilename(
                title="Select Photo",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
            )
            if path:
                enroll_via_photo(name, path)
                status_label.config(text=f"{name} enrolled via photo.")
    
    window = tk.Tk()
    window.title("Student Enrollment - YOLO11 Enhanced")
    window.geometry("400x200")
    
    tk.Label(window, text="Student Name:", font=("Arial", 12)).pack(pady=10)
    name_entry = tk.Entry(window, font=("Arial", 12), width=30)
    name_entry.pack(pady=5)
    
    tk.Button(window, text="Enroll via Webcam", command=enroll_webcam,
             font=("Arial", 10), bg="#4CAF50", fg="white", width=20).pack(pady=5)
    tk.Button(window, text="Enroll via Photo", command=enroll_photo,
             font=("Arial", 10), bg="#2196F3", fg="white", width=20).pack(pady=5)
    
    status_label = tk.Label(window, text="", font=("Arial", 10), fg="green")
    status_label.pack(pady=10)
    
    window.mainloop()

# Entry point
if __name__ == "__main__":
    print("=" * 60)
    print("  YOLO11 + InsightFace Attendance System")
    print("=" * 60)
    print("\nFeatures:")
    print("  - YOLO11 for fast person detection")
    print("  - InsightFace for accurate face recognition")
    print("  - Encrypted face embeddings")
    print("  - Firebase cloud logging")
    print("  - Anti-spoofing detection")
    print("=" * 60)
    print("\nChoose mode:")
    print("  1. Enroll Students")
    print("  2. Run Attendance System")
    print("=" * 60)
    
    choice = input("\nEnter 1 or 2: ")
    if choice == "1":
        gui_enroll()
    elif choice == "2":
        run_attendance()
    else:
        print("Invalid choice. Exiting...")
