# YOLO-Face-attendance-system
A real-time AI attendance system that uses YOLO11 for person detection and InsightFace for accurate face recognition.
It enables automatic attendance marking, secure data storage, and Firebase cloud sync.

Features:
* Real-time face recognition using YOLO11 + InsightFace
* Encrypted face data with Fernet AES encryption
* Cloud integration via Firebase + CSV local backup
* Anti-spoofing using blur and multi-frame checks
* Simple GUI for student enrollment

How It Works:
* Enroll Students (via webcam or photo)
* Run Attendance — detects and marks students automatically
* Attendance saved in attendance.csv and Firebase
