import cv2

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        # Draw rectangle on main frame
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # -------- FACE CROP --------
        face_crop = frame[y:y+h, x:x+w]
        cv2.imshow("Face Cropped", face_crop)

        # -------- FACE RESIZE (for ViT) --------
        face_resized = cv2.resize(face_crop, (224, 224))
        cv2.imshow("Face Resized (224x224)", face_resized)

    cv2.imshow("Face Detection Test", frame)

    if cv2.waitKey(1) == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
