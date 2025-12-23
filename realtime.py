import cv2
import torch
from PIL import Image
from torchvision import transforms
from transformers import ViTForImageClassification
from playsound import playsound   # 🔔 ALERT IMPORT

# -------- Classes --------
classes = ["Normal", "Drowsy", "Yawning", "Mobile"]

# -------- Load ViT --------
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=len(classes),
    ignore_mismatched_sizes=True
)
model.eval()

# -------- Face Detector --------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------- Transform --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        face_tensor = transform(face_pil).unsqueeze(0)

        with torch.no_grad():
            logits = model(face_tensor).logits
            pred = torch.argmax(logits, dim=1).item()
            label = classes[pred]

        # 🔔 ALERT LOGIC
        if label in ["Drowsy", "Yawning"]:
            playsound("alert.wav", block=False)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, label, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        cv2.imshow("Face Crop", cv2.resize(face, (224,224)))

    cv2.imshow("Driver Monitoring", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
