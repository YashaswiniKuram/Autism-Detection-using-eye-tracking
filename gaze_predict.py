import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np

# -----------------------------------------
# 1️⃣ FlexibleAlexNet with minor improvements
# -----------------------------------------
class FlexibleAlexNet(nn.Module):
    def __init__(self, num_classes=8):
        super(FlexibleAlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# -----------------------------------------
# 2️⃣ Create Model and Load Pretrained Checkpoint
# -----------------------------------------
model = FlexibleAlexNet(num_classes=8)

state_dict = torch.load("models/gaze_predict.pth", map_location='cpu')
missing, unexpected = model.load_state_dict(state_dict, strict=False)
print("✅ Model loaded successfully!")
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

model.eval()


# -----------------------------------------
# 3️⃣ Image Preprocessing and Class Mapping
# -----------------------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Updated class labels from your trained model
original_classes = [
    'BottomCenter',
    'BottomLeft',
    'BottomRight',
    'MiddleLeft',
    'MiddleRight',
    'TopCenter',
    'TopLeft',
    'TopRight'
]

def map_to_screen_direction(class_name):
    """Map gaze directions to simplified LEFT, RIGHT, or CENTER"""
    if class_name in ['BottomLeft', 'MiddleLeft', 'TopLeft']:
        return 'left'
    elif class_name in ['BottomRight', 'MiddleRight', 'TopRight']:
        return 'right'
    elif class_name in ['BottomCenter', 'TopCenter']:
        return 'center'
    else:
        return 'unknown'  # fallback for unexpected label

CONFIDENCE_THRESHOLD = 40.0  # %


# -----------------------------------------
# 4️⃣ Load Face and Eye Cascades
# -----------------------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")


# -----------------------------------------
# 5️⃣ Webcam Real-time Inference
# -----------------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot access camera.")
    exit()

print("🎥 Real-time Eye Gaze Detection Started. Press 'q' to quit.\n")
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) == 0:
        cv2.putText(frame, "No face detected", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    for (fx, fy, fw, fh) in faces:
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 2)
        roi_gray = gray[fy:fy + fh, fx:fx + fw]
        roi_color = frame[fy:fy + fh, fx:fx + fw]

        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
        eye_predictions = []

        for idx, (ex, ey, ew, eh) in enumerate(eyes):
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)
            eye_img = roi_color[ey:ey + eh, ex:ex + ew]
            if eye_img.size == 0:
                continue

            eye_rgb = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)
            tensor = transform(eye_rgb).unsqueeze(0)

            with torch.no_grad():
                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                original_label = original_classes[predicted.item()]
                confidence_pct = confidence.item() * 100

            eye_predictions.append({
                'side': 'Left' if idx == 0 else 'Right',
                'label': original_label,
                'confidence': confidence_pct,
                'position': (fx + ex, fy + ey, ew, eh)
            })

        if len(eye_predictions) >= 2:
            left_eye = eye_predictions[0]
            right_eye = eye_predictions[1]

            if left_eye['confidence'] >= CONFIDENCE_THRESHOLD and right_eye['confidence'] >= CONFIDENCE_THRESHOLD:
                left_direction = map_to_screen_direction(left_eye['label'])
                right_direction = map_to_screen_direction(right_eye['label'])

                if left_direction == right_direction:
                    final_gaze = left_direction
                    consensus = "✓ MATCH"
                else:
                    if left_eye['confidence'] > right_eye['confidence']:
                        final_gaze = left_direction
                        consensus = "← Left eye dominant"
                    else:
                        final_gaze = right_direction
                        consensus = "→ Right eye dominant"

                # Handle LEFT, RIGHT, or CENTER predictions
                if final_gaze == 'left':
                    final_category = 'LEFT'
                    color = (255, 255, 0)  # Cyan
                elif final_gaze == 'right':
                    final_category = 'RIGHT'
                    color = (255, 0, 255)  # Magenta
                elif final_gaze == 'center':
                    final_category = 'CENTER'
                    color = (0, 255, 255)  # Yellow
                else:
                    final_category = 'UNKNOWN'
                    color = (128, 128, 128)

                avg_confidence = (left_eye['confidence'] + right_eye['confidence']) / 2

                # Console logging
                print(f"\nFrame {frame_count} | HIGH CONFIDENCE DETECTION")
                print(f"  Left Eye:  {left_eye['label']:14s} → {left_direction:8s} | Conf: {left_eye['confidence']:.2f}%")
                print(f"  Right Eye: {right_eye['label']:14s} → {right_direction:8s} | Conf: {right_eye['confidence']:.2f}%")
                print(f"  {consensus}")
                print(f"  ► SCREEN GAZE: {final_category} | Avg Confidence: {avg_confidence:.2f}%")

                cv2.putText(frame, f"Looking: {final_category}", (fx, fy - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                cv2.putText(frame, f"Confidence: {avg_confidence:.1f}%", (fx, fy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                cv2.putText(frame, "Low confidence - move closer", (fx, fy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        elif len(eye_predictions) == 1:
            cv2.putText(frame, "Need both eyes for prediction", (fx, fy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Real-time Eye Gaze Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("\n🛑 Detection stopped.")
print(f"📊 Total frames processed: {frame_count}")

cap.release()
cv2.destroyAllWindows()
