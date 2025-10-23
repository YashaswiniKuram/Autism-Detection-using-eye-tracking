from flask import Flask, render_template, Response, jsonify, request
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
import os
from threading import Lock

app = Flask(__name__)

# Global variables for tracking
gaze_predictions = []
video_capture = None
is_processing = False
processing_lock = Lock()
current_video_path = None
expected_direction = None

# -----------------------------------------
# FlexibleAlexNet Model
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

# Load model
model = FlexibleAlexNet(num_classes=8)
state_dict = torch.load("models/gaze_predict.pth", map_location='cpu')
model.load_state_dict(state_dict, strict=False)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Class labels
original_classes = [
    'BottomCenter', 'BottomLeft', 'BottomRight',
    'MiddleLeft', 'MiddleRight',
    'TopCenter', 'TopLeft', 'TopRight'
]

# Load cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# Confidence threshold for gaze prediction
CONFIDENCE_THRESHOLD = 5.0  # Lowered significantly for initial testing

def map_to_screen_direction(class_name):
    """Map gaze directions to simplified LEFT, RIGHT, or CENTER"""
    if class_name in ['BottomLeft', 'MiddleLeft', 'TopLeft']:
        return 'left'
    elif class_name in ['BottomRight', 'MiddleRight', 'TopRight']:
        return 'right'
    elif class_name in ['BottomCenter', 'TopCenter']:
        return 'center'
    else:
        return 'unknown'

def extract_expected_direction(filename):
    """Extract expected gaze direction from video filename"""
    filename_lower = filename.lower()
    if 'left' in filename_lower:
        return 'left'
    elif 'right' in filename_lower:
        return 'right'
    return None

def process_frame_for_gaze(frame):
    """Process a single frame and return gaze prediction"""
    # Make a copy of the frame for drawing
    frame_copy = frame.copy()
    
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces with more sensitive parameters
    faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(100, 100))
    
    if len(faces) == 0:
        return None, frame
    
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
            
            try:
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
                
                # Debug: print predictions
                print(f"Eye {idx}: {original_label} -> {map_to_screen_direction(original_label)} (Conf: {confidence_pct:.1f}%)")
            except Exception as e:
                print(f"Error processing eye {idx}: {e}")
                continue
        
        # Process predictions if we have at least one eye
        if len(eye_predictions) >= 1:
            print(f"Detected {len(eye_predictions)} eye(s) with predictions")
            if len(eye_predictions) >= 2:
                # Two eyes detected
                left_eye = eye_predictions[0]
                right_eye = eye_predictions[1]
                
                left_direction = map_to_screen_direction(left_eye['label'])
                right_direction = map_to_screen_direction(right_eye['label'])
                
                # Use consensus or higher confidence eye
                if left_direction == right_direction:
                    final_gaze = left_direction
                    consensus = True
                else:
                    if left_eye['confidence'] > right_eye['confidence']:
                        final_gaze = left_direction
                    else:
                        final_gaze = right_direction
                    consensus = False
                
                avg_confidence = (left_eye['confidence'] + right_eye['confidence']) / 2
                
                # Log the confidence level
                print(f"Average confidence: {avg_confidence:.1f}% (Threshold: {CONFIDENCE_THRESHOLD}%)")
                
                # Record if confidence is above threshold
                if avg_confidence >= CONFIDENCE_THRESHOLD:
                    print(f"Confident prediction: {final_gaze} with {avg_confidence:.1f}% confidence")
                    # Color coding
                    if final_gaze == 'left':
                        color = (255, 255, 0)  # Cyan
                        final_category = 'LEFT'
                    elif final_gaze == 'right':
                        color = (255, 0, 255)  # Magenta
                        final_category = 'RIGHT'
                    elif final_gaze == 'center':
                        color = (0, 255, 255)  # Yellow
                        final_category = 'CENTER'
                    else:
                        color = (128, 128, 128)
                        final_category = 'UNKNOWN'
                    
                    cv2.putText(frame, f"Looking: {final_category}", (fx, fy - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                    cv2.putText(frame, f"Confidence: {avg_confidence:.1f}%", (fx, fy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    return final_gaze, frame
                else:
                    # Show low confidence message
                    cv2.putText(frame, f"Low Conf: {avg_confidence:.1f}%", (fx, fy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            else:
                # Only one eye detected - use it anyway
                single_eye = eye_predictions[0]
                single_direction = map_to_screen_direction(single_eye['label'])
                print(f"Single eye detected: {single_direction} with {single_eye['confidence']:.1f}% confidence")
                
                if single_eye['confidence'] >= CONFIDENCE_THRESHOLD:
                    if single_direction == 'left':
                        color = (255, 255, 0)
                        final_category = 'LEFT'
                    elif single_direction == 'right':
                        color = (255, 0, 255)
                        final_category = 'RIGHT'
                    elif single_direction == 'center':
                        color = (0, 255, 255)
                        final_category = 'CENTER'
                    else:
                        color = (128, 128, 128)
                        final_category = 'UNKNOWN'
                    
                    cv2.putText(frame, f"Looking: {final_category} (1 eye)", (fx, fy - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    cv2.putText(frame, f"Confidence: {single_eye['confidence']:.1f}%", (fx, fy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    return single_direction, frame
                else:
                    cv2.putText(frame, f"Low Conf: {single_eye['confidence']:.1f}%", (fx, fy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    
    return None, frame

def generate_frames():
    """Generate frames from webcam with gaze overlay"""
    global video_capture, is_processing, gaze_predictions, expected_direction
    
    camera = cv2.VideoCapture(0)
    
    if not camera.isOpened():
        print("Error: Could not open camera")
        return
    
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Error: Failed to read frame")
                break
            
            frame = cv2.flip(frame, 1)
            
            # Only process for gaze if test is running
            if is_processing:
                # Process frame for gaze
                gaze_direction, processed_frame = process_frame_for_gaze(frame)
                
                if gaze_direction and expected_direction:
                    gaze_predictions.append(gaze_direction)
                    
                    # Show match status
                    if gaze_direction == expected_direction:
                        status_text = f"MATCH: {gaze_direction.upper()} (Expected: {expected_direction.upper()})"
                        status_color = (0, 255, 0)  # Green
                    else:
                        status_text = f"NO MATCH: {gaze_direction.upper()} (Expected: {expected_direction.upper()})"
                        status_color = (0, 0, 255)  # Red
                    
                    cv2.putText(processed_frame, status_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                
                # Show prediction count
                cv2.putText(processed_frame, f"Predictions: {len(gaze_predictions)}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                # Just show the camera feed without processing
                processed_frame = frame
                cv2.putText(processed_frame, "Waiting to start...", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        camera.release()

@app.route('/')
def index():
    """Main page with video selection"""
    videos_dir = os.path.join('static', 'Autism testing Videos')
    videos = []
    
    if os.path.exists(videos_dir):
        for filename in os.listdir(videos_dir):
            if filename.endswith('.mp4'):
                videos.append({
                    'filename': filename,
                    'path': f'static/Autism testing Videos/{filename}',
                    'direction': extract_expected_direction(filename)
                })
    
    return render_template('index.html', videos=videos)

@app.route('/video_feed')
def video_feed():
    """Video streaming route for webcam feed"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_processing', methods=['POST'])
def start_processing():
    """Start gaze prediction processing"""
    global is_processing, gaze_predictions, expected_direction, current_video_path
    
    data = request.json
    video_filename = data.get('video_filename')
    
    with processing_lock:
        is_processing = True
        gaze_predictions = []
        expected_direction = extract_expected_direction(video_filename)
        current_video_path = video_filename
    
    return jsonify({
        'status': 'started',
        'expected_direction': expected_direction
    })

@app.route('/stop_processing', methods=['POST'])
def stop_processing():
    """Stop processing and return results"""
    global is_processing, gaze_predictions, expected_direction
    
    with processing_lock:
        is_processing = False
        
        total_predictions = len(gaze_predictions)
        
        if total_predictions == 0:
            return jsonify({
                'status': 'no_data',
                'message': 'No gaze predictions were recorded'
            })
        
        # Count matches
        matches = sum(1 for gaze in gaze_predictions if gaze == expected_direction)
        match_percentage = (matches / total_predictions) * 100
        
        # Diagnosis logic: 40% or above match = autism
        has_autism = match_percentage >= 40
        
        result = {
            'status': 'completed',
            'total_predictions': total_predictions,
            'matches': matches,
            'match_percentage': round(match_percentage, 2),
            'expected_direction': expected_direction,
            'diagnosis': 'AUTISM DETECTED' if has_autism else 'NO AUTISM DETECTED',
            'has_autism': has_autism
        }
        
        # Reset for next test
        gaze_predictions = []
        expected_direction = None
        
        return jsonify(result)

@app.route('/get_status', methods=['GET'])
def get_status():
    """Get current processing status"""
    return jsonify({
        'is_processing': is_processing,
        'prediction_count': len(gaze_predictions),
        'expected_direction': expected_direction
    })

if __name__ == '__main__':
    app.run(debug=True, threaded=True)
