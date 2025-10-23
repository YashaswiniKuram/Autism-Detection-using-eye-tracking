# Autism Detection Using Eye Gaze Analysis

A Flask web application that uses deep learning to detect autism through eye gaze tracking during video stimulus tests.

## Features

- 🎥 **4 Test Videos**: Pre-loaded autism testing videos with different gaze directions
- 👁️ **Real-time Eye Gaze Tracking**: Uses AlexNet-based CNN model for gaze prediction
- 📊 **Automated Diagnosis**: Analyzes gaze patterns and provides autism screening results
- 🖥️ **Modern UI**: Beautiful, responsive interface with live webcam feed
- 📈 **Detailed Results**: Shows match percentage, prediction count, and diagnosis

## How It Works

1. **Video Selection**: User selects one of 4 test videos (left/right pattern or objects)
2. **Gaze Tracking**: While video plays, the system tracks user's eye gaze via webcam
3. **Direction Matching**: Compares predicted gaze direction with expected direction from video name
4. **Diagnosis Logic**: 
   - If gaze matches expected direction **>50%** of the time → **AUTISM DETECTED**
   - If gaze matches expected direction **<50%** of the time → **NO AUTISM DETECTED**

## Installation

1. **Clone the repository**
```bash
cd d:\Autism-detection-using-eye-gaze
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download and set up the model**
   - Download the model file from: [gaze_predict.pth](https://drive.google.com/file/d/1VHo-H063uKRZsxitKe07WZylklwlWnF2/view?usp=sharing)
   - Create a `models` directory in the project root
   - Place the downloaded `gaze_predict.pth` file in the `models` directory

4. **Verify video files**
Ensure videos are in `static/Autism testing Videos/` directory.

## Usage

1. **Start the Flask server**
```bash
python app.py
```

2. **Open browser**
Navigate to `http://localhost:5000`

3. **Run a test**
   - Select a test video from the grid
   - Click "Start Test" to begin
   - Look at your webcam while the video plays
   - Click "Stop & Analyze" when done
   - View your results in the modal

## Project Structure

```
Autism-detection-using-eye-gaze/
├── app.py                          # Flask application
├── gaze_predict.py                 # Original gaze prediction script
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── models/
│   └── gaze_predict.pth           # Trained model weights
├── static/
│   └── Autism testing Videos/
│       ├── autism-left-objects.mp4
│       ├── autism-left-pattern.mp4
│       ├── autism-right-pattern.mp4
│       └── autism-right_objects.mp4
└── templates/
    └── index.html                 # Web interface
```

## Technical Details

### Model Architecture
- **FlexibleAlexNet**: Custom AlexNet-based CNN
- **Input**: 256x256 RGB eye images
- **Output**: 8 gaze direction classes
- **Classes**: BottomCenter, BottomLeft, BottomRight, MiddleLeft, MiddleRight, TopCenter, TopLeft, TopRight

### Gaze Direction Mapping
- **LEFT**: BottomLeft, MiddleLeft, TopLeft
- **RIGHT**: BottomRight, MiddleRight, TopRight
- **CENTER**: BottomCenter, TopCenter

### Confidence Threshold
- Minimum 40% confidence required for gaze prediction
- Uses both eyes for consensus-based prediction

## Requirements

- Python 3.10.X (Recommended: 3.10.0)
- Webcam
- Modern web browser (Chrome, Firefox, Edge)

## Notes

- Ensure good lighting for accurate face/eye detection
- Keep face visible to webcam during entire test
- Each video test should be run separately
- Results are based on research patterns in autism eye gaze behavior

## Troubleshooting

**Webcam not working?**
- Check browser permissions for camera access
- Ensure no other application is using the webcam

**No face detected?**
- Move closer to the camera
- Improve lighting conditions
- Ensure face is clearly visible

**Low prediction count?**
- Run test for longer duration
- Ensure eyes are clearly visible
- Check lighting and camera quality

## License

This project is for educational and research purposes.
