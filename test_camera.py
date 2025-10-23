import cv2

print("Testing camera access...")
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("❌ ERROR: Could not open camera!")
    print("Please check:")
    print("1. Camera is connected")
    print("2. No other application is using the camera")
    print("3. Camera permissions are granted")
else:
    print("✅ Camera opened successfully!")
    
    # Try to read a frame
    ret, frame = camera.read()
    if ret:
        print(f"✅ Frame captured successfully! Shape: {frame.shape}")
    else:
        print("❌ ERROR: Could not read frame from camera")
    
    camera.release()
    print("Camera released.")
