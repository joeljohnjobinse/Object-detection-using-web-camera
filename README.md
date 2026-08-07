# Real-Time Object Detection Using YOLOv8 Through Laptop Camera

## Name: Joel John Jobinse

## Register Number: 212223240062

## Aim

To perform real-time object detection using a pretrained YOLO (You Only Look Once) model through the laptop camera and identify multiple objects with bounding boxes, class labels, and confidence scores.

---

## Algorithm

1. Import the required Python libraries.
2. Load the pretrained YOLOv8 model.
3. Initialize the laptop webcam using OpenCV.
4. Capture video frames continuously from the webcam.
5. Pass each frame to the YOLO model for object detection.
6. Detect objects and obtain their class labels and confidence scores.
7. Draw bounding boxes around the detected objects.
8. Display the annotated frames in real time.
9. Stop the detection process when the user interrupts the program.
10. Release the webcam resources.

---

## Software Required

* Anaconda Navigator
* Jupyter Notebook
* Python 3.x
* OpenCV
* Ultralytics YOLOv8
* NumPy
* Pillow (PIL)

---

## Program

```python
from ultralytics import YOLO
import cv2
from IPython.display import display, clear_output
from PIL import Image
import time

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Perform object detection
        results = model(frame)

        # Draw bounding boxes
        annotated = results[0].plot()

        # Convert BGR to RGB
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Display output in Jupyter Notebook
        clear_output(wait=True)
        display(Image.fromarray(annotated))

        # Small delay for smoother display
        time.sleep(0.03)

except KeyboardInterrupt:
    pass

finally:
    cap.release()
```

---

## Output

### Person:

<img width="852" height="542" alt="diptw23" src="https://github.com/user-attachments/assets/da57e4d6-2e6b-417a-9089-0310a9d5c5e8" />


### Bottle:

<img width="637" height="465" alt="diptw22" src="https://github.com/user-attachments/assets/e12c56e0-517c-479e-8507-2abe4a48314b" />

### Cellphone:

<img width="646" height="477" alt="diptw21" src="https://github.com/user-attachments/assets/6eeb682d-d9c2-4ca7-9f74-0e88438df942" />

---

## Result

The pretrained YOLOv8 model successfully performed real-time object detection using the laptop camera. Multiple objects were detected accurately, and their corresponding bounding boxes, class labels, and confidence scores were displayed in real time.
