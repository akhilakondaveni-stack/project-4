# Project 4 - Object Recognition using webcam
# Uses a pretrained MobileNet-SSD model to detect objects in real time

import cv2

# List of objects the model can recognize (fixed order, comes with the model)
class_names = ["background", "aeroplane", "bicycle", "bird", "boat",
               "bottle", "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person",
               "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

# minimum confidence to count a detection as valid
# DecodeLabs spec requires at least 80% confidence to pass validation
CONFIDENCE_THRESHOLD = 0.8

# load the pretrained model files
prototxt_path = "models/MobileNetSSD_deploy.prototxt"
model_path = "models/MobileNetSSD_deploy.caffemodel"
net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)


def detect_objects(frame):
    # resize and convert the frame into the format the model expects
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)

    net.setInput(blob)
    detections = net.forward()

    # go through every detection the model found
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > CONFIDENCE_THRESHOLD:
            class_id = int(detections[0, 0, i, 1])
            label = class_names[class_id]

            # get the bounding box coordinates (scaled back to the frame size)
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (startX, startY, endX, endY) = box.astype("int")

            # draw the box and the label with confidence score
            text = f"{label}: {confidence * 100:.1f}%"
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            cv2.putText(frame, text, (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return frame


def main():
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cam.isOpened():
        print("Could not open webcam")
        return

    print("Starting object recognition. Press 'q' to quit.")

    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to grab frame")
            break

        output_frame = detect_objects(frame)
        cv2.imshow("Project 4 - Object Recognition", output_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()