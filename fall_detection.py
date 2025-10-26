import cv2
import requests

# =========================
# CONFIGURATION
# =========================
API_KEY = "fruZ9BDpz9BL6PiMbIbt"  
PROJECT_ID = "fall-detection-mbldh"  
MODEL_VERSION = "1"  

# Roboflow inference endpoint
INFERENCE_URL = f"https://detect.roboflow.com/{PROJECT_ID}/{MODEL_VERSION}?api_key={API_KEY}"

# Input and output videos
INPUT_VIDEO = "../fallingv2.mp4"   # Path to your input video
OUTPUT_VIDEO = "../fall_output_annotatedv9.mp4"  # Annotated video output

# Confidence threshold (adjustable)
CONF_THRESHOLD = 0.2   # Only show detections above this confidence

# =========================
# FUNCTION TO RUN INFERENCE
# =========================
def infer_frame(frame):
    _, img_encoded = cv2.imencode('.jpg', frame)
    response = requests.post(
        INFERENCE_URL,
        files={"file": img_encoded.tobytes()},
        data={"name": "video_frame"}
    )
    if response.status_code == 200:
        return response.json()
    else:
        print("Error:", response.text)
        return None

# =========================
# MAIN PROCESS
# =========================
def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        print(f"Processing frame {frame_count}")

        predictions = infer_frame(frame)

        if predictions and "predictions" in predictions:
            for pred in predictions["predictions"]:
                confidence = pred["confidence"]
                
                # Skip low-confidence detections
                if confidence < CONF_THRESHOLD:
                    continue

                x, y, w, h = int(pred["x"]), int(pred["y"]), int(pred["width"]), int(pred["height"])
                class_name = pred["class"].lower()

                # ===== FLIP THE LABELS HERE =====
                if class_name == "fall":
                    display_label = "stand"
                    color = (0, 255, 0)  # green
                elif class_name == "stand":
                    display_label = "fall"
                    color = (0, 0, 255)  # red
                else:
                    display_label = class_name
                    color = (255, 255, 0)  # yellow for unknown

                # Draw bounding box (thicker: 5)
                cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), color, 5)

                # Put label (bigger: font scale 1.8, thickness 5)
                label = f"{display_label} ({confidence:.2f})"
                cv2.putText(frame, label, (x - w//2, y - h//2 - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 5)

        # Write to output file
        out.write(frame)

        # ===== VISUALIZE FRAME IN REAL TIME =====
        cv2.imshow("Fall Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Stopped by user")
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("✅ Processing complete. Annotated video saved as", OUTPUT_VIDEO)

if __name__ == "__main__":
    main()