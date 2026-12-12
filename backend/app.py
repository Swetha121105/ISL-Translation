from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import os
import tempfile
import traceback

from webcam import (
    load_model,
    create_detectors,
    predict_captured_sign,
    NUM_FRAMES,
)

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# Load the trained model and MediaPipe detectors once.
print("Loading existing ISL model...")
model, class_names = load_model()
pose_detector, hand_detector = create_detectors()
print(f"Backend ready. Classes loaded: {len(class_names)}")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "ISL Flask API is running",
        "classes": len(class_names),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    video_path = None
    cap = None

    try:
        if "video" not in request.files:
            return jsonify({
                "error": "No video provided. Send a file using the 'video' field."
            }), 400

        video_file = request.files["video"]

        if not video_file.filename:
            return jsonify({"error": "Please select a video."}), 400

        # Keep the uploaded file's extension so OpenCV can identify it.
        suffix = os.path.splitext(video_file.filename)[1] or ".mp4"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:
            video_file.save(temp_file.name)
            video_path = temp_file.name

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            return jsonify({
                "error": (
                    "Could not read the uploaded video. "
                    "Try recording again or use a supported video format."
                )
            }), 400

        # Read the uploaded clip and sample 32 frames evenly.
        all_frames = []

        while True:
            success, frame = cap.read()
            if not success:
                break
            all_frames.append(frame)

        cap.release()
        cap = None

        if len(all_frames) < 2:
            return jsonify({
                "error": "The uploaded video is empty or too short."
            }), 400

        indices = np.linspace(
            0,
            len(all_frames) - 1,
            NUM_FRAMES
        ).round().astype(int)

        frames = [all_frames[i] for i in indices]

        # Reuse your existing landmark extraction and model prediction.
        displayed_word, confidence, top_predictions = predict_captured_sign(
            frames,
            pose_detector,
            hand_detector,
            model,
            class_names,
        )

        return jsonify({
            "predicted_word": top_predictions[0][0],
            "displayed_word": displayed_word,
            "confidence": round(float(confidence), 2),
            "top_predictions": [
                {
                    "word": word,
                    "confidence": round(float(score), 2)
                }
                for word, score in top_predictions
            ],
        })

    except Exception as exc:
        traceback.print_exc()
        return jsonify({
            "error": f"Prediction failed: {str(exc)}"
        }), 500

    finally:
        if cap is not None:
            cap.release()

        if video_path and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except OSError:
                pass


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "error": "Video is too large. Please record a shorter clip."
    }), 413


if __name__ == "__main__":
    # Single-threaded development server: avoids concurrent detector calls.
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)