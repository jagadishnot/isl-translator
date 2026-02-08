import React, { useRef, useEffect, useState } from "react";
import Webcam from "react-webcam";
import axios from "axios";
import "../styles/MeetUI.css";

import { Hands } from "@mediapipe/hands";
import { Camera } from "@mediapipe/camera_utils";

const MeetUI = () => {
  const webcamRef = useRef(null);
  const cameraRef = useRef(null);
  const handsRef = useRef(null);

  const [gesture, setGesture] = useState("Waiting for sign...");
  const [audioOn, setAudioOn] = useState(true);

  useEffect(() => {
    if (!webcamRef.current) return;

    // ✅ Initialize MediaPipe ONLY ONCE
    handsRef.current = new Hands({
      locateFile: (file) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    });

    handsRef.current.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.7,
      minTrackingConfidence: 0.7,
    });

    handsRef.current.onResults(async (results) => {
      if (results.multiHandLandmarks?.length) {
        const landmarks = [];
        results.multiHandLandmarks[0].forEach((lm) => {
          landmarks.push(lm.x, lm.y, lm.z);
        });

        try {
          const res = await axios.post("http://localhost:5000/predict", {
            landmarks,
          });

          if (res.data.gesture) {
            setGesture(res.data.gesture);

            if (audioOn) {
              window.speechSynthesis.cancel();
              const speech = new SpeechSynthesisUtterance(res.data.gesture);
              window.speechSynthesis.speak(speech);
            }
          }
        } catch (err) {
          console.error("API error:", err);
        }
      }
    });

    // ✅ Wait until video is READY
    const startCamera = () => {
      if (
        webcamRef.current &&
        webcamRef.current.video.readyState === 4
      ) {
        cameraRef.current = new Camera(webcamRef.current.video, {
          onFrame: async () => {
            await handsRef.current.send({
              image: webcamRef.current.video,
            });
          },
          width: 640,
          height: 480,
        });
        cameraRef.current.start();
      } else {
        setTimeout(startCamera, 500);
      }
    };

    startCamera();

    // ✅ Cleanup (VERY IMPORTANT)
    return () => {
      if (cameraRef.current) cameraRef.current.stop();
    };
  }, [audioOn]);

  return (
    <div className="meet-container">
      <div className="meet-header">🤟 ISL Translator – Meet Mode</div>

      <div className="video-area">
        <div className="video-box">
          <Webcam
            ref={webcamRef}
            audio={false}
            mirrored
            style={{ width: 640, height: 480 }}
          />
        </div>

        <div className="subtitle">{gesture}</div>
      </div>

      <div className="controls">
        <div
          className="control-btn"
          onClick={() => setAudioOn(!audioOn)}
        >
          {audioOn ? "🔊" : "🔇"}
        </div>
        <div className="control-btn">📷</div>
        <div className="control-btn">🎤</div>
        <div className="control-btn end">❌</div>
      </div>
    </div>
  );
};

export default MeetUI;
