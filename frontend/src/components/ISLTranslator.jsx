import React, { useRef, useEffect, useState } from "react";
import Webcam from "react-webcam";
import axios from "axios";

import { Hands } from "@mediapipe/hands";
import { Camera } from "@mediapipe/camera_utils";
import { drawConnectors, drawLandmarks } from "@mediapipe/drawing_utils";
import { HAND_CONNECTIONS } from "@mediapipe/hands";

const ISLTranslator = () => {
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);

  const [gesture, setGesture] = useState("");
  const [confidence, setConfidence] = useState(0);

  const lastSpokenRef = useRef("");
  const sequenceBufferRef = useRef([]);

  useEffect(() => {
    const hands = new Hands({
      locateFile: (file) =>
        `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    });

    hands.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: 0.7,
      minTrackingConfidence: 0.7,
    });

    hands.onResults(async (results) => {
      const canvas = canvasRef.current;
      const ctx = canvas.getContext("2d");

      ctx.save();
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (results.multiHandLandmarks?.length > 0) {
        let landmarks = [];

        // Draw + Collect landmarks
        results.multiHandLandmarks.forEach((hand) => {
          drawConnectors(ctx, hand, HAND_CONNECTIONS);
          drawLandmarks(ctx, hand);

          hand.forEach((lm) => {
            landmarks.push(lm.x, lm.y, lm.z);
          });
        });

        // Pad if only one hand
        while (landmarks.length < 126) landmarks.push(0);

        // ===== SEQUENCE BUFFER =====
        const buffer = sequenceBufferRef.current;
        buffer.push(landmarks);

        if (buffer.length > 30) buffer.shift();

        // ===== SEND TO FLASK =====
        if (buffer.length === 30) {
          try {
            const res = await axios.post(
              "http://localhost:5000/predict",
              { sequence: buffer }
            );

            if (res.data.gesture) {
              setGesture(res.data.gesture);
              setConfidence(res.data.confidence);

              // ===== AUDIO =====
              if (lastSpokenRef.current !== res.data.gesture) {
                const speech = new SpeechSynthesisUtterance(
                  res.data.gesture
                );
                window.speechSynthesis.cancel();
                window.speechSynthesis.speak(speech);
                lastSpokenRef.current = res.data.gesture;
              }
            }
          } catch (err) {
            console.error("Prediction API error:", err);
          }
        }
      }

      ctx.restore();
    });

    if (webcamRef.current?.video) {
      const camera = new Camera(webcamRef.current.video, {
        onFrame: async () => {
          await hands.send({ image: webcamRef.current.video });
        },
        width: 640,
        height: 480,
      });

      camera.start();
    }
  }, []);

  return (
    <div style={{ textAlign: "center" }}>
      <h1>🤟 ISL Translator</h1>

      <div style={{ position: "relative", width: 640, margin: "auto" }}>
        <Webcam ref={webcamRef} style={{ width: 640 }} />

        <canvas
          ref={canvasRef}
          width={640}
          height={480}
          style={{
            position: "absolute",
            left: 0,
            top: 0,
          }}
        />
      </div>

      <h2>Detected Sign: {gesture}</h2>
      <p>Confidence: {confidence.toFixed(2)}</p>
    </div>
  );
};

export default ISLTranslator;
