import {
    HandLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const startButton = document.getElementById("startCamera");
const cameraBox = document.querySelector(".camera-box");
const output = document.getElementById("output");
const cameraStatus = document.getElementById("cameraStatus");
const recognitionStatus = document.getElementById("recognitionStatus");
const backendStatus = document.getElementById("backendStatus");
const datasetStatus = document.getElementById("datasetStatus");

const configuredApiUrl = String(
    window.HANDS_O_SPEAK_CONFIG?.apiBaseUrl || ""
).trim().replace(/\/+$/, "");
const isGitHubPages = window.location.hostname.endsWith(".github.io");
const isLocalhost = ["localhost", "127.0.0.1", "::1"].includes(
    window.location.hostname
);
const API_BASE_URL = isLocalhost
    ? window.location.origin
    : configuredApiUrl || (isGitHubPages ? "" : window.location.origin);
let DEMO_LABELS = [];
const PREDICTION_INTERVAL_MS = 250;
const LANDMARK_INTERVAL_MS = 50;
const PREDICTION_HISTORY_LIMIT = 3;
const REQUIRED_STABLE_VOTES = 2;
const MIN_STABLE_CONFIDENCE = 0.65;

let handLandmarker = null;
let video = null;
let cameraStream = null;
let processingFrame = false;
let lastPredictionTime = 0;
let lastLandmarkTime = 0;
let requestPending = false;
let handGeneration = 0;
let hasDetectedHand = false;
const predictionHistory = [];

function apiUrl(path) {
    if (!API_BASE_URL) {
        throw new Error(
            "The Flask backend URL is not configured. GitHub Pages cannot run the backend."
        );
    }
    return new URL(path, `${API_BASE_URL}/`).toString();
}

function setStatus(element, state, message) {
    element.textContent = message;
    element.className = `status status-${state}`;
}

function formatLabel(label) {
    return label.replaceAll("_", " ").toUpperCase();
}

function clearPredictions() {
    predictionHistory.length = 0;
}

function addPrediction(label, confidence) {
    predictionHistory.push({ label, confidence });
    if (predictionHistory.length > PREDICTION_HISTORY_LIMIT) {
        predictionHistory.shift();
    }

    const votesByLabel = new Map();
    for (const prediction of predictionHistory) {
        if (prediction.label) {
            votesByLabel.set(
                prediction.label,
                (votesByLabel.get(prediction.label) || 0) + 1
            );
        }
    }

    const [winner, voteCount] = [...votesByLabel.entries()]
        .sort((left, right) => right[1] - left[1])[0] || [];
    const winnerPredictions = predictionHistory.filter(
        (prediction) => prediction.label === winner
    );
    const meanConfidence = winnerPredictions.length
        ? winnerPredictions.reduce((total, prediction) => total + prediction.confidence, 0)
            / winnerPredictions.length
        : 0;

    if (
        voteCount >= REQUIRED_STABLE_VOTES
        && meanConfidence >= MIN_STABLE_CONFIDENCE
    ) {
        output.textContent = formatLabel(winner);
        setStatus(recognitionStatus, "success", "Recognized");
    } else {
        output.textContent = "Uncertain";
        setStatus(recognitionStatus, "working", "Uncertain · hold the sign steady");
    }
}

async function updateDatasetStatus() {
    if (!API_BASE_URL) {
        const message =
            "Backend URL not configured. GitHub Pages hosts only this page; it cannot run Flask.";
        setStatus(backendStatus, "error", message);
        datasetStatus.textContent =
            "Set apiBaseUrl in frontend/config.js to the deployed Flask API URL.";
        setStatus(cameraStatus, "error", "Camera recognition unavailable until the backend is configured");
        startButton.disabled = true;
        return;
    }

    try {
        const response = await fetch(apiUrl("/health"));
        const health = await response.json();
        if (!response.ok) {
            throw new Error(health.error || `Backend returned HTTP ${response.status}`);
        }
        if (!health.model_ready) {
            throw new Error("The backend is online, but the demo model is not ready.");
        }

        DEMO_LABELS = Array.isArray(health.demo_classes)
            ? health.demo_classes
            : [];
        if (!DEMO_LABELS.length) {
            throw new Error("The trained model has no available demo signs.");
        }
        const demoClasses = DEMO_LABELS.map(formatLabel);
        const counts = health.recordings_by_label || {};
        const countText = DEMO_LABELS.map(
            (label) => `${formatLabel(label)}: ${counts[label] || 0} videos`
        ).join(" · ");

        setStatus(
            backendStatus,
            "success",
            `Backend online · model ready · demo signs: ${demoClasses.join(", ")}`
        );
        datasetStatus.textContent = `${countText}.`;
        if (!processingFrame) {
            setStatus(cameraStatus, "ready", "Camera ready");
        }
        startButton.disabled = processingFrame;
    } catch (error) {
        setStatus(backendStatus, "error", `Backend unavailable: ${error.message}`);
        datasetStatus.textContent =
            "Recognition is disabled until the backend and demo model are available.";
        setStatus(cameraStatus, "error", "Camera recognition unavailable");
        startButton.disabled = true;
        console.error(error);
    }
}

async function createHandLandmarker() {
    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    const modelAssetUrl = new URL("../model/assets/hand_landmarker.task", import.meta.url);

    handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: modelAssetUrl.href,
            delegate: "CPU"
        },
        runningMode: "IMAGE",
        numHands: 1,
        minHandDetectionConfidence: 0.2
    });
}

async function sendLandmarks(landmarks, generation) {
    const now = performance.now();
    if (requestPending || now - lastPredictionTime < PREDICTION_INTERVAL_MS) {
        return;
    }
    lastPredictionTime = now;
    requestPending = true;

    const features = [];
    for (const point of landmarks) {
        features.push(point.x, point.y, point.z);
    }

    try {
        const response = await fetch(apiUrl("/predict"), {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ landmarks: features })
        });
        const result = await response.json();
        if (generation !== handGeneration) {
            return;
        }
        if (!response.ok) {
            throw new Error(result.error || `Prediction failed (HTTP ${response.status})`);
        }

        setStatus(backendStatus, "success", "Backend online · prediction service responding");
        const candidate = result.accepted === true
            && DEMO_LABELS.includes(result.candidate)
            ? result.candidate
            : null;
        const confidence = Number.isFinite(result.confidence)
            ? result.confidence
            : 0;
        addPrediction(candidate, confidence);
    } catch (error) {
        if (generation !== handGeneration) {
            return;
        }
        addPrediction(null, 0);
        setStatus(backendStatus, "error", `Prediction request failed: ${error.message}`);
        setStatus(recognitionStatus, "error", "Recognition unavailable");
        console.error(error);
    } finally {
        requestPending = false;
    }
}

function processCameraFrames() {
    if (!processingFrame || !video || !handLandmarker) {
        return;
    }

    try {
        const now = performance.now();
        if (
            !video.paused
            && video.readyState >= 2
            && video.videoWidth > 0
            && video.videoHeight > 0
            && now - lastLandmarkTime >= LANDMARK_INTERVAL_MS
        ) {
            lastLandmarkTime = now;
            const result = handLandmarker.detect(video);
            if (result.landmarks && result.landmarks.length > 0) {
                if (!hasDetectedHand) {
                    hasDetectedHand = true;
                    handGeneration += 1;
                }
                setStatus(cameraStatus, "working", "Hand detected · sending landmarks");
                sendLandmarks(result.landmarks[0], handGeneration);
            } else {
                if (hasDetectedHand) {
                    hasDetectedHand = false;
                    handGeneration += 1;
                }
                clearPredictions();
                output.textContent = "—";
                setStatus(recognitionStatus, "ready", "No hand detected · show your full hand clearly");
                setStatus(cameraStatus, "ready", "Camera on · improve lighting and keep your hand in frame");
            }
        }
    } catch (error) {
        processingFrame = false;
        setStatus(cameraStatus, "error", `Camera processing failed: ${error.message}`);
        setStatus(recognitionStatus, "error", "Could not process camera frames");
        console.error(error);
        return;
    }

    requestAnimationFrame(processCameraFrames);
}

startButton.addEventListener("click", async function () {
    startButton.disabled = true;
    setStatus(cameraStatus, "working", "Loading MediaPipe and requesting camera access...");

    try {
        if (!handLandmarker) {
            await createHandLandmarker();
        }

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "user",
                width: { ideal: 640 },
                height: { ideal: 480 }
            }
        });

        cameraBox.innerHTML = "";
        video = document.createElement("video");
        video.srcObject = cameraStream;
        video.autoplay = true;
        video.muted = true;
        video.playsInline = true;
        video.style.width = "100%";
        video.style.height = "100%";
        video.style.objectFit = "cover";
        video.style.borderRadius = "10px";
        cameraBox.appendChild(video);

        await video.play();
        processingFrame = true;
        output.textContent = "—";
        clearPredictions();
        setStatus(cameraStatus, "success", "Camera on · show a supported sign");
        setStatus(recognitionStatus, "ready", "Show a sign");
        startButton.textContent = "Camera Started";
        requestAnimationFrame(processCameraFrames);
    } catch (error) {
        processingFrame = false;
        if (cameraStream) {
            cameraStream.getTracks().forEach((track) => track.stop());
            cameraStream = null;
        }
        startButton.disabled = false;
        startButton.textContent = "Start Camera";
        setStatus(cameraStatus, "error", `Camera or MediaPipe error: ${error.message}`);
        setStatus(recognitionStatus, "error", "Camera recognition could not start");
        console.error(error);
    }
});

window.addEventListener("pagehide", () => {
    if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
    }
});

if (isGitHubPages && !configuredApiUrl) {
    startButton.disabled = true;
}
updateDatasetStatus();
window.setInterval(updateDatasetStatus, 15000);
