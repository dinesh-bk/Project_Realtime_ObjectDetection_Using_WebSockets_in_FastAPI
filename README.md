# Real-Time Object Detection with WebSockets

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

A real-time computer vision web application that streams frames from a browser camera to a FastAPI server over WebSockets, runs object detection with a pretrained YOLOS model, and draws the detected bounding boxes back onto the live video feed.

**Use case:** low-latency visual detection demonstrations, intelligent camera prototypes, and real-time AI integrations that require continuous browser-to-server communication.

## Project Highlights

- Streams camera frames to the server without repeatedly opening HTTP requests
- Uses a bounded in-memory queue to prevent server backpressure and dropped real-time frames
- Loads the YOLOS model once at application startup rather than during every prediction
- Filters detections by confidence threshold to reduce noisy results
- Renders detected labels and bounding boxes directly in the browser
- Supports camera selection and clean WebSocket lifecycle handling

## How It Works

```mermaid
sequenceDiagram
    participant Camera as Browser Camera
    participant UI as JavaScript / Canvas
    participant WS as FastAPI WebSocket
    participant Queue as Async Queue
    participant AI as YOLOS Model

    Camera->>UI: Capture live video frames
    UI->>WS: Send JPEG frames every 42 ms
    WS->>Queue: Enqueue latest frame
    Queue->>AI: Decode frame and run inference
    AI->>Queue: Return detections above confidence threshold
    Queue->>WS: Send JSON bounding-box results
    WS->>UI: Receive detections
    UI->>Camera: Draw labels and boxes over the video
```

1. The browser requests camera access and lets the user select an available video device.
2. The JavaScript client captures frames from the video element and sends JPEG images through a WebSocket.
3. FastAPI receives the binary frames and places them into a queue with a maximum size of one.
4. The detection worker decodes each frame, runs YOLOS inference, and returns detections with confidence greater than `0.7`.
5. Bounding-box coordinates and labels are returned as JSON and rendered on an overlay canvas.

## Architecture

```text
.
├── app.py          # FastAPI routes, WebSocket lifecycle, queue and backpressure handling
├── models.py       # YOLOS model loading, preprocessing, inference and result validation
├── index.html      # Camera controls, video feed and detection overlay
└── assets/
    └── script.js   # Camera capture, WebSocket messaging and canvas rendering
```

### Core Design Decisions

**Bounded queue for real-time processing**

The server uses `asyncio.Queue(maxsize=1)`. When inference cannot keep up with incoming frames, a full queue causes new frames to be dropped instead of allowing unbounded buffering. This favors current results and predictable memory use over processing stale video.

**Concurrent receive and inference tasks**

Frame receiving and object detection run as separate asynchronous tasks. This keeps the WebSocket connection responsive while the model performs CPU-intensive inference.

**Model loaded at startup**

The Hugging Face processor and YOLOS model are initialized during FastAPI's lifespan startup. Expensive model loading occurs once instead of once per frame or request.

**Typed detection responses**

Pydantic models define the returned object and bounding-box structure, making the inference output explicit and straightforward for the browser to consume.

## Technology Stack

| Area | Technology | Purpose |
| --- | --- | --- |
| Web framework | FastAPI | HTTP routes and WebSocket endpoint |
| Real-time transport | WebSockets | Continuous binary frame and JSON result exchange |
| Computer vision | Hugging Face Transformers / YOLOS | Pretrained object detection |
| Tensor runtime | PyTorch | Model preprocessing and inference |
| Image handling | Pillow | Decoding received image bytes |
| Browser capture | MediaDevices API | Camera access and live frame capture |
| Rendering | HTML Canvas | Bounding-box and label overlays |

## Getting Started

### Prerequisites

- Python 3.10 or newer
- A webcam
- A modern browser that supports WebRTC and WebSockets
- Internet access on the first run to download `hustvl/yolos-tiny`

### Installation

```bash
git clone https://github.com/dinesh-bk/Project_Realtime_ObjectDetection_Using_WebSockets_in_FastAPI.git
cd Project_Realtime_ObjectDetection_Using_WebSockets_in_FastAPI

python -m venv .venv
source .venv/bin/activate

pip install fastapi "uvicorn[standard]" pillow transformers torch
```

On Windows, activate the virtual environment with:

```powershell
.venv\Scripts\activate
```

### Run the Application

```bash
uvicorn app:app --reload
```

Open `http://localhost:8000` in a browser, select a camera, and select **Start**.

> Browser camera access is commonly restricted outside `localhost` unless the page uses HTTPS. Production deployment should also use `wss://` for the WebSocket connection.

## API

### Web Interface

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the browser application |

### Object Detection Socket

| Protocol | Path | Message |
| --- | --- | --- |
| WebSocket | `/object-detection` | Binary JPEG frame sent by the browser |

The server responds with JSON:

```json
{
  "objects": [
    {
      "box": [120.4, 80.2, 340.8, 410.6],
      "label": "person"
    }
  ]
}
```

`box` contains `[x1, y1, x2, y2]` coordinates in the frame coordinate system.

## Performance and Reliability Considerations

- Frames are sent approximately every 42 ms, but inference latency determines the effective end-to-end throughput.
- The one-frame queue drops stale work and limits memory growth.
- The `0.7` confidence threshold trades off detection recall and false positives.
- Model and image processing are currently synchronous inside asynchronous tasks, so CPU inference can block the event loop under load.
- The implementation is suitable as a prototype or portfolio demonstration; production use would benefit from GPU inference and an inference worker process.

## Potential Improvements

- Add GPU/CUDA detection and configurable model selection
- Move inference to dedicated worker processes or a task queue
- Use an explicit frame-rate and backpressure policy
- Add WebSocket reconnection and in-browser connection status
- Add Docker support and pinned dependency versions
- Add automated tests for model loading, frame handling and WebSocket behavior
- Add streaming metrics such as latency, frame rate and dropped-frame count

## Skills Demonstrated

- Building asynchronous Python web services with FastAPI
- Designing WebSocket data flows for continuous media
- Integrating pretrained transformers-based vision models
- Managing model lifecycle and application startup
- Applying backpressure and bounded buffering in real-time systems
- Connecting browser APIs to server-side AI workloads
- Representing and validating structured inference results

