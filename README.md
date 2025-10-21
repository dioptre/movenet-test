# MoveNet Pose + Fluid Simulation + 3D Character

An interactive art piece that combines MoveNet pose detection with WebGL fluid simulation using gpu-io and a rigged 3D skeleton. Your body movements control a beautiful, flowing fluid visualization with a 3D character overlay, all running directly in your browser.

## Features

- **Real-time Pose Detection**: Uses MoveNet Lightning (TensorFlow.js) running directly in browser
- **Fluid Simulation**: GPU-accelerated Navier-Stokes fluid simulation using gpu-io
- **3D Character**: Rigged skeleton model rendered with Three.js on top of fluid sim
- **Multi-Point Interaction**: All 17 body keypoints influence the fluid with configurable strengths
- **Configurable Forces**: Different force strengths for hands/arms vs body keypoints
- **Beautiful Visuals**: Particle-based rendering with trails and customizable parameters
- **Fast & Responsive**: 20-30+ FPS on modern hardware, browser-only (no server needed)

## Architecture

```
Browser (JavaScript + WebGL)
├── Webcam Access (WebRTC)
├── MoveNet Lightning (TensorFlow.js)
│   └── 17 body keypoints per frame
├── GPU-IO Fluid Simulation (Navier-Stokes)
│   └── Particle rendering with trails
├── Three.js 3D Rendering
│   └── Rigged skeleton model (GLB)
└── Real-time Pose → Fluid Mapping
    └── Force application per keypoint
```

**No backend server required!** Everything runs locally in your browser.

## Project Structure

```
yolo/
├── backend/
│   ├── requirements.txt        # Python dependencies
│   ├── pose_detector.py        # YOLO v11 pose detection
│   └── server.py               # WebSocket server
├── frontend/
│   ├── index.html              # Main HTML page
│   └── app.js                  # Fluid simulation + pose integration
├── external/
│   └── gpu-io/                 # gpu-io submodule
└── README.md
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- Node.js (optional, for development server)
- Webcam
- Modern web browser with WebGL 2.0 support

### Backend Setup

1. **Install Python dependencies:**
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

   This will install:
   - `ultralytics` (YOLO v11)
   - `opencv-python` (video capture)
   - `websockets` (WebSocket server)
   - `numpy` (numerical operations)

2. **Download YOLO model** (automatic on first run):

   When you first run the server, it will automatically download the YOLO v11 nano pose model (~6MB).

### Frontend Setup

1. **Initialize git submodule** (if not already done):
   ```bash
   git submodule update --init --recursive
   ```

2. **Build gpu-io** (optional, pre-built version included):
   ```bash
   cd external/gpu-io
   npm install
   npm run build
   ```

## Running the Application

### 1. Start the Backend Server

```bash
cd backend
python server.py
```

**Options:**
- `--host HOST`: Server host (default: localhost)
- `--port PORT`: WebSocket port (default: 8765)
- `--camera ID`: Camera device ID (default: 0)
- `--model-size SIZE`: YOLO model size - n/s/m/l/x (default: n)
  - `n` = nano (fastest, ~6MB, recommended for CPU)
  - `s` = small (~25MB)
  - `m` = medium (~52MB)
  - `l` = large (~84MB)
  - `x` = extra large (~140MB, most accurate but slowest)

**Example:**
```bash
python server.py --host 0.0.0.0 --port 8765 --camera 0 --model-size n
```

You should see:
```
Loading YOLO model: yolo11n-pose.pt
Model loaded on CPU
Camera initialized: 1280x720
Starting WebSocket server on ws://localhost:8765
Server started! Waiting for connections...
```

### 2. Start the Frontend

You have several options:

**Option A: Simple Python HTTP Server**
```bash
python -m http.server 8000
```
Then open: http://localhost:8000/frontend/

**Option B: Node.js HTTP Server**
```bash
npx http-server -p 8000
```
Then open: http://localhost:8000/frontend/

**Option C: VS Code Live Server**
- Install "Live Server" extension
- Right-click `frontend/index.html`
- Select "Open with Live Server"

### 3. Use the Application

1. Allow webcam access when prompted
2. Position yourself in front of the camera
3. Move your arms, hands, and body to interact with the fluid
4. Adjust parameters in the control panel on the right

## Controls & Configuration

### Fluid Settings
- **Trail Length** (0-100): How long particle trails persist
- **Render Mode**:
  - Fluid: Beautiful particle trails (default)
  - Pressure: Show pressure field
  - Velocity: Show velocity vectors

### Pose Force Settings
- **Hand/Arm Force** (0-10): Force strength for elbows and wrists
- **Body Force** (0-5): Force strength for body keypoints (shoulders, hips, etc.)
- **Force Radius** (10-100px): Size of influence area around each keypoint
- **Velocity History** (1-10 frames): Smoothing for velocity calculation

### Color Settings
- **Enable Colored Keypoints**: Toggle colored forces (future feature)
- **Hand Color**: Color for hand/arm influences
- **Body Color**: Color for body influences

### Reset Button
Resets the simulation and clears all particle trails.

## Keypoint Categories

**Hand/Arm Keypoints** (stronger force):
- Left Elbow (7)
- Right Elbow (8)
- Left Wrist (9)
- Right Wrist (10)

**Body Keypoints** (softer force):
- Nose (0)
- Eyes (1, 2)
- Ears (3, 4)
- Shoulders (5, 6)
- Hips (11, 12)
- Knees (13, 14)
- Ankles (15, 16)

## Performance Tips

1. **Model Size**: Use nano (`n`) for best CPU performance
2. **Resolution**: Lower camera resolution improves FPS
3. **Browser**: Chrome/Edge generally have best WebGL performance
4. **Lighting**: Good lighting improves pose detection accuracy
5. **Background**: Plain backgrounds work best for detection

## Troubleshooting

### Backend Issues

**"Failed to open camera"**
- Check camera permissions
- Try different `--camera` ID (0, 1, 2, etc.)
- Close other applications using the camera

**Slow FPS**
- Use smaller model: `--model-size n`
- Reduce camera resolution
- Close other applications

**Import errors**
- Reinstall dependencies: `pip install -r requirements.txt --force-reinstall`

### Frontend Issues

**"Connection Error"**
- Ensure backend server is running
- Check WebSocket URL in `app.js` (default: ws://localhost:8765)
- Check firewall settings

**Black screen / no canvas**
- Check browser console for errors
- Verify WebGL 2.0 support: https://get.webgl.org/webgl2/
- Try different browser

**Performance issues**
- Lower trail length
- Reduce force radius
- Close other tabs/applications

## How It Works

### Pose Detection
1. OpenCV captures webcam frames
2. YOLO v11 detects 17 body keypoints per person
3. Keypoints include position (x, y) and confidence score
4. Data is streamed via WebSocket as JSON

### Fluid Simulation
1. Navier-Stokes equations solved on GPU using gpu-io
2. Velocity field updated via advection, divergence, and pressure
3. Thousands of Lagrangian particles follow the velocity field
4. Particles rendered with trails for visual effect

### Pose → Fluid Mapping
1. Keypoint positions tracked over time (velocity history)
2. Velocity calculated from position changes
3. Forces applied to fluid velocity field at keypoint locations
4. Force strength varies by keypoint category (arm/hand vs body)
5. Multiple keypoints create complex, organic patterns

## Future Enhancements

- [ ] **Multi-Person Support** - Switch MoveNet from `SINGLEPOSE_LIGHTNING` to `MULTIPOSE_LIGHTNING` to detect multiple people simultaneously. Each person's keypoints will contribute forces to the fluid. Changes needed in `app-fluid-3d.js`:
  - Update model type in `setupPoseDetector()`
  - Loop through all poses instead of just `poses[0]`
  - Optional: color-code forces by person
- [ ] Color-coded forces by keypoint type
- [ ] Recording/playback of interactions
- [ ] Gesture recognition for special effects
- [ ] Customizable color palettes
- [ ] Touch interaction alongside pose detection
- [ ] Performance optimizations for mobile devices
- [ ] Inverse kinematics for 3D skeleton animation

## Credits

- **MoveNet**: [Google MediaPipe](https://google.github.io/mediapipe/solutions/pose)
- **TensorFlow.js**: [TensorFlow.js](https://www.tensorflow.org/js)
- **Three.js**: [Three.js](https://threejs.org/)
- **gpu-io**: [Amanda Ghassaei](https://github.com/amandaghassaei/gpu-io)
- **Fluid Simulation**: Based on Navier-Stokes implementation from gpu-io examples

## License

This project combines multiple open-source components. Please refer to individual component licenses:
- MoveNet: Apache 2.0
- TensorFlow.js: Apache 2.0
- Three.js: MIT
- gpu-io: MIT

## Development

### Project Goals
- Real-time body-controlled interactive art
- Accessible on consumer hardware (CPU-only)
- Beautiful, organic visual feedback
- Configurable and extensible

### Technical Stack
- Frontend: Vanilla JavaScript, WebGL 2.0
- Pose Detection: TensorFlow.js + MoveNet Lightning
- 3D Rendering: Three.js
- Fluid Simulation: gpu-io (Navier-Stokes)
- No backend server required (browser-only)

---

**Enjoy creating fluid art with your body!** 🎨✨
