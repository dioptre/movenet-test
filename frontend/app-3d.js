/**
 * 3D Character Pose with MoveNet + Three.js
 * Uses MoveNet 2D keypoints to drive a 3D skeleton
 */

// Import Three.js modules
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Global state
let detector = null;
let video = null;
let scene, camera, renderer, controls;
let skeletonModel = null;
let skeletonBones = {};
let lastFrameTime = Date.now();
let frameCount = 0;
let fps = 0;

// MoveNet keypoint indices
const KEYPOINT_NAMES = [
    'nose',           // 0
    'left_eye',       // 1
    'right_eye',      // 2
    'left_ear',       // 3
    'right_ear',      // 4
    'left_shoulder',  // 5
    'right_shoulder', // 6
    'left_elbow',     // 7
    'right_elbow',    // 8
    'left_wrist',     // 9
    'right_wrist',    // 10
    'left_hip',       // 11
    'right_hip',      // 12
    'left_knee',      // 13
    'right_knee',     // 14
    'left_ankle',     // 15
    'right_ankle'     // 16
];

/**
 * Initialize webcam
 */
async function setupCamera() {
    video = document.getElementById('video');

    const stream = await navigator.mediaDevices.getUserMedia({
        video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { ideal: 30 }
        },
        audio: false
    });

    video.srcObject = stream;

    return new Promise((resolve) => {
        video.onloadedmetadata = () => {
            video.play();
            resolve(video);
        };
    });
}

/**
 * Initialize MoveNet detector
 */
async function setupPoseDetector() {
    const model = poseDetection.SupportedModels.MoveNet;
    const detectorConfig = {
        modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING
    };

    detector = await poseDetection.createDetector(model, detectorConfig);
    return detector;
}

/**
 * Initialize Three.js scene
 */
function initThreeScene() {
    // Scene
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1a1a);

    // Camera
    camera = new THREE.PerspectiveCamera(
        75,
        window.innerWidth / window.innerHeight,
        0.1,
        1000
    );
    camera.position.set(0, 1, 3);
    camera.lookAt(0, 1, 0);

    // Renderer
    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    document.getElementById('container').appendChild(renderer.domElement);

    // Controls
    controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 1, 0);
    controls.update();

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
    scene.add(ambientLight);

    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
    directionalLight.position.set(5, 10, 5);
    scene.add(directionalLight);

    const directionalLight2 = new THREE.DirectionalLight(0xffffff, 0.4);
    directionalLight2.position.set(-5, 5, -5);
    scene.add(directionalLight2);

    // Grid
    const gridHelper = new THREE.GridHelper(10, 10);
    scene.add(gridHelper);

    // Axes helper
    const axesHelper = new THREE.AxesHelper(1);
    scene.add(axesHelper);

    // Handle window resize
    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });
}

/**
 * Load skeleton model
 */
async function loadSkeletonModel() {
    return new Promise((resolve, reject) => {
        const loader = new GLTFLoader();

        loader.load(
            'models/skeleton_rig.glb',
            (gltf) => {
                skeletonModel = gltf.scene;

                // Scale and position
                skeletonModel.scale.set(1, 1, 1);
                skeletonModel.position.set(0, 0, 0);

                scene.add(skeletonModel);

                // Find and store bones
                skeletonModel.traverse((object) => {
                    if (object.isBone || object.type === 'Bone') {
                        console.log('Found bone:', object.name);
                        skeletonBones[object.name] = object;
                    }
                });

                console.log('Skeleton loaded with bones:', Object.keys(skeletonBones));
                resolve(skeletonModel);
            },
            (progress) => {
                const percent = (progress.loaded / progress.total * 100).toFixed(0);
                console.log('Loading skeleton:', percent + '%');
            },
            (error) => {
                console.error('Error loading skeleton:', error);
                reject(error);
            }
        );
    });
}

/**
 * Map MoveNet keypoints to 3D positions
 */
function keypointsTo3D(keypoints) {
    const positions = {};

    // Normalize coordinates relative to video and canvas
    keypoints.forEach((kp, idx) => {
        if (kp.score > 0.3) {
            // Convert from pixel coords to normalized (-1 to 1)
            const x = (kp.x / video.videoWidth) * 2 - 1;
            const y = -((kp.y / video.videoHeight) * 2 - 1);  // Flip Y

            // Simple depth estimation based on shoulder width
            // (This is approximate - could be improved with better heuristics)
            let z = 0;

            positions[KEYPOINT_NAMES[idx]] = new THREE.Vector3(x * 2, y * 2, z);
        }
    });

    return positions;
}

/**
 * Calculate angle between two points
 */
function calculateAngle(point1, point2) {
    const dx = point2.x - point1.x;
    const dy = point2.y - point1.y;
    return Math.atan2(dy, dx);
}

/**
 * Update skeleton pose from MoveNet keypoints
 */
function updateSkeletonPose(keypoints) {
    if (!skeletonModel || keypoints.length === 0) return;

    const positions = keypointsTo3D(keypoints);

    // Get key positions
    const leftShoulder = positions.left_shoulder;
    const rightShoulder = positions.right_shoulder;
    const leftHip = positions.left_hip;
    const rightHip = positions.right_hip;
    const nose = positions.nose;

    // Position the skeleton at the center of the body
    if (leftHip && rightHip) {
        const centerHip = new THREE.Vector3()
            .addVectors(leftHip, rightHip)
            .multiplyScalar(0.5);
        skeletonModel.position.copy(centerHip);
    }

    // Simple bone rotations (this is a simplified version)
    // In a full implementation, you'd use inverse kinematics or more sophisticated mapping

    // Rotate torso based on shoulder orientation
    if (leftShoulder && rightShoulder) {
        const shoulderAngle = calculateAngle(
            { x: leftShoulder.x, y: leftShoulder.y },
            { x: rightShoulder.x, y: rightShoulder.y }
        );

        // Apply rotation to spine/torso bones if they exist
        Object.keys(skeletonBones).forEach(boneName => {
            if (boneName.toLowerCase().includes('spine') ||
                boneName.toLowerCase().includes('chest')) {
                // Simplified rotation - would need proper mapping
                // skeletonBones[boneName].rotation.z = shoulderAngle;
            }
        });
    }

    // For now, just show the model in T-pose or default pose
    // Full IK implementation would go here
}

/**
 * Process pose and update 3D skeleton
 */
function processPose(poses) {
    if (!poses || poses.length === 0) {
        document.getElementById('poseConf').textContent = '0%';
        document.getElementById('keypointCount').textContent = '0';
        return;
    }

    const pose = poses[0];
    const keypoints = pose.keypoints;

    // Update skeleton
    updateSkeletonPose(keypoints);

    // Update UI stats
    let totalScore = 0;
    let visibleCount = 0;

    keypoints.forEach(kp => {
        if (kp.score > 0.3) {
            totalScore += kp.score;
            visibleCount++;
        }
    });

    const avgScore = visibleCount > 0 ? (totalScore / visibleCount * 100).toFixed(0) : 0;
    document.getElementById('poseConf').textContent = avgScore + '%';
    document.getElementById('keypointCount').textContent = visibleCount;
}

/**
 * Main detection loop
 */
async function detectPoseLoop() {
    if (!detector || !video.readyState === 4) {
        requestAnimationFrame(detectPoseLoop);
        return;
    }

    const poses = await detector.estimatePoses(video);
    processPose(poses);

    // Calculate FPS
    frameCount++;
    const now = Date.now();
    if (now - lastFrameTime >= 1000) {
        fps = frameCount;
        document.getElementById('fps').textContent = fps;
        frameCount = 0;
        lastFrameTime = now;
    }

    requestAnimationFrame(detectPoseLoop);
}

/**
 * Animation loop
 */
function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}

/**
 * Initialize UI controls
 */
function initControls() {
    document.getElementById('resetButton').addEventListener('click', () => {
        camera.position.set(0, 1, 3);
        controls.target.set(0, 1, 0);
        controls.update();
    });
}

/**
 * Update status UI
 */
function updateStatus(status, text) {
    const statusEl = document.getElementById('status');
    const statusTextEl = document.getElementById('statusText');
    statusEl.className = `status ${status}`;
    statusTextEl.textContent = text;
}

/**
 * Initialize the application
 */
async function init() {
    try {
        console.log('Initializing 3D Character Pose...');
        updateStatus('loading', 'Loading...');

        // Initialize webcam
        updateStatus('loading', 'Initializing camera...');
        await setupCamera();
        console.log('Camera initialized');

        // Initialize pose detector
        updateStatus('loading', 'Loading MoveNet model...');
        await setupPoseDetector();
        console.log('MoveNet loaded');

        // Initialize Three.js
        updateStatus('loading', 'Initializing 3D scene...');
        initThreeScene();
        console.log('3D scene initialized');

        // Load skeleton model
        updateStatus('loading', 'Loading 3D character...');
        await loadSkeletonModel();
        console.log('Skeleton loaded');

        // Initialize UI controls
        initControls();

        // Start loops
        updateStatus('ready', 'Ready!');
        detectPoseLoop();
        animate();

        console.log('Initialization complete!');
    } catch (error) {
        console.error('Initialization error:', error);
        updateStatus('error', `Error: ${error.message}`);
    }
}

// Start the application
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
