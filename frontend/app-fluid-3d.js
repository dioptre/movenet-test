/**
 * MoveNet Pose + Fluid Simulation + 3D Character
 * Browser-only version using TensorFlow.js MoveNet Lightning
 * 3D skeleton overlay on top of fluid simulation
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Configuration
const CONFIG = {
    // Fluid simulation parameters
    trailLength: 15,
    renderMode: 'fluid',

    // Pose force parameters
    handForce: 4.0,
    elbowForce: 2.0,
    bodyForce: 0.8,
    forceRadius: 35,

    // Fluid simulation constants
    PARTICLE_DENSITY: 0.1,
    MAX_NUM_PARTICLES: 100000,
    PARTICLE_LIFETIME: 1000,
    NUM_JACOBI_STEPS: 3,
    PRESSURE_CALC_ALPHA: -1,
    PRESSURE_CALC_BETA: 0.25,
    NUM_RENDER_STEPS: 3,
    VELOCITY_SCALE_FACTOR: 8,
    MAX_VELOCITY: 30,
    POSITION_NUM_COMPONENTS: 4,
};

// MoveNet keypoint indices and names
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

// Keypoint categories
const HAND_KEYPOINTS = [9, 10];  // Wrists
const ELBOW_KNEE_KEYPOINTS = [7, 8, 13, 14];  // Elbows and knees
const BODY_KEYPOINTS = [0, 1, 2, 3, 4, 5, 6, 11, 12, 15, 16];  // Rest

// Skeleton connections for drawing
const POSE_CONNECTIONS = [
    [0, 1], [0, 2], [1, 3], [2, 4],  // Head
    [5, 6],  // Shoulders
    [5, 7], [7, 9],  // Left arm
    [6, 8], [8, 10],  // Right arm
    [5, 11], [6, 12],  // Torso
    [11, 12],  // Hips
    [11, 13], [13, 15],  // Left leg
    [12, 14], [14, 16],  // Right leg
];

// Global state
let detector = null;
let video = null;
let composer = null;
let simulationState = {};
let programs = {};
let keypointHistory = {};
let lastFrameTime = Date.now();
let frameCount = 0;
let fps = 0;
let poseCanvas = null;
let poseCtx = null;
let showPose = true;
let latestPoses = null;  // Store latest detected poses for continuous redraw

// Three.js state
let scene, camera, renderer, controls;
let skeletonModel = null;
let show3D = true;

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
        modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
        modelUrl: 'models/movenet/model.json'
    };

    detector = await poseDetection.createDetector(model, detectorConfig);
    return detector;
}

/**
 * Initialize gpu-io fluid simulation (same as before)
 */
function initFluidSimulation() {
    const {
        GPUComposer,
        GPUProgram,
        GPULayer,
        SHORT,
        INT,
        FLOAT,
        REPEAT,
        NEAREST,
        LINEAR,
        renderSignedAmplitudeProgram,
    } = GPUIO;

    const canvas = document.getElementById('gpuCanvas');

    // Set initial canvas size to match window
    const width = window.innerWidth;
    const height = window.innerHeight;
    canvas.width = width;
    canvas.height = height;

    composer = new GPUComposer({ canvas });

    function calcNumParticles(width, height) {
        return Math.min(Math.ceil(width * height * CONFIG.PARTICLE_DENSITY), CONFIG.MAX_NUM_PARTICLES);
    }
    let NUM_PARTICLES = calcNumParticles(width, height);

    simulationState.velocityState = new GPULayer(composer, {
        name: 'velocity',
        dimensions: [Math.ceil(width / CONFIG.VELOCITY_SCALE_FACTOR), Math.ceil(height / CONFIG.VELOCITY_SCALE_FACTOR)],
        type: FLOAT,
        filter: LINEAR,
        numComponents: 2,
        wrapX: REPEAT,
        wrapY: REPEAT,
        numBuffers: 2,
    });

    simulationState.divergenceState = new GPULayer(composer, {
        name: 'divergence',
        dimensions: [simulationState.velocityState.width, simulationState.velocityState.height],
        type: FLOAT,
        filter: NEAREST,
        numComponents: 1,
        wrapX: REPEAT,
        wrapY: REPEAT,
    });

    simulationState.pressureState = new GPULayer(composer, {
        name: 'pressure',
        dimensions: [simulationState.velocityState.width, simulationState.velocityState.height],
        type: FLOAT,
        filter: NEAREST,
        numComponents: 1,
        wrapX: REPEAT,
        wrapY: REPEAT,
        numBuffers: 2,
    });

    simulationState.particlePositionState = new GPULayer(composer, {
        name: 'position',
        dimensions: NUM_PARTICLES,
        type: FLOAT,
        numComponents: CONFIG.POSITION_NUM_COMPONENTS,
        numBuffers: 2,
    });

    simulationState.particleInitialState = new GPULayer(composer, {
        name: 'initialPosition',
        dimensions: NUM_PARTICLES,
        type: FLOAT,
        numComponents: CONFIG.POSITION_NUM_COMPONENTS,
        numBuffers: 1,
    });

    simulationState.particleAgeState = new GPULayer(composer, {
        name: 'age',
        dimensions: NUM_PARTICLES,
        type: SHORT,
        numComponents: 1,
        numBuffers: 2,
    });

    simulationState.trailState = new GPULayer(composer, {
        name: 'trails',
        dimensions: [canvas.width, canvas.height],
        type: FLOAT,
        filter: NEAREST,
        numComponents: 1,
        numBuffers: 2,
    });

    initPrograms();
    resetSimulation();

    window.addEventListener('resize', () => {
        const width = window.innerWidth;
        const height = window.innerHeight;

        composer.resize([width, height]);

        const velocityDimensions = [
            Math.ceil(width / CONFIG.VELOCITY_SCALE_FACTOR),
            Math.ceil(height / CONFIG.VELOCITY_SCALE_FACTOR)
        ];

        simulationState.velocityState.resize(velocityDimensions);
        simulationState.divergenceState.resize(velocityDimensions);
        simulationState.pressureState.resize(velocityDimensions);
        simulationState.trailState.resize([width, height]);

        updateProgramUniforms(width, height, velocityDimensions);

        NUM_PARTICLES = calcNumParticles(width, height);
        resetParticles(NUM_PARTICLES, width, height);
    });

    return canvas;
}

/**
 * Initialize 3D scene with skeleton
 */
async function init3DScene() {
    console.log('🎭 Initializing 3D scene...');

    scene = new THREE.Scene();
    scene.background = null;

    const threeDCanvas = document.getElementById('threeDCanvas');
    const width = window.innerWidth;
    const height = window.innerHeight;

    camera = new THREE.PerspectiveCamera(25, width / height, 0.1, 1000);
    camera.position.set(0, 7.0, 160);
    camera.lookAt(0, 2.0, 0);

    renderer = new THREE.WebGLRenderer({ canvas: threeDCanvas, alpha: true, antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setClearColor(0x000000, 0);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 2.0, 0);
    controls.autoRotate = false;
    controls.enabled = true;
    controls.update();

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
    scene.add(ambientLight);

    const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
    dirLight.position.set(5, 10, 5);
    scene.add(dirLight);

    // Load skeleton
    console.log('💀 Loading skeleton model...');
    const loader = new GLTFLoader();

    return new Promise((resolve, reject) => {
        loader.load(
            'models/skeleton_rig.glb',
            (gltf) => {
                skeletonModel = gltf.scene;
                // Model's origin is at feet - lift it up so we can see it
                skeletonModel.position.set(0, 1.7, 0);
                skeletonModel.rotation.set(0, 0, 0);
                skeletonModel.scale.set(1, 1, 1);
                scene.add(skeletonModel);
                console.log('✓ Skeleton loaded at height 1.7!');

                // Log skeleton structure to debug
                console.log('=== Skeleton Structure ===');
                let boneCount = 0;
                let meshCount = 0;
                skeletonModel.traverse((obj) => {
                    if (obj.isBone) {
                        boneCount++;
                        if (boneCount <= 20) {  // Only log first 20
                            console.log(`Bone: ${obj.name}`);
                        }
                    }
                    if (obj.isSkinnedMesh) {
                        meshCount++;
                        console.log(`SkinnedMesh: ${obj.name} (bones: ${obj.skeleton?.bones?.length || 0})`);
                    }
                });
                console.log(`=== Total: ${boneCount} bones, ${meshCount} skinned meshes ===`);

                resolve();
            },
            undefined,
            (error) => {
                console.error('✗ Skeleton load error:', error);
                reject(error);
            }
        );
    });
}

/**
 * Initialize all GPU programs (same as before but condensed)
 */
function initPrograms() {
    const { GPUProgram, INT, FLOAT, renderSignedAmplitudeProgram } = GPUIO;
    const canvas = composer.canvas;

    programs.advection = new GPUProgram(composer, {
        name: 'advection',
        fragmentShader: `
        in vec2 v_uv;
        uniform sampler2D u_state;
        uniform sampler2D u_velocity;
        uniform vec2 u_dimensions;
        out vec2 out_state;
        void main() {
            out_state = texture(u_state, v_uv - texture(u_velocity, v_uv).xy / u_dimensions).xy;
        }`,
        uniforms: [
            { name: 'u_state', value: 0, type: INT },
            { name: 'u_velocity', value: 1, type: INT },
            { name: 'u_dimensions', value: [canvas.width, canvas.height], type: FLOAT },
        ],
    });

    programs.divergence2D = new GPUProgram(composer, {
        name: 'divergence2D',
        fragmentShader: `
        in vec2 v_uv;
        uniform sampler2D u_vectorField;
        uniform vec2 u_pxSize;
        out float out_divergence;
        void main() {
            float n = texture(u_vectorField, v_uv + vec2(0, u_pxSize.y)).y;
            float s = texture(u_vectorField, v_uv - vec2(0, u_pxSize.y)).y;
            float e = texture(u_vectorField, v_uv + vec2(u_pxSize.x, 0)).x;
            float w = texture(u_vectorField, v_uv - vec2(u_pxSize.x, 0)).x;
            out_divergence = 0.5 * (e - w + n - s);
        }`,
        uniforms: [
            { name: 'u_vectorField', value: 0, type: INT },
            { name: 'u_pxSize', value: [1 / simulationState.velocityState.width, 1 / simulationState.velocityState.height], type: FLOAT },
        ],
    });

    programs.jacobi = new GPUProgram(composer, {
        name: 'jacobi',
        fragmentShader: `
        in vec2 v_uv;
        uniform float u_alpha;
        uniform float u_beta;
        uniform vec2 u_pxSize;
        uniform sampler2D u_previousState;
        uniform sampler2D u_divergence;
        out vec4 out_jacobi;
        void main() {
            vec4 n = texture(u_previousState, v_uv + vec2(0, u_pxSize.y));
            vec4 s = texture(u_previousState, v_uv - vec2(0, u_pxSize.y));
            vec4 e = texture(u_previousState, v_uv + vec2(u_pxSize.x, 0));
            vec4 w = texture(u_previousState, v_uv - vec2(u_pxSize.x, 0));
            vec4 d = texture(u_divergence, v_uv);
            out_jacobi = (n + s + e + w + u_alpha * d) * u_beta;
        }`,
        uniforms: [
            { name: 'u_alpha', value: CONFIG.PRESSURE_CALC_ALPHA, type: FLOAT },
            { name: 'u_beta', value: CONFIG.PRESSURE_CALC_BETA, type: FLOAT },
            { name: 'u_pxSize', value: [1 / simulationState.velocityState.width, 1 / simulationState.velocityState.height], type: FLOAT },
            { name: 'u_previousState', value: 0, type: INT },
            { name: 'u_divergence', value: 1, type: INT },
        ],
    });

    programs.gradientSubtraction = new GPUProgram(composer, {
        name: 'gradientSubtraction',
        fragmentShader: `
        in vec2 v_uv;
        uniform vec2 u_pxSize;
        uniform sampler2D u_scalarField;
        uniform sampler2D u_vectorField;
        out vec2 out_result;
        void main() {
            float n = texture(u_scalarField, v_uv + vec2(0, u_pxSize.y)).r;
            float s = texture(u_scalarField, v_uv - vec2(0, u_pxSize.y)).r;
            float e = texture(u_scalarField, v_uv + vec2(u_pxSize.x, 0)).r;
            float w = texture(u_scalarField, v_uv - vec2(u_pxSize.x, 0)).r;
            out_result = texture2D(u_vectorField, v_uv).xy - 0.5 * vec2(e - w, n - s);
        }`,
        uniforms: [
            { name: 'u_pxSize', value: [1 / simulationState.velocityState.width, 1 / simulationState.velocityState.height], type: FLOAT },
            { name: 'u_scalarField', value: 0, type: INT },
            { name: 'u_vectorField', value: 1, type: INT },
        ],
    });

    programs.renderParticles = new GPUProgram(composer, {
        name: 'renderParticles',
        fragmentShader: `
        in vec2 v_uv;
        in vec2 v_uv_position;
        uniform isampler2D u_ages;
        uniform sampler2D u_velocity;
        out float out_state;
        void main() {
            float ageFraction = float(texture(u_ages, v_uv_position).x) / ${CONFIG.PARTICLE_LIFETIME.toFixed(1)};
            float opacity = mix(0.0, 1.0, min(ageFraction * 10.0, 1.0)) * mix(1.0, 0.0, max(ageFraction * 10.0 - 90.0, 0.0));
            vec2 velocity = texture(u_velocity, v_uv).xy;
            float multiplier = clamp(dot(velocity, velocity) * 0.05 + 0.7, 0.0, 1.0);
            out_state = opacity * multiplier;
        }`,
        uniforms: [
            { name: 'u_ages', value: 0, type: INT },
            { name: 'u_velocity', value: 1, type: INT },
        ],
    });

    programs.ageParticles = new GPUProgram(composer, {
        name: 'ageParticles',
        fragmentShader: `
        in vec2 v_uv;
        uniform isampler2D u_ages;
        out int out_age;
        void main() {
            int age = texture(u_ages, v_uv).x + 1;
            out_age = stepi(age, ${CONFIG.PARTICLE_LIFETIME}) * age;
        }`,
        uniforms: [{ name: 'u_ages', value: 0, type: INT }],
    });

    programs.advectParticles = new GPUProgram(composer, {
        name: 'advectParticles',
        fragmentShader: `
        in vec2 v_uv;
        uniform vec2 u_dimensions;
        uniform sampler2D u_positions;
        uniform sampler2D u_velocity;
        uniform isampler2D u_ages;
        uniform sampler2D u_initialPositions;
        out vec4 out_position;
        void main() {
            vec4 positionData = texture(u_positions, v_uv);
            vec2 absolute = positionData.rg;
            vec2 displacement = positionData.ba;
            vec2 position = absolute + displacement;
            vec2 pxSize = 1.0 / u_dimensions;
            vec2 velocity1 = texture(u_velocity, position * pxSize).xy;
            vec2 halfStep = position + velocity1 * 0.5 * ${1 / CONFIG.NUM_RENDER_STEPS};
            vec2 velocity2 = texture(u_velocity, halfStep * pxSize).xy;
            displacement += velocity2 * ${1 / CONFIG.NUM_RENDER_STEPS};
            float shouldMerge = step(20.0, dot(displacement, displacement));
            absolute = mod(absolute + shouldMerge * displacement + u_dimensions, u_dimensions);
            displacement *= (1.0 - shouldMerge);
            int shouldReset = stepi(texture(u_ages, v_uv).x, 1);
            out_position = mix(vec4(absolute, displacement), texture(u_initialPositions, v_uv), float(shouldReset));
        }`,
        uniforms: [
            { name: 'u_positions', value: 0, type: INT },
            { name: 'u_velocity', value: 1, type: INT },
            { name: 'u_ages', value: 2, type: INT },
            { name: 'u_initialPositions', value: 3, type: INT },
            { name: 'u_dimensions', value: [canvas.width, canvas.height], type: FLOAT },
        ],
    });

    programs.fadeTrails = new GPUProgram(composer, {
        name: 'fadeTrails',
        fragmentShader: `
        in vec2 v_uv;
        uniform sampler2D u_image;
        uniform float u_increment;
        out float out_color;
        void main() {
            out_color = max(texture(u_image, v_uv).x + u_increment, 0.0);
        }`,
        uniforms: [
            { name: 'u_image', value: 0, type: INT },
            { name: 'u_increment', value: -1 / CONFIG.trailLength, type: FLOAT },
        ],
    });

    programs.renderTrails = new GPUProgram(composer, {
        name: 'renderTrails',
        fragmentShader: `
        in vec2 v_uv;
        uniform sampler2D u_trailState;
        out vec4 out_color;
        void main() {
            vec3 background = vec3(0.98, 0.922, 0.843);
            vec3 particle = vec3(0, 0, 0.2);
            out_color = vec4(mix(background, particle, texture(u_trailState, v_uv).x), 1);
        }`,
        uniforms: [{ name: 'u_trailState', value: 0, type: INT }],
    });

    programs.renderPressure = renderSignedAmplitudeProgram(composer, {
        name: 'renderPressure',
        type: simulationState.pressureState.type,
        scale: 0.5,
        component: 'x',
    });

    programs.applyForce = new GPUProgram(composer, {
        name: 'applyForce',
        fragmentShader: `
        in vec2 v_uv;
        in vec2 v_uv_local;
        uniform sampler2D u_velocity;
        uniform vec2 u_vector;
        out vec2 out_velocity;
        void main() {
            vec2 radialVec = (v_uv_local * 2.0 - 1.0);
            float radiusSq = dot(radialVec, radialVec);
            vec2 velocity = texture(u_velocity, v_uv).xy + (1.0 - radiusSq) * u_vector;
            float velocityMag = length(velocity);
            out_velocity = velocity / velocityMag * min(velocityMag, ${CONFIG.MAX_VELOCITY.toFixed(1)});
        }`,
        uniforms: [
            { name: 'u_velocity', value: 0, type: INT },
            { name: 'u_vector', value: [0, 0], type: FLOAT },
        ],
    });
}

function updateProgramUniforms(width, height, velocityDimensions) {
    programs.advection.setUniform('u_dimensions', [width, height]);
    programs.advectParticles.setUniform('u_dimensions', [width, height]);
    const velocityPxSize = [1 / velocityDimensions[0], 1 / velocityDimensions[1]];
    programs.divergence2D.setUniform('u_pxSize', velocityPxSize);
    programs.jacobi.setUniform('u_pxSize', velocityPxSize);
    programs.gradientSubtraction.setUniform('u_pxSize', velocityPxSize);
}

function resetParticles(numParticles, width, height) {
    const positions = new Float32Array(numParticles * 4);
    for (let i = 0; i < positions.length / 4; i++) {
        positions[CONFIG.POSITION_NUM_COMPONENTS * i] = Math.random() * width;
        positions[CONFIG.POSITION_NUM_COMPONENTS * i + 1] = Math.random() * height;
    }
    simulationState.particlePositionState.resize(numParticles, positions);
    simulationState.particleInitialState.resize(numParticles, positions);
    const ages = new Int16Array(numParticles);
    for (let i = 0; i < numParticles; i++) {
        ages[i] = Math.round(Math.random() * CONFIG.PARTICLE_LIFETIME);
    }
    simulationState.particleAgeState.resize(numParticles, ages);
}

function resetSimulation() {
    const width = composer.canvas.width;
    const height = composer.canvas.height;
    const numParticles = Math.min(
        Math.ceil(width * height * CONFIG.PARTICLE_DENSITY),
        CONFIG.MAX_NUM_PARTICLES
    );
    resetParticles(numParticles, width, height);
    keypointHistory = {};
}

/**
 * Update fluid simulation
 */
function updateFluidSimulation() {
    composer.step({
        program: programs.advection,
        input: [simulationState.velocityState, simulationState.velocityState],
        output: simulationState.velocityState,
    });

    composer.step({
        program: programs.divergence2D,
        input: simulationState.velocityState,
        output: simulationState.divergenceState,
    });

    for (let i = 0; i < CONFIG.NUM_JACOBI_STEPS; i++) {
        composer.step({
            program: programs.jacobi,
            input: [simulationState.pressureState, simulationState.divergenceState],
            output: simulationState.pressureState,
        });
    }

    composer.step({
        program: programs.gradientSubtraction,
        input: [simulationState.pressureState, simulationState.velocityState],
        output: simulationState.velocityState,
    });

    if (CONFIG.renderMode === 'pressure') {
        composer.step({
            program: programs.renderPressure,
            input: simulationState.pressureState,
        });
    } else if (CONFIG.renderMode === 'velocity') {
        composer.drawLayerAsVectorField({
            layer: simulationState.velocityState,
            vectorSpacing: 10,
            vectorScale: 2.5,
            color: [0, 0, 0],
        });
    } else {
        composer.step({
            program: programs.ageParticles,
            input: simulationState.particleAgeState,
            output: simulationState.particleAgeState,
        });

        composer.step({
            program: programs.fadeTrails,
            input: simulationState.trailState,
            output: simulationState.trailState,
        });

        for (let i = 0; i < CONFIG.NUM_RENDER_STEPS; i++) {
            composer.step({
                program: programs.advectParticles,
                input: [
                    simulationState.particlePositionState,
                    simulationState.velocityState,
                    simulationState.particleAgeState,
                    simulationState.particleInitialState
                ],
                output: simulationState.particlePositionState,
            });

            composer.drawLayerAsPoints({
                layer: simulationState.particlePositionState,
                program: programs.renderParticles,
                input: [simulationState.particleAgeState, simulationState.velocityState],
                output: simulationState.trailState,
                wrapX: true,
                wrapY: true,
            });
        }

        composer.step({
            program: programs.renderTrails,
            input: simulationState.trailState,
        });
    }
}

/**
 * Apply force from a keypoint
 */
function applyKeypointForce(keypoint, prevPosition, forceMultiplier) {
    if (!prevPosition) return;

    const canvas = composer.canvas;
    const canvasHeight = canvas.clientHeight;
    const canvasWidth = canvas.clientWidth;

    // Scale from video coordinates to canvas coordinates and mirror horizontally
    const x = canvasWidth - (keypoint.x * canvasWidth / video.videoWidth);
    const y = keypoint.y * canvasHeight / video.videoHeight;
    const prevX = canvasWidth - (prevPosition.x * canvasWidth / video.videoWidth);
    const prevY = prevPosition.y * canvasHeight / video.videoHeight;

    const dx = x - prevX;
    const dy = y - prevY;

    if (Math.abs(dx) < 0.1 && Math.abs(dy) < 0.1) return;

    programs.applyForce.setUniform('u_vector', [
        dx * forceMultiplier,
        -dy * forceMultiplier
    ]);

    composer.stepCircle({
        program: programs.applyForce,
        input: simulationState.velocityState,
        output: simulationState.velocityState,
        position: [x, canvasHeight - y],
        diameter: CONFIG.forceRadius * 2,
    });
}

/**
 * Draw pose skeleton on overlay canvas
 */
function drawPoseSkeleton(poses) {
    if (!showPose || !poseCanvas || !poses || poses.length === 0) {
        if (!showPose && poseCanvas) {
            poseCtx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
        }
        return;
    }

    // Clear canvas
    poseCtx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);

    // Semi-transparent background for better visibility (optional)
    // poseCtx.fillStyle = 'rgba(0, 0, 0, 0.3)';
    // poseCtx.fillRect(0, 0, poseCanvas.width, poseCanvas.height);

    const pose = poses[0];
    const keypoints = pose.keypoints;

    const canvasWidth = poseCanvas.width;
    const canvasHeight = poseCanvas.height;

    // Draw connections (skeleton lines)
    poseCtx.lineWidth = 6;
    POSE_CONNECTIONS.forEach(([i, j]) => {
        const kp1 = keypoints[i];
        const kp2 = keypoints[j];

        if (kp1.score > 0.3 && kp2.score > 0.3) {
            // Mirror horizontally to match fluid movements
            const x1 = canvasWidth - (kp1.x * canvasWidth / video.videoWidth);
            const y1 = kp1.y * canvasHeight / video.videoHeight;
            const x2 = canvasWidth - (kp2.x * canvasWidth / video.videoWidth);
            const y2 = kp2.y * canvasHeight / video.videoHeight;

            // Draw line with shadow for better visibility
            poseCtx.shadowColor = 'rgba(0, 0, 0, 0.8)';
            poseCtx.shadowBlur = 4;
            poseCtx.strokeStyle = '#00ff00';
            poseCtx.beginPath();
            poseCtx.moveTo(x1, y1);
            poseCtx.lineTo(x2, y2);
            poseCtx.stroke();
        }
    });

    // Reset shadow
    poseCtx.shadowColor = 'transparent';
    poseCtx.shadowBlur = 0;

    // Draw keypoints (circles at joints)
    keypoints.forEach((keypoint, idx) => {
        if (keypoint.score > 0.3) {
            // Mirror horizontally
            const x = canvasWidth - (keypoint.x * canvasWidth / video.videoWidth);
            const y = keypoint.y * canvasHeight / video.videoHeight;

            // Color code by category
            if (HAND_KEYPOINTS.includes(idx)) {
                poseCtx.fillStyle = '#ff0000';  // Red for hands
            } else if (ELBOW_KNEE_KEYPOINTS.includes(idx)) {
                poseCtx.fillStyle = '#ffff00';  // Yellow for elbows/knees
            } else {
                poseCtx.fillStyle = '#00ff00';  // Green for body
            }

            // Draw filled circle
            poseCtx.beginPath();
            poseCtx.arc(x, y, 10, 0, 2 * Math.PI);
            poseCtx.fill();

            // Draw white outline for better visibility
            poseCtx.strokeStyle = '#ffffff';
            poseCtx.lineWidth = 3;
            poseCtx.stroke();
        }
    });
}

/**
 * Process pose and apply forces
 */
function processPose(poses) {
    if (!poses || poses.length === 0) return;

    // Draw pose skeleton
    drawPoseSkeleton(poses);

    const pose = poses[0];  // Single pose detection
    const keypoints = pose.keypoints;

    let totalScore = 0;
    let visibleCount = 0;

    keypoints.forEach((keypoint, idx) => {
        if (keypoint.score > 0.3) {
            const keypointId = `kp${idx}`;

            if (!keypointHistory[keypointId]) {
                keypointHistory[keypointId] = [];
            }

            keypointHistory[keypointId].push({
                x: keypoint.x,
                y: keypoint.y,
                time: Date.now()
            });

            if (keypointHistory[keypointId].length > 3) {
                keypointHistory[keypointId].shift();
            }

            if (keypointHistory[keypointId].length >= 2) {
                const history = keypointHistory[keypointId];
                const prevPos = history[history.length - 2];

                // Determine force multiplier based on keypoint type
                let forceMultiplier;
                if (HAND_KEYPOINTS.includes(idx)) {
                    forceMultiplier = CONFIG.handForce;
                } else if (ELBOW_KNEE_KEYPOINTS.includes(idx)) {
                    forceMultiplier = CONFIG.elbowForce;
                } else {
                    forceMultiplier = CONFIG.bodyForce;
                }

                applyKeypointForce(keypoint, prevPos, forceMultiplier);
            }

            totalScore += keypoint.score;
            visibleCount++;
        }
    });

    // Update UI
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

    // Store latest poses for continuous redraw in animation loop
    latestPoses = poses;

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
 * Animate skeleton using IK CONTROL bones
 */
function animateSkeleton(poses) {
    if (!skeletonModel || !poses || poses.length === 0) return;

    const pose = poses[0];
    const keypoints = pose.keypoints;
    const THRESHOLD = 0.3;

    // Helper to find a bone
    function getBone(pattern) {
        let found = null;
        skeletonModel.traverse((bone) => {
            if (bone.name.toLowerCase().includes(pattern.toLowerCase())) {
                found = bone;
            }
        });
        return found;
    }

    // Helper to convert 2D screen to 3D world position
    function screenTo3D(keypoint, baseY = 1.7) {
        if (keypoint.score < THRESHOLD) return null;

        // Map screen coordinates to world space
        const x = (keypoint.x / video.videoWidth - 0.5) * 2.5;
        const y = baseY - (keypoint.y / video.videoHeight) * 2;  // Invert Y, scale from skeleton root
        return { x, y };
    }

    // Position CONTROL bones (IK targets)

    // Neck/Head
    const nose = keypoints[0];
    if (nose.score > THRESHOLD) {
        const neckBone = getBone('CONTROL_NECK');
        if (neckBone) {
            const pos = screenTo3D(nose, 1.7);
            if (pos) {
                neckBone.position.set(pos.x, pos.y, 0);
                neckBone.updateMatrix();
            }
        }
    }

    // Chest
    const shoulderL = keypoints[5];
    const shoulderR = keypoints[6];
    if (shoulderL.score > THRESHOLD && shoulderR.score > THRESHOLD) {
        const chestBone = getBone('CONTROL_CHEST');
        if (chestBone) {
            const avgY = (shoulderL.y + shoulderR.y) / 2;
            const avgX = (shoulderL.x + shoulderR.x) / 2;
            const tempKp = { x: avgX, y: avgY, score: 1.0 };
            const pos = screenTo3D(tempKp, 1.3);
            if (pos) {
                chestBone.position.set(pos.x, pos.y, 0);
                chestBone.updateMatrix();
            }
        }
    }

    // Hips
    const hipL = keypoints[11];
    const hipR = keypoints[12];
    if (hipL.score > THRESHOLD && hipR.score > THRESHOLD) {
        const hipsBone = getBone('CONTROL_HIPS');
        if (hipsBone) {
            const avgY = (hipL.y + hipR.y) / 2;
            const avgX = (hipL.x + hipR.x) / 2;
            const tempKp = { x: avgX, y: avgY, score: 1.0 };
            const pos = screenTo3D(tempKp, 0.8);
            if (pos) {
                hipsBone.position.set(pos.x, pos.y, 0);
                hipsBone.updateMatrix();
            }
        }
    }

    // Right foot
    const rightAnkle = keypoints[16];
    if (rightAnkle.score > THRESHOLD) {
        const footBone = getBone('CONTROL_FOOTR');
        if (footBone) {
            const pos = screenTo3D(rightAnkle, 0.0);
            if (pos) {
                footBone.position.set(pos.x, pos.y, 0);
                footBone.updateMatrix();
            }
        }
    }

    // Left foot
    const leftAnkle = keypoints[15];
    if (leftAnkle.score > THRESHOLD) {
        const footBone = getBone('CONTROL_FOOTL');
        if (footBone) {
            const pos = screenTo3D(leftAnkle, 0.0);
            if (pos) {
                footBone.position.set(pos.x, pos.y, 0);
                footBone.updateMatrix();
            }
        }
    }

    // Update skeleton
    skeletonModel.updateMatrixWorld(true);
}

/**
 * Animation loop for fluid simulation + 3D
 */
function animate() {
    updateFluidSimulation();

    // Redraw pose skeleton every frame
    if (latestPoses) {
        drawPoseSkeleton(latestPoses);
        // Animate 3D skeleton if enabled
        if (show3D) {
            animateSkeleton(latestPoses);
        }
    }

    // Render 3D scene
    if (show3D && renderer) {
        // Update controls for camera interaction
        if (controls) {
            controls.update();
        }
        renderer.render(scene, camera);
    }

    requestAnimationFrame(animate);
}

/**
 * Initialize UI controls
 */
function initControls() {
    // Trail length control
    const trailLengthSlider = document.getElementById('trailLength');
    if (trailLengthSlider) {
        const trailLengthValue = document.getElementById('trailLengthValue');
        trailLengthSlider.addEventListener('input', (e) => {
            CONFIG.trailLength = parseFloat(e.target.value);
            if (trailLengthValue) trailLengthValue.textContent = CONFIG.trailLength;
            programs.fadeTrails.setUniform('u_increment', -1 / CONFIG.trailLength);
        });
    }

    // Render mode control (optional)
    const renderMode = document.getElementById('renderMode');
    if (renderMode) {
        renderMode.addEventListener('change', (e) => {
            CONFIG.renderMode = e.target.value;
        });
    }

    // Hand force control
    const handForceSlider = document.getElementById('handForce');
    if (handForceSlider) {
        const handForceValue = document.getElementById('handForceValue');
        handForceSlider.addEventListener('input', (e) => {
            CONFIG.handForce = parseFloat(e.target.value);
            if (handForceValue) handForceValue.textContent = CONFIG.handForce.toFixed(1);
        });
    }

    // Elbow force control (optional)
    const elbowForceSlider = document.getElementById('elbowForce');
    if (elbowForceSlider) {
        const elbowForceValue = document.getElementById('elbowForceValue');
        elbowForceSlider.addEventListener('input', (e) => {
            CONFIG.elbowForce = parseFloat(e.target.value);
            if (elbowForceValue) elbowForceValue.textContent = CONFIG.elbowForce.toFixed(1);
        });
    }

    // Body force control
    const bodyForceSlider = document.getElementById('bodyForce');
    if (bodyForceSlider) {
        const bodyForceValue = document.getElementById('bodyForceValue');
        bodyForceSlider.addEventListener('input', (e) => {
            CONFIG.bodyForce = parseFloat(e.target.value);
            if (bodyForceValue) bodyForceValue.textContent = CONFIG.bodyForce.toFixed(1);
        });
    }

    // Force radius control (optional)
    const forceRadiusSlider = document.getElementById('forceRadius');
    if (forceRadiusSlider) {
        const forceRadiusValue = document.getElementById('forceRadiusValue');
        forceRadiusSlider.addEventListener('input', (e) => {
            CONFIG.forceRadius = parseFloat(e.target.value);
            if (forceRadiusValue) forceRadiusValue.textContent = CONFIG.forceRadius;
        });
    }

    // Show video control (optional)
    const showVideo = document.getElementById('showVideo');
    if (showVideo) {
        showVideo.addEventListener('change', (e) => {
            const videoCanvas = document.getElementById('videoCanvas');
            if (videoCanvas) {
                videoCanvas.style.display = e.target.checked ? 'block' : 'none';
            }
        });
    }

    // Show pose control
    const showPoseCheckbox = document.getElementById('showPose');
    if (showPoseCheckbox) {
        showPoseCheckbox.addEventListener('change', (e) => {
            showPose = e.target.checked;
            if (!showPose && poseCanvas) {
                poseCtx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
            }
        });
    }

    // Show 3D control
    const show3DCheckbox = document.getElementById('show3D');
    if (show3DCheckbox) {
        show3DCheckbox.addEventListener('change', (e) => {
            show3D = e.target.checked;
        });
    }

    // Reset button
    const resetButton = document.getElementById('resetButton');
    if (resetButton) {
        resetButton.addEventListener('click', () => {
            if (camera) {
                camera.position.set(0, 7.0, 160);
                controls.target.set(0, 2.0, 0);
                controls.update();
            }
            resetSimulation();
        });
    }

    // Resize handler
    window.addEventListener('resize', () => {
        const threeDCanvas = document.getElementById('threeDCanvas');
        if (threeDCanvas && renderer && camera) {
            const width = window.innerWidth;
            const height = window.innerHeight;
            threeDCanvas.width = width;
            threeDCanvas.height = height;
            camera.aspect = width / height;
            camera.updateProjectionMatrix();
            renderer.setSize(width, height);
        }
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
        console.log('🚀 Initializing MoveNet + Fluid + 3D...');
        updateStatus('loading', 'Loading...');

        // Initialize webcam
        updateStatus('loading', 'Initializing camera...');
        await setupCamera();
        console.log('✓ Camera initialized');

        // Initialize pose detector
        updateStatus('loading', 'Loading MoveNet model...');
        await setupPoseDetector();
        console.log('✓ MoveNet loaded');

        // Initialize fluid simulation
        updateStatus('loading', 'Initializing fluid simulation...');
        initFluidSimulation();
        console.log('✓ Fluid simulation initialized');

        // Initialize 3D scene
        updateStatus('loading', 'Loading 3D character...');
        await init3DScene();
        console.log('✓ 3D scene initialized');

        // Initialize pose canvas
        poseCanvas = document.getElementById('poseCanvas');
        poseCanvas.width = window.innerWidth;
        poseCanvas.height = window.innerHeight;
        poseCtx = poseCanvas.getContext('2d');
        console.log('✓ Pose canvas initialized');

        // Handle pose canvas resize
        window.addEventListener('resize', () => {
            poseCanvas.width = window.innerWidth;
            poseCanvas.height = window.innerHeight;
        });

        // Initialize UI controls
        initControls();

        // Start loops
        updateStatus('ready', 'Ready!');
        console.log('✅ All systems ready!');
        detectPoseLoop();
        animate();

    } catch (error) {
        console.error('❌ Initialization error:', error);
        updateStatus('error', `Error: ${error.message}`);
    }
}

// Start the application when the page loads
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
