/**
 * YOLO Pose + Fluid Simulation Interactive Art
 * Combines YOLO v11 pose detection with gpu-io fluid simulation
 */

// Configuration
const CONFIG = {
    websocketUrl: 'ws://localhost:8765',

    // Fluid simulation parameters
    trailLength: 15,
    renderMode: 'fluid',

    // Pose force parameters
    handForce: 3.0,        // Force multiplier for hands/arms
    bodyForce: 0.8,        // Force multiplier for body keypoints
    forceRadius: 30,       // Radius of force application
    velocityHistory: 3,    // Number of frames to track for velocity calculation

    // Color settings
    enableColor: true,
    handColor: [255, 100, 100],  // RGB for hand/arm keypoints
    bodyColor: [100, 150, 255],  // RGB for body keypoints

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

// Global state
let websocket = null;
let composer = null;
let simulationState = {};
let programs = {};
let keypointHistory = {};  // Track keypoint positions over time for velocity calculation

/**
 * Initialize gpu-io fluid simulation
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

    const canvas = document.createElement('canvas');
    document.getElementById('container').appendChild(canvas);

    composer = new GPUComposer({ canvas });

    // Calculate number of particles
    function calcNumParticles(width, height) {
        return Math.min(Math.ceil(width * height * CONFIG.PARTICLE_DENSITY), CONFIG.MAX_NUM_PARTICLES);
    }
    let NUM_PARTICLES = calcNumParticles(canvas.width, canvas.height);

    // Init state layers
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;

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

    // Initialize GPU programs
    initPrograms();

    // Initialize particles
    resetSimulation();

    // Start animation loop
    function animate() {
        updateFluidSimulation();
        requestAnimationFrame(animate);
    }
    animate();

    // Handle window resize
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
 * Initialize all GPU programs
 */
function initPrograms() {
    const { GPUProgram, INT, FLOAT, renderSignedAmplitudeProgram } = GPUIO;
    const canvas = composer.canvas;

    // Advection program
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

    // Divergence program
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

    // Jacobi program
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

    // Gradient subtraction program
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

    // Render particles program
    programs.renderParticles = new GPUProgram(composer, {
        name: 'renderParticles',
        fragmentShader: `
        #define FADE_TIME 0.1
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

    // Age particles program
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
        uniforms: [
            { name: 'u_ages', value: 0, type: INT },
        ],
    });

    // Advect particles program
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

    // Fade trails program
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

    // Render trails program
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
        uniforms: [
            { name: 'u_trailState', value: 0, type: INT },
        ],
    });

    // Render pressure
    programs.renderPressure = renderSignedAmplitudeProgram(composer, {
        name: 'renderPressure',
        type: simulationState.pressureState.type,
        scale: 0.5,
        component: 'x',
    });

    // Touch/force application program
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

/**
 * Update program uniforms after resize
 */
function updateProgramUniforms(width, height, velocityDimensions) {
    programs.advection.setUniform('u_dimensions', [width, height]);
    programs.advectParticles.setUniform('u_dimensions', [width, height]);

    const velocityPxSize = [1 / velocityDimensions[0], 1 / velocityDimensions[1]];
    programs.divergence2D.setUniform('u_pxSize', velocityPxSize);
    programs.jacobi.setUniform('u_pxSize', velocityPxSize);
    programs.gradientSubtraction.setUniform('u_pxSize', velocityPxSize);
}

/**
 * Reset particles
 */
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

/**
 * Reset entire simulation
 */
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
 * Update fluid simulation (called every frame)
 */
function updateFluidSimulation() {
    // Advect velocity
    composer.step({
        program: programs.advection,
        input: [simulationState.velocityState, simulationState.velocityState],
        output: simulationState.velocityState,
    });

    // Compute divergence
    composer.step({
        program: programs.divergence2D,
        input: simulationState.velocityState,
        output: simulationState.divergenceState,
    });

    // Compute pressure (Jacobi iterations)
    for (let i = 0; i < CONFIG.NUM_JACOBI_STEPS; i++) {
        composer.step({
            program: programs.jacobi,
            input: [simulationState.pressureState, simulationState.divergenceState],
            output: simulationState.pressureState,
        });
    }

    // Subtract pressure gradient
    composer.step({
        program: programs.gradientSubtraction,
        input: [simulationState.pressureState, simulationState.velocityState],
        output: simulationState.velocityState,
    });

    // Render based on mode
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
        // Age particles
        composer.step({
            program: programs.ageParticles,
            input: simulationState.particleAgeState,
            output: simulationState.particleAgeState,
        });

        // Fade trails
        composer.step({
            program: programs.fadeTrails,
            input: simulationState.trailState,
            output: simulationState.trailState,
        });

        // Advect and render particles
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

        // Render trails to screen
        composer.step({
            program: programs.renderTrails,
            input: simulationState.trailState,
        });
    }
}

/**
 * Apply force from a keypoint
 */
function applyKeypointForce(keypoint, prevPosition) {
    if (!prevPosition) return;

    const canvas = composer.canvas;
    const canvasHeight = canvas.clientHeight;

    // Calculate velocity
    const dx = keypoint.x - prevPosition.x;
    const dy = keypoint.y - prevPosition.y;

    // Skip if no movement
    if (Math.abs(dx) < 0.1 && Math.abs(dy) < 0.1) return;

    // Get force multiplier based on keypoint category
    const forceMultiplier = keypoint.category === 'arm_hand' ? CONFIG.handForce : CONFIG.bodyForce;

    // Set force vector
    programs.applyForce.setUniform('u_vector', [
        dx * forceMultiplier,
        -dy * forceMultiplier  // Invert Y for canvas coordinates
    ]);

    // Apply force at keypoint location
    composer.stepCircle({
        program: programs.applyForce,
        input: simulationState.velocityState,
        output: simulationState.velocityState,
        position: [keypoint.x, canvasHeight - keypoint.y],
        radius: CONFIG.forceRadius,
    });
}

/**
 * Process pose data and apply forces
 */
function processPoseData(data) {
    if (!data.poses || data.poses.length === 0) return;

    const currentTime = Date.now();

    // Process each detected person
    data.poses.forEach((pose, poseIdx) => {
        pose.keypoints.forEach(keypoint => {
            const keypointId = `pose${poseIdx}_kp${keypoint.index}`;

            // Initialize history if needed
            if (!keypointHistory[keypointId]) {
                keypointHistory[keypointId] = [];
            }

            // Add current position to history
            keypointHistory[keypointId].push({
                x: keypoint.x,
                y: keypoint.y,
                time: currentTime,
                category: keypoint.category
            });

            // Keep only recent history
            if (keypointHistory[keypointId].length > CONFIG.velocityHistory) {
                keypointHistory[keypointId].shift();
            }

            // Calculate average previous position for smoother velocity
            if (keypointHistory[keypointId].length >= 2) {
                const history = keypointHistory[keypointId];
                const prevPos = history[history.length - 2];

                applyKeypointForce(keypoint, prevPos);
            }
        });
    });

    // Clean up old keypoint histories
    Object.keys(keypointHistory).forEach(id => {
        const history = keypointHistory[id];
        if (history.length > 0 && currentTime - history[history.length - 1].time > 1000) {
            delete keypointHistory[id];
        }
    });

    // Update stats
    const totalKeypoints = data.poses.reduce((sum, pose) => sum + pose.keypoints.length, 0);
    document.getElementById('poseCount').textContent = data.poses.length;
    document.getElementById('keypointCount').textContent = totalKeypoints;
}

/**
 * Initialize WebSocket connection
 */
function initWebSocket() {
    const statusEl = document.getElementById('status');
    const statusTextEl = document.getElementById('statusText');

    function updateStatus(status, text) {
        statusEl.className = `status ${status}`;
        statusTextEl.textContent = text;
    }

    updateStatus('connecting', 'Connecting...');

    websocket = new WebSocket(CONFIG.websocketUrl);

    websocket.onopen = () => {
        console.log('WebSocket connected');
        updateStatus('connected', 'Connected');
    };

    websocket.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);

            if (data.type === 'pose_data') {
                processPoseData(data);
                document.getElementById('fps').textContent = data.fps || 0;
            } else if (data.type === 'connected') {
                console.log('Server:', data.message);
            }
        } catch (error) {
            console.error('Error processing message:', error);
        }
    };

    websocket.onerror = (error) => {
        console.error('WebSocket error:', error);
        updateStatus('disconnected', 'Connection Error');
    };

    websocket.onclose = () => {
        console.log('WebSocket disconnected');
        updateStatus('disconnected', 'Disconnected');

        // Try to reconnect after 3 seconds
        setTimeout(() => {
            if (websocket.readyState === WebSocket.CLOSED) {
                console.log('Attempting to reconnect...');
                initWebSocket();
            }
        }, 3000);
    };
}

/**
 * Initialize UI controls
 */
function initControls() {
    // Trail length
    const trailLengthSlider = document.getElementById('trailLength');
    const trailLengthValue = document.getElementById('trailLengthValue');
    trailLengthSlider.addEventListener('input', (e) => {
        CONFIG.trailLength = parseFloat(e.target.value);
        trailLengthValue.textContent = CONFIG.trailLength;
        programs.fadeTrails.setUniform('u_increment', -1 / CONFIG.trailLength);
    });

    // Render mode
    document.getElementById('renderMode').addEventListener('change', (e) => {
        CONFIG.renderMode = e.target.value;
    });

    // Hand force
    const handForceSlider = document.getElementById('handForce');
    const handForceValue = document.getElementById('handForceValue');
    handForceSlider.addEventListener('input', (e) => {
        CONFIG.handForce = parseFloat(e.target.value);
        handForceValue.textContent = CONFIG.handForce.toFixed(1);
    });

    // Body force
    const bodyForceSlider = document.getElementById('bodyForce');
    const bodyForceValue = document.getElementById('bodyForceValue');
    bodyForceSlider.addEventListener('input', (e) => {
        CONFIG.bodyForce = parseFloat(e.target.value);
        bodyForceValue.textContent = CONFIG.bodyForce.toFixed(1);
    });

    // Force radius
    const forceRadiusSlider = document.getElementById('forceRadius');
    const forceRadiusValue = document.getElementById('forceRadiusValue');
    forceRadiusSlider.addEventListener('input', (e) => {
        CONFIG.forceRadius = parseFloat(e.target.value);
        forceRadiusValue.textContent = CONFIG.forceRadius;
    });

    // Velocity history
    const velocityHistorySlider = document.getElementById('velocityHistory');
    const velocityHistoryValue = document.getElementById('velocityHistoryValue');
    velocityHistorySlider.addEventListener('input', (e) => {
        CONFIG.velocityHistory = parseInt(e.target.value);
        velocityHistoryValue.textContent = CONFIG.velocityHistory;
    });

    // Enable color
    document.getElementById('enableColor').addEventListener('change', (e) => {
        CONFIG.enableColor = e.target.checked;
    });

    // Reset button
    document.getElementById('resetButton').addEventListener('click', () => {
        resetSimulation();
    });
}

/**
 * Initialize the application
 */
function init() {
    console.log('Initializing YOLO Pose + Fluid Simulation...');

    // Initialize fluid simulation
    initFluidSimulation();

    // Initialize UI controls
    initControls();

    // Connect to WebSocket server
    initWebSocket();

    console.log('Initialization complete!');
}

// Start the application when the page loads
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
