"""
WebSocket Server for Pose Detection Streaming
Captures webcam feed, runs YOLO v11 pose detection, and streams keypoints to frontend
"""
import asyncio
import json
import websockets
import time
from pose_detector import PoseDetector


class PoseStreamServer:
    def __init__(self, host='localhost', port=8765, camera_id=0, model_size='n'):
        """
        Initialize the pose streaming server

        Args:
            host: Server host (default localhost)
            port: WebSocket port (default 8765)
            camera_id: Camera device ID
            model_size: YOLO model size ('n', 's', 'm', 'l', 'x')
        """
        self.host = host
        self.port = port
        self.camera_id = camera_id
        self.model_size = model_size
        self.detector = None
        self.clients = set()
        self.running = False

    async def register(self, websocket):
        """Register a new client"""
        self.clients.add(websocket)
        print(f"Client connected. Total clients: {len(self.clients)}")

    async def unregister(self, websocket):
        """Unregister a client"""
        self.clients.remove(websocket)
        print(f"Client disconnected. Total clients: {len(self.clients)}")

    async def send_to_clients(self, message):
        """Send message to all connected clients"""
        if self.clients:
            # Send to all clients concurrently
            await asyncio.gather(
                *[client.send(message) for client in self.clients],
                return_exceptions=True
            )

    async def pose_detection_loop(self):
        """Main loop for pose detection and streaming"""
        print("Starting pose detection loop...")
        frame_count = 0
        fps_start_time = time.time()
        fps = 0

        while self.running:
            try:
                # Detect poses
                result = self.detector.detect_poses(confidence_threshold=0.3)

                if result is None:
                    print("Failed to capture frame")
                    await asyncio.sleep(0.1)
                    continue

                # Calculate FPS
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - fps_start_time)
                    fps_start_time = time.time()

                # Prepare data for frontend
                data = {
                    'type': 'pose_data',
                    'timestamp': time.time(),
                    'fps': round(fps, 1),
                    'frame_width': result['frame_width'],
                    'frame_height': result['frame_height'],
                    'poses': result['poses']
                }

                # Send to all connected clients
                if self.clients:
                    message = json.dumps(data)
                    await self.send_to_clients(message)

                # Small delay to control frame rate (~30 FPS)
                await asyncio.sleep(0.001)

            except Exception as e:
                print(f"Error in pose detection loop: {e}")
                await asyncio.sleep(0.1)

    async def handle_client(self, websocket):
        """Handle individual client connection"""
        await self.register(websocket)
        try:
            # Send initial connection message
            await websocket.send(json.dumps({
                'type': 'connected',
                'message': 'Connected to pose detection server'
            }))

            # Keep connection alive and handle incoming messages
            async for message in websocket:
                # Handle any client messages if needed
                try:
                    data = json.loads(message)
                    if data.get('type') == 'ping':
                        await websocket.send(json.dumps({'type': 'pong'}))
                except json.JSONDecodeError:
                    pass

        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            await self.unregister(websocket)

    async def start(self):
        """Start the WebSocket server"""
        print(f"Initializing pose detector (camera {self.camera_id}, model size: {self.model_size})...")
        self.detector = PoseDetector(camera_id=self.camera_id, model_size=self.model_size)
        self.running = True

        # Start pose detection loop
        detection_task = asyncio.create_task(self.pose_detection_loop())

        # Start WebSocket server
        print(f"Starting WebSocket server on ws://{self.host}:{self.port}")
        async with websockets.serve(self.handle_client, self.host, self.port):
            print("Server started! Waiting for connections...")
            await asyncio.Future()  # Run forever

    def stop(self):
        """Stop the server and cleanup"""
        print("Stopping server...")
        self.running = False
        if self.detector:
            self.detector.release()


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='YOLO v11 Pose Detection WebSocket Server')
    parser.add_argument('--host', default='localhost', help='Server host (default: localhost)')
    parser.add_argument('--port', type=int, default=8765, help='WebSocket port (default: 8765)')
    parser.add_argument('--camera', type=int, default=0, help='Camera device ID (default: 0)')
    parser.add_argument('--model-size', default='n', choices=['n', 's', 'm', 'l', 'x'],
                       help='YOLO model size: n=nano (fastest), s=small, m=medium, l=large, x=extra large (default: n)')

    args = parser.parse_args()

    server = PoseStreamServer(
        host=args.host,
        port=args.port,
        camera_id=args.camera,
        model_size=args.model_size
    )

    try:
        asyncio.run(server.start())
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.stop()


if __name__ == '__main__':
    main()
