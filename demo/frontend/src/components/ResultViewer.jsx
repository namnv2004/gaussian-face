import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls';

export default function ResultViewer({ modelUrl }) {
    const containerRef = useRef(null);
    const [errorMsg, setErrorMsg] = useState(null);

    useEffect(() => {
        if (!containerRef.current) return;

        let renderer = null;
        let animationId = null;

        try {
            if (!modelUrl) return;

            if (!THREE || !PLYLoader || !OrbitControls) {
                throw new Error("Three.js imports failed. Check console.");
            }

            // Cleanup previous
            containerRef.current.innerHTML = '';

            // Scene Setup
            const scene = new THREE.Scene();
            scene.background = new THREE.Color(0x1a1a2e);

            // Camera
            const camera = new THREE.PerspectiveCamera(75, containerRef.current.clientWidth / containerRef.current.clientHeight, 0.1, 1000);
            camera.position.set(0, 0, 10);

            // Renderer
            renderer = new THREE.WebGLRenderer({ antialias: true });
            renderer.setSize(containerRef.current.clientWidth, containerRef.current.clientHeight);
            containerRef.current.appendChild(renderer.domElement);

            // Controls
            const controls = new OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;

            // Lights
            const ambientLight = new THREE.AmbientLight(0xffffff, 0.8);
            scene.add(ambientLight);

            const dirLight = new THREE.DirectionalLight(0xffffff, 1);
            dirLight.position.set(5, 10, 7);
            scene.add(dirLight);

            // Loader
            const loader = new PLYLoader();
            const fullUrl = `http://localhost:9001${modelUrl}`;
            console.log("Loading Mesh from:", fullUrl);

            loader.load(fullUrl, (geometry) => {
                console.log("Mesh loaded. Vertices:", geometry.attributes.position.count);

                // 1. Center the geometry
                geometry.computeBoundingSphere();
                geometry.computeBoundingBox();
                const center = geometry.boundingSphere.center;
                geometry.translate(-center.x, -center.y, -center.z);

                // 2. Normalize scale (fit to size 5)
                const radius = geometry.boundingSphere.radius;
                const scaleFactor = 5.0 / (radius || 1);
                geometry.scale(scaleFactor, scaleFactor, scaleFactor);

                // 3. Fix orientation - rotate 180 degrees on X axis
                geometry.rotateX(Math.PI);

                console.log("Normalized Geometry. Original Radius:", radius, "Scale Factor:", scaleFactor);

                // Reset Camera
                camera.position.set(0, 0, 10);
                camera.lookAt(0, 0, 0);
                controls.target.set(0, 0, 0);
                controls.update();

                // Use vertex colors from PLY file
                const hasColors = geometry.hasAttribute('color');
                console.log("Has vertex colors:", hasColors);

                let material;
                if (hasColors) {
                    material = new THREE.MeshBasicMaterial({
                        vertexColors: true,
                        side: THREE.DoubleSide
                    });
                } else {
                    material = new THREE.MeshStandardMaterial({
                        color: 0xcccccc,
                        side: THREE.DoubleSide,
                        flatShading: false
                    });
                }

                const mesh = new THREE.Mesh(geometry, material);
                scene.add(mesh);

                // Grid Helper (subtle)
                const gridHelper = new THREE.GridHelper(10, 10, 0x333355, 0x222244);
                scene.add(gridHelper);

            }, (xhr) => {
                if (xhr.total > 0) {
                    console.log((xhr.loaded / xhr.total * 100) + '% loaded');
                }
            }, (error) => {
                console.error("Load error:", error);
                setErrorMsg("Failed to load PLY: " + error.message);
            });

            // Animation Loop
            const animate = () => {
                animationId = requestAnimationFrame(animate);
                controls.update();
                renderer.render(scene, camera);
            };
            animate();

            // Handle Resize
            const handleResize = () => {
                if (!containerRef.current) return;
                camera.aspect = containerRef.current.clientWidth / containerRef.current.clientHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(containerRef.current.clientWidth, containerRef.current.clientHeight);
            };
            window.addEventListener('resize', handleResize);

            return () => {
                cancelAnimationFrame(animationId);
                window.removeEventListener('resize', handleResize);
                if (renderer) renderer.dispose();
            };

        } catch (err) {
            console.error(err);
            setErrorMsg(err.toString());
        }
    }, [modelUrl]);

    if (errorMsg) {
        return (
            <div className="w-full h-full bg-red-900/50 text-red-300 p-4 flex flex-col items-center justify-center">
                <h3 className="font-bold text-lg mb-2">Viewer Error</h3>
                <pre className="text-sm">{errorMsg}</pre>
            </div>
        );
    }

    return (
        <div className="w-full h-full" ref={containerRef} />
    );
}
