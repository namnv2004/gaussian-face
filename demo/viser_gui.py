import torch
import numpy as np
import viser
import time

# Global server instance
server = None
# Mock connection object to satisfy train.py checks
conn = True
# Handles for GUI elements
iteration_handle = None
loss_handle = None
point_count_handle = None
# Track auto-focus state
has_auto_focused = False

def init(host, port):
    global server, iteration_handle, loss_handle, point_count_handle
    print(f"[VISER] Initializing Server on {host}:{port}...")
    server = viser.ViserServer(host=host, port=port)
    print(f"[VISER] Server started at http://{host}:{port}")

    # Add a title
    server.gui.add_markdown("## Gaussian Face Training")
    
    # Add stats folder
    with server.gui.add_folder("Stats"):
        iteration_handle = server.gui.add_number("Iteration", initial_value=0, disabled=True)
        loss_handle = server.gui.add_number("Loss", initial_value=0.0, disabled=True)
        point_count_handle = server.gui.add_number("Points", initial_value=0, disabled=True)
    
    # Add Focus Button
    focus_button = server.gui.add_button("Focus on Face", icon=viser.Icon.CAMERA)
    
    @focus_button.on_click
    def _(event):
        # We need the current points to focus. 
        # Since we don't store them globally efficiently, we'll set a flag to focus on next update
        # OR better: we can't easily get points back from Viser.
        # Let's trigger a flag that update_point_cloud will check.
        global request_focus
        request_focus = True

# Flag to request focus on next update
request_focus = False

def try_connect(render_items):
    return True

def receive():
    # In Viser mode, we don't receive camera/commands from client like SIBR yet
    # We just return default values to let training proceed
    # Return: custom_cam, do_training, keep_alive, scaling_modifer, render_mode
    # IMPORTANT: Set keep_alive=False so train.py exits immediately after training iterations
    return None, True, False, 1.0, None

def update_point_cloud(gaussians, iteration):
    """Update point cloud visualization with current Gaussian positions"""
    global server, has_auto_focused, request_focus
    if server is None:
        return
    
    try:
        with torch.no_grad():
            xyz = gaussians.get_xyz.detach().cpu().numpy()
            num_points = len(xyz)
            
            # Generate colors from SH DC coefficients (features_dc)
            try:
                # SH constant for DC component
                C0 = 0.28209479177387814
                features_dc = gaussians._features_dc.detach().cpu().numpy().squeeze()
                
                # Convert SH to RGB
                colors = features_dc * C0 + 0.5
                colors = np.clip(colors, 0.0, 1.0)
            except Exception as e:
                print(f"[VISER] Color extraction failed: {e}, falling back to heatmap")
                colors = np.zeros((num_points, 3), dtype=np.float32)
                colors[:, 0] = (xyz[:, 2] - xyz[:, 2].min()) / (xyz[:, 2].max() - xyz[:, 2].min() + 1e-8)
                colors[:, 1] = 0.5

            # Filter low opacity points to prevent "blurry/piling up" look
            # Gaussian Splatting has many low-opacity points that look like opaque noise in Point Cloud mode
            try:
                opacities = gaussians.get_opacity.detach().cpu().numpy().flatten()
                # Threshold - hide points less than 10% opaque
                mask = opacities > 0.1
                xyz = xyz[mask]
                colors = colors[mask]
                num_points = len(xyz) 
            except Exception as e:
                pass # If opacity read fails, proceed with all points

            # Subsample if too many points (for performance)
            max_points = 200_000 
            if num_points > max_points:
                stride = max(1, num_points // max_points)
                xyz = xyz[::stride]
                colors = colors[::stride]
            
            # Try to use Gaussian Splatting visualization (Viser > 0.1.20)
            use_gaussian_splatting = True           
            if use_gaussian_splatting:
                try:
                    # Extract Gaussian parameters
                    centers = xyz
                    opacities = gaussians.get_opacity.detach().cpu().numpy()
                    
                    # Compute Covariance 3x3
                    # get_covariance returns 4x4 matrix where top-left 3x3 is L (Scale * Rot)
                    cov_driver = gaussians.get_covariance(scaling_modifier=1.0).detach().cpu().numpy()
                    RS = cov_driver[:, :3, :3]
                    covariances = np.matmul(RS, np.transpose(RS, (0, 2, 1)))
                    
                    # Apply opacity mask to splats too (optional, but helps performance)
                    try:
                        mask = opacities.flatten() > 0.1
                        centers = centers[mask]
                        colors = colors[mask]
                        opacities = opacities[mask]
                        covariances = covariances[mask]
                        num_splats = len(centers)
                    except:
                        num_splats = len(centers)

                    # Subsample if too many splats (Viser is fast, but 1M+ can still be heavy)
                    max_splats = 10_000_000 
                    if num_splats > max_splats:
                        stride = max(1, num_splats // max_splats)
                        centers = centers[::stride]
                        colors = colors[::stride]
                        opacities = opacities[::stride]
                        covariances = covariances[::stride]

                    # IMPORTANT: Viser requires contiguous arrays
                    server.scene.add_gaussian_splats(
                        name="/gaussians",
                        centers=np.ascontiguousarray(centers.astype(np.float32)),
                        rgbs=np.ascontiguousarray(colors.astype(np.float32)),
                        opacities=np.ascontiguousarray(opacities.reshape(-1, 1).astype(np.float32)),
                        covariances=np.ascontiguousarray(covariances.astype(np.float32)),
                    )
                    
                    # If successful, we don't need point cloud
                    return 

                except Exception as e:
                    print(f"[VISER] Gaussian Splatting failed: {e}. Falling back to Point Cloud.")
                    # Fall through to point cloud code below

            # Convert colors to uint8
            colors_uint8 = (colors * 255).astype(np.uint8)
            
            # Subsample (already done above for 'xyz' and 'colors' if splatting skipped)
             
            # Add point cloud (Fallback)
            point_cloud_handle = server.scene.add_point_cloud(
                name="/gaussians",
                points=np.ascontiguousarray(xyz.astype(np.float32)),
                colors=np.ascontiguousarray(colors_uint8),
                point_size=0.001,
            )
            
            # Check if we should focus camera
            connected_clients = server.get_clients()
            should_focus = False
            
            # Case 1: Manual request
            if request_focus:
                should_focus = True
                request_focus = False
                
            # Case 2: Auto-focus if we have clients and haven't focused yet, OR if clients just joined
            # Ideally we only auto-focus once per session effectively. 
             # Reset auto-focus if we have clients but `has_auto_focused` is False
            if len(connected_clients) > 0 and not has_auto_focused:
                should_focus = True
                has_auto_focused = True
            
            if should_focus and len(xyz) > 0:
                center = xyz.mean(axis=0)
                min_pt = xyz.min(axis=0)
                max_pt = xyz.max(axis=0)
                size = np.linalg.norm(max_pt - min_pt)
                
                # Position closer: 0.8 * size
                offset = size * 0.8
                # Try to determine "front" - usually negative Z looking at center?
                position = center + np.array([0, 0, -offset])
                
                print(f"[VISER] Focusing camera on {center} with offset {offset}")
                
                 # Update all clients
                for client in connected_clients.values():
                    client.camera.position = position
                    client.camera.look_at = center
                    client.camera.up_direction = (0.0, -1.0, 0.0) # Try Y-down if face is inverted, or Y-up
            
            # Update stats
            if iteration_handle is not None:
                iteration_handle.value = iteration
            if point_count_handle is not None:
                point_count_handle.value = len(xyz)
                
    except Exception as e:
        print(f"[VISER] Update error: {e}")
        import traceback
        traceback.print_exc()

def send(net_image_bytes, source_path, metrics_dict):
    """Called by train.py to send metrics"""
    global server
    if server is None:
        return

    if "loss" in metrics_dict:
        try:
            if loss_handle is not None:
                loss_handle.value = float(metrics_dict["loss"])
        except:
            pass
            
    if "#" in metrics_dict:
        if point_count_handle is not None:
            point_count_handle.value = int(metrics_dict["#"])
