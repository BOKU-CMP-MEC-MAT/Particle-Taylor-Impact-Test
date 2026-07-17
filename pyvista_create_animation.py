import pyvista as pv
import numpy as np
import argparse
import math

# ==========================================
# COMMAND LINE ARGUMENT PARSING
# ==========================================
parser = argparse.ArgumentParser(description="Live render Taylor impact FEA results.")
parser.add_argument("filename", type=str, help="Path to the EnSight .case file")
parser.add_argument("-o", "--output", type=str, default="taylor_impact.mp4", 
                    help="Output MP4 filename")
args = parser.parse_args()

# ==========================================
# CONFIGURATION
# ==========================================
filename = args.filename
output_file = args.output
warp_factor = 1.0  

disp_var = "smoothing_vertex_displacements"
scalar_var = "alphaP"
block_name = "PSET_all"

sargs = dict(
    title="plastic strain",
    title_font_size=32, 
    label_font_size=32, 
    vertical=True,
    position_x=0.05, 
    position_y=0.05, 
    height=0.5, 
    width=0.08        
)

# ==========================================
# INITIALIZATION & TIME SET SELECTION
# ==========================================
reader = pv.get_reader(filename)

try:
    best_set = 0
    max_steps = 0
    for i in range(5): 
        try:
            reader.set_active_time_set(i)
            current_steps = len(reader.time_values)
            if current_steps > max_steps:
                max_steps = current_steps
                best_set = i
        except Exception:
            break
            
    reader.set_active_time_set(best_set)
    print(f"Selected Time Set {best_set} with {max_steps} timesteps.")
except AttributeError:
    pass

available_times = np.array(reader.time_values)

plotter = pv.Plotter(window_size=[1280, 960], off_screen=True)
plotter.enable_depth_peeling(number_of_peels=4, occlusion_ratio=0.0)
plotter.enable_anti_aliasing('msaa')
plotter.open_movie(output_file, framerate=30)

rigid_plane = pv.Plane(center=(0, 0, -12), direction=(0, 0, 1), i_size=25.0, j_size=25.0)

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def extract_block(multiblock, name):
    for i in range(multiblock.n_blocks):
        b_name = multiblock.get_block_name(i)
        if b_name == name:
            return multiblock[i]
        if isinstance(multiblock[i], pv.MultiBlock):
            res = extract_block(multiblock[i], name)
            if res is not None:
                return res
    raise ValueError(f"Block '{name}' not found.")

def get_clean_quad_surface(mesh):
    try:
        return mesh.extract_surface(nonlinear_subdivision=0)
    except TypeError:
        import vtk
        surface_filter = vtk.vtkDataSetSurfaceFilter()
        surface_filter.SetInputData(mesh)
        surface_filter.SetNonlinearSubdivisionLevel(0)
        surface_filter.Update()
        return pv.wrap(surface_filter.GetOutput())

# ==========================================
# PRE-CALCULATE GLOBAL LIMITS & FRAME INDICES
# ==========================================
print("Scanning final timestep for colorbar limits...")
reader.set_active_time_value(available_times[-1])
final_block = extract_block(reader.read(), block_name)
if scalar_var in final_block.cell_data:
    final_block = final_block.cell_data_to_point_data()

max_scalar = float(final_block.point_data[scalar_var].max()) if scalar_var in final_block.point_data else 1.0
if max_scalar <= 0.0: max_scalar = 1.0

target_frames = 120
if len(available_times) > target_frames:
    indices = np.linspace(0, len(available_times) - 1, target_frames).astype(int)
    render_times = available_times[indices]
else:
    render_times = available_times

# ==========================================
# MASTER RENDER PIPELINE
# ==========================================
first_frame_flag = True

def draw_frame(t, stay_opacity=1.0, fade_opacity=1.0, cam_pos=None):
    global first_frame_flag
    
    reader.set_active_time_value(t)
    block = extract_block(reader.read(), block_name)
    
    if scalar_var in block.cell_data:
        block = block.cell_data_to_point_data()
    
    if disp_var in block.point_data:
        block.active_vectors_name = disp_var
        
    # 1. CLIP FIRST (On unwarped geometry)
    # This ensures the exact same initial cells are selected in every single frame
    vol_Q1 = block.clip(normal='-x', origin=(0, 0, 0), crinkle=True).clip(normal='-y', origin=(0, 0, 0), crinkle=True)
    vol_Q2 = block.clip(normal='x', origin=(0, 0, 0), crinkle=True).clip(normal='-y', origin=(0, 0, 0), crinkle=True)
    vol_Q3 = block.clip(normal='x', origin=(0, 0, 0), crinkle=True).clip(normal='y', origin=(0, 0, 0), crinkle=True)
    vol_Q4 = block.clip(normal='-x', origin=(0, 0, 0), crinkle=True).clip(normal='y', origin=(0, 0, 0), crinkle=True)
    
    # 2. WARP SECOND (On the static sub-meshes)
    if disp_var in block.point_data:
        vol_Q1 = vol_Q1.warp_by_vector(factor=warp_factor)
        vol_Q2 = vol_Q2.warp_by_vector(factor=warp_factor)
        vol_Q3 = vol_Q3.warp_by_vector(factor=warp_factor)
        vol_Q4 = vol_Q4.warp_by_vector(factor=warp_factor)
        
        # Warp the full block once just to calculate accurate camera bounds on frame 1
        full_warped = block.warp_by_vector(factor=warp_factor)
    else:
        full_warped = block

    # 3. EXTRACT SURFACES
    surf_stay = get_clean_quad_surface(vol_Q4) 
    
    surf_fade1 = get_clean_quad_surface(vol_Q1)
    surf_fade2 = get_clean_quad_surface(vol_Q2)
    surf_fade3 = get_clean_quad_surface(vol_Q3)
    
    surf_fade = surf_fade1.merge([surf_fade2, surf_fade3])
    
    plotter.add_mesh(rigid_plane, color="gray", show_edges=True, edge_color="black",
                     reset_camera=False, name="impact_plane")

    if stay_opacity > 0:
        plotter.add_mesh(surf_stay, scalars=scalar_var, cmap="coolwarm", 
                         show_edges=True, edge_color="black", scalar_bar_args=sargs, 
                         reset_camera=False, clim=[0.0, max_scalar], name="cylinder_stay",
                         opacity=stay_opacity)
    else:
        plotter.remove_actor("cylinder_stay")

    if fade_opacity > 0:
        plotter.add_mesh(surf_fade, scalars=scalar_var, cmap="coolwarm", 
                         show_edges=True, edge_color="black", scalar_bar_args=sargs, 
                         reset_camera=False, clim=[0.0, max_scalar], name="cylinder_fade",
                         opacity=fade_opacity)
    else:
        plotter.remove_actor("cylinder_fade")
        
    if first_frame_flag:
        cam_dist = full_warped.length * 1.5
        plotter.camera.position = (cam_dist, cam_dist, cam_dist)
        plotter.camera.focal_point = (0.0, 0.0, -6.0)
        plotter.camera.up = (0.0, 0.0, 1.0) 
        plotter.camera.azimuth += 90.0 
        plotter.show(auto_close=False)
        first_frame_flag = False
    else:
        if cam_pos is not None:
            plotter.camera.position = tuple(cam_pos)
        plotter.update()
        
    plotter.write_frame()

# ==========================================
# ANIMATION SEQUENCE
# ==========================================
fade_steps = 45

print("Phase 1/6: Forward deformation...")
for t in render_times:
    draw_frame(t, stay_opacity=1.0, fade_opacity=1.0)

print("Phase 2/6: Backward deformation (Double Speed)...")
for t in render_times[::-2]:
    draw_frame(t, stay_opacity=1.0, fade_opacity=1.0)

base_cam_pos = np.array(plotter.camera.position)
focal_point = np.array(plotter.camera.focal_point)
target_cam_pos = focal_point + (base_cam_pos - focal_point) * 0.5 

print("Phase 3/6: Fading out 3/4 section and zooming in...")
for i in range(fade_steps):
    progress = i / float(fade_steps - 1)
    ease_progress = 0.5 * (1.0 - math.cos(progress * math.pi))
    op = 1.0 - ease_progress
    
    cur_cam_pos = base_cam_pos + ease_progress * (target_cam_pos - base_cam_pos)
    draw_frame(render_times[0], stay_opacity=1.0, fade_opacity=op, cam_pos=cur_cam_pos)

print("Phase 4/6: Forward deformation (Clipped Quarter)...")
for t in render_times:
    draw_frame(t, stay_opacity=1.0, fade_opacity=0.0, cam_pos=target_cam_pos)

print("Phase 5/6: Fading in full model and zooming out...")
for i in range(fade_steps):
    progress = i / float(fade_steps - 1)
    ease_progress = 0.5 * (1.0 - math.cos(progress * math.pi))
    
    cur_cam_pos = target_cam_pos + ease_progress * (base_cam_pos - target_cam_pos)
    draw_frame(render_times[-1], stay_opacity=1.0, fade_opacity=ease_progress, cam_pos=cur_cam_pos)

print("Phase 6/6: Spiraling rotation...")
rotation_frames = 180  # Slower rotation
for i in range(1, rotation_frames + 1):
    progress_prev = (i - 1) / rotation_frames
    progress_curr = i / rotation_frames
    
    ease_prev = 0.5 * (1.0 - math.cos(progress_prev * math.pi))
    ease_curr = 0.5 * (1.0 - math.cos(progress_curr * math.pi))
    
    azi_delta = 360.0 * (ease_curr - ease_prev)
    ele_delta = -45.0 * (ease_curr - ease_prev) # Deeper camera lowering
    
    plotter.camera.azimuth += azi_delta
    plotter.camera.elevation += ele_delta
    plotter.update()
    plotter.write_frame()

# ==========================================
# CLEANUP
# ==========================================
print(f"Rendering complete! Video saved as '{output_file}'.")
plotter.close()
