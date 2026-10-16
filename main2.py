import cv2
from pupil_apriltags import Detector
import os, os.path
from pathlib import Path
import numpy as np
import csv
import pyzed.sl as sl
import matplotlib.pyplot as plt
import pandas as pd
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import make_smoothing_spline
from scipy.spatial.transform import Rotation as R, Slerp
from mpl_toolkits.mplot3d import proj3d
import trimesh
from fast_simplification import simplify
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

print(cv2.__version__)
zed = sl.Camera()
init_params = sl.InitParameters()


img_path=Path(r"C:\Users\wehao\Downloads\Python\Markers")

def zed_picker(video_path, autoplay_choice):
        init_params.set_from_svo_file(str(video_path))
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL
        init_params.coordinate_units = sl.UNIT.METER
        err = zed.open(init_params)

        if err != sl.ERROR_CODE.SUCCESS:
            print("Could not open SVO2:", err)
            exit()
        runtime_params = sl.RuntimeParameters()
        depth_zed = sl.Mat()
        if autoplay_choice == 1:
            frame_choice_start = 0
            frame_choice_end = zed.get_svo_number_of_frames() - 1
        elif autoplay_choice == 2:
            frame_choice_start = int(input("Please put in an starting frame"))
            frame_choice_end = int(input("Please put in an ending frame"))

        
        zed.set_svo_position(frame_choice_start)
        cam_info = zed.get_camera_information()
        calib = cam_info.camera_configuration.calibration_parameters
        left_calibration = calib.left_cam
        right_calibration = calib.right_cam
        cameraMatrixLeft = np.array([
            [left_calibration.fx, 0,       left_calibration.cx],
            [0,       left_calibration.fy, left_calibration.cy],
            [0,       0,       1]
        ], dtype=np.float64)

        cameraMatrixRight = np.array([
            [right_calibration.fx, 0,       right_calibration.cx],
            [0,       right_calibration.fy, right_calibration.cy],
            [0,       0,       1]
        ], dtype=np.float64)
        distortionCoefficientsLeft = np.zeros(5)
        distortionCoefficientsRight = np.zeros(5)
        print("LEFT:", left_calibration.fx, left_calibration.fy, left_calibration.cx, left_calibration.cy)
        print("RIGHT:", right_calibration.fx, right_calibration.fy, right_calibration.cx, right_calibration.cy)

        

        zed_left = sl.Mat()
        zed_right = sl.Mat()
        
        data = {
        "cameraMatrixLeft": cameraMatrixLeft,
        "cameraMatrixRight": cameraMatrixRight,
        "distortionCoefficientsLeft": distortionCoefficientsLeft,
        "distortionCoefficientsRight": distortionCoefficientsRight,
        "frame_start": frame_choice_start,
        "frame_end": frame_choice_end,
        "zed_left": zed_left,
        "zed_right": zed_right,
        "depth": depth_zed,
        "runtime_params": runtime_params
    }

        return data

detector = Detector(
    families="tag36h11",
    nthreads=4,
    quad_decimate=1.0,     # belangrijk
    quad_sigma=0.0,
    refine_edges=1,
    decode_sharpening=0.25
)

sizeByShape = {
    "Square" : {12 : 0.036, 146 : 0.036, 173 : 0.036, 255 : 0.036, 206 : 0.036},
    "Dodecahedron" : {193 : 0.019, 556 : 0.019, 386 : 0.019, 462 : 0.019, 360 : 0.019, 340 : 0.019, 284 : 0.019, 70 : 0.019, 493 : 0.019, 300 : 0.019, 183 : 0.019},
    "Icosahedron" : {348 : 0.013, 495 : 0.013, 163 : 0.013, 392 : 0.013, 93 : 0.013, 123 : 0.013, 92 : 0.013, 290 : 0.013, 169 : 0.013, 12 : 0.013, 416 : 0.013, 394 : 0.013, 513 : 0.013, 203 : 0.013, 434 : 0.013, 380 : 0.013,
                     45 : 0.013, 33 : 0.013,576 : 0.013, 324 : 0.013, 494 : 0.01, 536 : 0.01, 321 : 0.01, 349 : 0.01, 586 : 0.01, 293 : 0.01, 582 : 0.01, 222 : 0.01, 18 : 0.01, 337 : 0.01, 339 : 0.01, 510 : 0.01},
    "Winged" : {341 : 0.065, 185 : 0.065, 24 : 0.065, 226 : 0.065, 547 : 0.065, 78 : 0.05, 511 : 0.05, 26 : 0.05, 438 : 0.05, 254 : 0.05, 69 : 0.05, 32 : 0.05, 200 : 0.05},
    "BasePlate" :{373 : 0.0792, 503  : 0.0792, 284 : 0.0792, 323 : 0.0792, 463 : 0.0792, 10 : 0.0792}
}




def Rz(rad):
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c,-s,0],
                     [s, c,0],
                     [0, 0,1]], float)

def apply_marker_yaw_to_T_marker_obj(T_marker_obj, yaw_deg):
    yaw = np.deg2rad(yaw_deg)
    T_corr = np.eye(4)
    T_corr[:3,:3] = Rz(yaw)

    return T_corr @ T_marker_obj 

def pose_delta(T_a, T_b):
    # returns translation diff (m) and rotation diff (deg)
    dT = np.linalg.inv(T_a) @ T_b
    dt = np.linalg.norm(dT[:3,3])
    R = dT[:3,:3]
    ang = np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))
    return dt, np.degrees(ang)

def load_marker_obj_dict(csv_path, obj_name="CoM"):
    out = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            name = row["name"].strip()
            if name.lower() == obj_name.lower():
                continue

            try:
                mid = int(name)
            except:
                continue

            tx = float(row["tx"]); ty = float(row["ty"]); tz = float(row["tz"])
            R = np.array([
                [float(row["r11"]), float(row["r12"]), float(row["r13"])],
                [float(row["r21"]), float(row["r22"]), float(row["r23"])],
                [float(row["r31"]), float(row["r32"]), float(row["r33"])],
            ], dtype=float)

            R[np.abs(R) < EPS] = 0.0
            t = np.array([tx, ty, tz], float)
            t[np.abs(t) < EPS] = 0.0
            T_marker_obj = np.eye(4)
            T_marker_obj[:3,:3] = R
            T_marker_obj[:3,3]  = t
            out[mid] = T_marker_obj

    return out

def get_depth(depth_map, pixels, radius = 3):
    x_corner = int(round(pixels[0]))
    y_corner = int(round(pixels[1]))

    y0 = max(0, y_corner - radius)
    y1 = min(depth_map.shape[0], y_corner + radius + 1)
    x0 = max(0, x_corner - radius)
    x1 = min(depth_map.shape[1], x_corner + radius + 1)
    patch = depth_map[y0:y1, x0:x1]
    valid = patch[
        np.isfinite(patch) &
        (patch > 0)
    ]
    if len(valid) == 0:
        return None
    
    return float(np.median(valid))

def best_yaw_for_marker(T_cam_obj_ref, T_cam_marker_meas_B, T_marker_obj_B):
    best = None
    for yaw_deg in (0, 90, 180, 270):
        T_marker_obj_try = apply_marker_yaw_to_T_marker_obj(T_marker_obj_B, yaw_deg)
        T_cam_marker_pred = T_cam_obj_ref @ np.linalg.inv(T_marker_obj_try)
        dt, dang = pose_delta(T_cam_marker_pred, T_cam_marker_meas_B)
        score = dang
        if best is None or score < best["score"]:
            best = {"yaw": yaw_deg, "dt": dt, "dang": dang, "score": score}
    return best

def choosePose(corners, imagePoints, cameraMatrix, distortionCoefficients):
    ok, rVecs, tVecs,_ = cv2.solvePnPGeneric(corners, imagePoints, cameraMatrix, distortionCoefficients,  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or len(rVecs) == 0:
        return None
    best = None
    error = 1e18

    for rVecs, tVecs in zip(rVecs, tVecs):
        if tVecs[2,0] <= 0:
            print("z negative -> corner order / pose ambiguity issue")
            continue
        projection, _ = cv2.projectPoints(corners, rVecs, tVecs, cameraMatrix, distortionCoefficients)
        projection = projection.reshape(-1,2)
        calculatedError = float(np.mean(np.linalg.norm(projection-imagePoints, axis=1)))
        if calculatedError <= error:
            error = calculatedError
            best = (rVecs, tVecs)
    return best


def getMarkerSize(markerId, shape):
    markerId = int(markerId)
    return sizeByShape.get(shape, {}).get(markerId, None)

def cornerStone(markerSize):
    h=markerSize/2
    return np.array([
        [-h,  h, 0.0],   # top-left
        [ h,  h, 0.0],   # top-right
        [ h, -h, 0.0],   # bottom-right
        [-h, -h, 0.0],   # bottom-left
    ], dtype=np.float32)

def referencePicker(mids, T_cam_marker_meas, marker_dict):
    bestA = None
    bestScore = float("inf")
    bestB = None
    for A in mids:
        T_cam_obj_ref = T_cam_marker_meas[A] @ marker_dict[A]
        totalScore = 0.0
        perB = {}
        for B in mids:
            if B == A:
                continue
            res = best_yaw_for_marker(T_cam_obj_ref, T_cam_marker_meas[B], marker_dict[B])
            score = res["dang"] + 50.0*res["dt"]
            totalScore += score
            perB[B] = res
        if totalScore < bestScore:
            bestScore = totalScore
            bestA = A
            bestB = perB
    return bestA, bestScore, bestB

def fuse_T(T_list):
    t = np.mean([t[:3,3] for t in T_list], axis = 0)
    Rsum = np.zeros((3,3), dtype = float)
    for T in T_list:

        Rsum += T[:3,:3]
    U,_,Vt = np.linalg.svd(Rsum)
    R =  U@Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    
    T = np.eye(4,4)
    T[:3,:3] = R
    T[:3,3] = t
    return T

def H_to_pose(H_matrix):
    rotation_matrix = H_matrix[:3,:3]
    qx, qy, qz, qw = R.from_matrix(rotation_matrix).as_quat()

    return np.array([qx, qy, qz, qw])


def markerPose(markerId, shape, markerCorner, markerMiddle, side, cameraMatrix, distortionCoefficients, T_cam_marker_meas):
    tagId =  int(markerId)
    Size = getMarkerSize(tagId, shape)

    if Size is None:
        print("not in working order")
        return
    
    CornerPoints = cornerStone(float(Size))
    CornerPoints = CornerPoints.reshape(4, 3).astype(np.float32)
    imagePoint = markerCorner[[3, 2, 1, 0]].astype(np.float32)
    for i, (x,y) in enumerate(markerCorner):
        cv2.putText(side, str(i), (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    cv2.putText(side, f"id={str(tagId)}" , (int(markerMiddle[0])+25, int(markerMiddle[1])),
    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    rVec_markers, tVec_markers = choosePose(CornerPoints, imagePoint, cameraMatrix, distortionCoefficients)
    R_cam_marker, _ = cv2.Rodrigues(rVec_markers.reshape(3,1))
    T = np.eye(4)
    T[:3,:3] = R_cam_marker
    T[:3,3]  = tVec_markers[:,0]
    T_cam_marker_meas[tagId] = T
    cv2.circle(side, center=(int(markerMiddle[0]), int(markerMiddle[1])), radius=5, color=(0, 250,0))
    cv2.drawFrameAxes(side, cameraMatrix, distortionCoefficients, rVec_markers, tVec_markers, 0.02)

def posePicker(mids_obj, T_cam_tracked_obj, side, cameraMatrix, distortionCoefficients, marker_dictionary, side_name):
    if len(mids_obj) < 2:
        if len(mids_obj) == 0:
            print("Consistency check skipped: <2 markers detected in left frame.")
            return None
        else:
            T_cam_obj = T_cam_tracked_obj[mids_obj[0]] @ marker_dictionary[mids_obj[0]]
            R_obj = T_cam_obj[:3, :3]
            T_obj = T_cam_obj[:3, 3]
            rVec_obj,_  =cv2.Rodrigues(R_obj)
            tVec_obj = T_obj
            cv2.drawFrameAxes(side, cameraMatrix, distortionCoefficients, rVec_obj, tVec_obj, 0.03)
            return T_cam_obj
    else:
        A, score, perB = referencePicker(mids_obj, T_cam_tracked_obj, marker_dictionary)
        inliers = [A]
        outliers = []
        for B, res in perB.items():
            if res["dang"] > 12.0 or res["dt"] > 0.02:
                outliers.append(B)
            else:
                inliers.append(B)
        
        print(side_name, " inliers:", inliers,"\n", side_name, " outliers:", outliers, "\n", sep="")


        T_list = [
    T_cam_tracked_obj[mid] @ marker_dictionary[mid]
    for mid in inliers
]
        T_cam_obj = fuse_T(T_list)
        R_obj= T_cam_obj[:3, :3]
        T_obj = T_cam_obj[:3, 3]
        rVec_obj,_  = cv2.Rodrigues(R_obj)
        tVec_obj = T_obj

        cv2.drawFrameAxes(side, cameraMatrix, distortionCoefficients, rVec_obj, tVec_obj, 0.05)

    return T_cam_obj

def figure_plotting(Tvec_pose, current_experiment_number, file_name, axes_choice, experiment, Roll = False):

    print("Total frames:", total_frames)
    step = 10
    
    valid_frames = [
        frame
        for frame in sorted(Tvec_pose.keys())
        if Tvec_pose[frame] is not None
    ]
    
    positions = np.array([
        Tvec_pose[frame][:3, 3]
        for frame in valid_frames
        if Tvec_pose[frame] is not None
    ])

    pose_data = np.array([
        H_to_pose(Tvec_pose[frame])
        for frame in valid_frames
        if Tvec_pose[frame] is not None
    ])

    experimental_data[f"experiment {experiment_i}"] = {
        "positions" : positions,
        "poses" : pose_data,
        "frames" : np.array(valid_frames),
        "csv" : None,
        "name" : None
    }
    start_frame = 0
    end_frame = len(valid_frames)-1


    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # if Roll:
    #     ax.set_title(f"{experiments[experiment_number-1]} experiment(n={Path(file_name).stem.split("_")[-1]})")
    #     x = np.zeros(len(valid_frames))
    #     y = np.zeros(len(valid_frames))
    #     z = np.zeros(len(valid_frames))

    # else:
        # ax.set_title(f"{experiments[experiment_number-1]} experiment(n={int(Path(file_name).stem.split("_")[-1])})")
    ax.set_title(f"{experiments[experiment_number-1]} experiment(n={(Path(file_name).stem.split("_")[-1])})")
    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]
    trajectory = np.column_stack([x,y,z])


    

    if experiment == "Straight":
        line = np.array([[x[0], y[0], z[0]],[x[0]-0.5, y[0], z[0]]])
        ax.plot(line[:,0], line[:,1], line[:,2], label = "Expected path")
        difference = np.sqrt((x[0]-0.5-x[-1])**2 + (y[0]-y[-1])**2 + (z[0]- z[-1])**2)
        ax.text(x[0]-0.5, y[0], z[0], f"Difference = {round(difference * 100, 2)} cm")
        ax.scatter(x[0]-0.5, y[0], z[0], label = "Expected end point")
    
    if not Roll and experiment != "Railroad" and (experiment != "Contour (HemiSphere)" or experiment != "Contour (Skates)"):
        ax.plot(x, y, z)
    
    if Roll:
        ax.scatter(x[0], y[0], z[0], label="Start")
        ax.scatter(x[0], y[0], z[0], label="End")
    else:
        ax.scatter(x[0], y[0], z[0], label="Start")
        ax.scatter(x[-1], y[-1], z[-1], label="End")
    max_range = max(
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min()
    )

    if axes_choice == 1:
        for i in range(0, len(valid_frames), step):
            frame = valid_frames[i]
            R_mat = Tvec_pose[frame][:3,:3]

            x_axis = R_mat[:, 0] * axis_length
            y_axis = R_mat[:, 1] * axis_length
            z_axis = R_mat[:, 2] * axis_length

            if Roll:
                axes = [
                    ("X", x_axis),
                    ("Y", y_axis),
                    ("Z", z_axis)
                ]
                arrow_length = 0.5
                for name, axis_vec in axes:
                    
                    ax.quiver(
                        x[i], y[i], z[i],
                        axis_vec[0], axis_vec[1], axis_vec[2],
                        length = arrow_length
                    )
                    tip = np.array([x[i], y[i], z[i]]) + axis_vec  * arrow_length

                    ax.text(
                        tip[0], tip[1], tip[2],
                        name
                    )

            else:
                ax.quiver(
                x[i], y[i], z[i],
                x_axis[0], x_axis[1], x_axis[2]
                )

                ax.quiver(
                    x[i], y[i], z[i],
                    y_axis[0], y_axis[1], y_axis[2]
                )

                ax.quiver(
                    x[i], y[i], z[i],
                    z_axis[0], z_axis[1], z_axis[2]
                )

        if Roll:
            start_frame = valid_frames[0]
            R_start = Tvec_pose[start_frame][:3, :3]
            x_axis = R_start[:, 0] * axis_length
            y_axis = R_start[:, 1] * axis_length
            z_axis = R_start[:, 2] * axis_length
            axes = [
                ("X", x_axis),
                ("Y", y_axis),
                ("Z", z_axis)
            ]
            for name, axis_vec in axes:
                ax.quiver(
                    x[0], y[0], z[0],
                    axis_vec[0], axis_vec[1], axis_vec[2],
                    linewidth = 5,
                    color = "green",
                    label = "Start"
                )

                tip = np.array([x[i], y[i], z[i]]) + axis_vec  * arrow_length

                ax.text(
                    tip[0], tip[1], tip[2],
                    name
                )
            ax.text(
                x[start_frame],
                y[start_frame],
                z[start_frame],
                "START"
            )


            end_frame = valid_frames[-1]
            R_end = Tvec_pose[end_frame][:3, :3]
            x_axis = R_end[:, 0] * axis_length
            y_axis = R_end[:, 1] * axis_length
            z_axis = R_end[:, 2] * axis_length

            axes = [
                ("X", x_axis),
                ("Y", y_axis),
                ("Z", z_axis)
            ]

            for name, axis_vec in axes:
                ax.quiver(
                    x[-1], y[-1], z[-1],
                    axis_vec[0], axis_vec[1], axis_vec[2],
                    linewidth = 5,
                    color = "black",
                    label = "End"
                )

                tip = np.array([x[i], y[i], z[i]]) + axis_vec  * arrow_length

                ax.text(
                    tip[0], tip[1], tip[2],
                    name
                )

            ax.text(
                x[end_frame],
                y[end_frame],
                z[end_frame],
                "END"
            )

    # Centre of each axis
    x_mid = (x.max() + x.min()) / 2
    y_mid = (y.max() + y.min()) / 2
    z_mid = (z.max() + z.min()) / 2

    half = max_range / 2

    ax.set_xlim(x_mid - half, x_mid + half)
    ax.set_ylim(y_mid - half, y_mid + half)
    ax.set_zlim(z_mid - half, z_mid + half)

    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.legend()
    if experiment == "Railroad":
        rectangle_corners = np.array([[x[0], y[0], z[0]],[x[0], y[0], z[0] +0.66], [x[0]-0.645, y[0], z[0]+0.66], [x[0]-0.645, y[0], z[0]], [x[0], y[0], z[0]]])
        corner_indices = []
        ax.plot(rectangle_corners[:,0], rectangle_corners[:,1], rectangle_corners[:,2], label = "Expected path")
        ax.view_init(elev=90, azim=90)

        print("Order: Top left -> Bottom left -> Bottom right -> Top right")
        i = 1
        errors = []
        closest_points = []
        for p in trajectory:
            segment_errors = []
            segment_closest_points = []
            for i in range(len(rectangle_corners) - 1):
                a = rectangle_corners[i]
                b = rectangle_corners[i + 1]    
                distance, closest = point_to_segment_distance(p, a, b)
                segment_errors.append(distance)
                segment_closest_points.append(closest)

            best_segment = np.argmin(segment_errors)
            errors.append(segment_errors[best_segment])
            closest_points.append(segment_closest_points[best_segment])

        errors = np.array(errors)
        errors = errors * 100
        closest_points = np.array(closest_points)
        scatter = ax.scatter(trajectory[:,0], trajectory[:,1], trajectory[:,2], c = errors, cmap = "viridis")

        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Distance to expected path [cm]")

    if experiment == "Contour (HemiSphere)" or experiment == "Contour (Skates)":
        mesh = trimesh.load("Franka Emika Skatebaan 750x150x230.stl")
        mesh.apply_scale(0.001)
        T = np.eye(4)
        T[:3,:3] = R.from_euler("x", 90, degrees=True).as_matrix()
        if experiment == "Contour (HemiSphere)": 
            T[:3,3] = [-.43, 0.6, 0.029]
        elif experiment == "Contour (Skates)":
            T[:3,3] = [-.41, 0.6, 0.029]
        mesh.apply_transform(T)
        corner_indices = []
        ax.view_init(elev=25, azim=90)

        print("Order: Top left -> Bottom left -> Bottom right -> Top right")
        i = 1
        errors = []
        closest_points, distances, triangle_ids = trimesh.proximity.closest_point(mesh, trajectory)
        errors = distances * 100
        scatter = ax.scatter(trajectory[:,0], trajectory[:,1], trajectory[:,2], c = errors, cmap = "viridis")

        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Distance to expected path [cm]")

        centers = mesh.triangles_center


        z_min = mesh.bounds[0, 2]
        z_max = mesh.bounds[1, 2]

        threshold = z_min + 0.15 * (z_max - z_min)
        centers = mesh.triangles_center
        normals = mesh.face_normals

        height_mask = centers[:, 2] > threshold
        normal_mask = normals[:, 2] > 0

        top_mask = height_mask & normal_mask

        top_triangles = mesh.triangles[top_mask]

        mesh_collection = Poly3DCollection(
            top_triangles,
            alpha=0.2,
            edgecolor="none"
        )

        ax.add_collection3d(mesh_collection)




    if experiment == "Rectangle":
        rectangle_corners = np.array([[x[0], y[0], z[0]],[x[0]-0.5, y[0], z[0]], [x[0]-0.5, y[0]-0.25, z[0]], [x[0], y[0]-0.25, z[0]], [x[0], y[0], z[0]]])
        corner_indices = []
        ax.plot(rectangle_corners[:,0], rectangle_corners[:,1], rectangle_corners[:,2], label = "Expected path")
        ax.view_init(elev=90, azim=-90)

        print("Order: Top left -> Bottom left -> Bottom right -> Top right")
        corner_points = plt.ginput(4, show_clicks = True, timeout = 0)
        x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
        corner_indices = []
        projected = ax.transData.transform(np.column_stack((x2, y2)))
        i = 1
        for cx, cy in corner_points:
            
            clicked = ax.transData.transform((cx, cy))
            distances = np.linalg.norm(projected - clicked, axis = 1)
            
            corner_indices = np.argmin(distances)
            measured = trajectory[corner_indices]
            expected = rectangle_corners[i]
            error = np.linalg.norm(measured - expected)
            i += 1
            ax.text(*measured, f"Difference = {round(error * 100, 2)} cm")
            ax.scatter(*measured, label = "Measured corner")


    plt.show(block = False)

def point_to_segment_distance(p, a, b):
    ab = b - a

    t = np.dot(p - a, ab) / np.dot(ab, ab)
    t = np.clip(t, 0, 1)

    closest = a + t * ab
    distance = np.linalg.norm(p - closest)

    return distance, closest
    
    
def process_frame(left_img, right_img, iteration, T_base_reference, shape, frame_contour_name = None, distance=None, tag=None, degrees=None):
        T_cam_marker_meas_right = {}
        T_cam_marker_meas_left = {}
        T_cam_base_right = {}
        mids_base_right = []
        mids_obj_right = []
        T_cam_base_left = {}
        mids_base_left = []
        mids_obj_left = []
        Tvec_ee_right = None
        Tvec_ee_left = None
        Tvec_base_left = None
        Tvec_base_obj_left = None
        Tvec_base_right = None
        Tvec_base_obj_right = None
        used_clahe_L = False
        used_clahe_R = False
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        left_g  = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        right_g = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
        dL = detector.detect(left_g)
        dR = detector.detect(right_g)

        if len(dL) == 0:
            dL = detector.detect(clahe.apply(left_g))
            used_clahe_L = True

        if len(dR) == 0:
            dR = detector.detect(clahe.apply(right_g))
            used_clahe_R = True

        tag_ids_left = [tag.tag_id for tag in dL]
        tag_ids_right = [tag.tag_id for tag in dR]

        print("\nMarkers detected left:", tag_ids_left)
        print("Markers detected right:", tag_ids_right)

        if len(dL) == 0:
            counters["left_missing"] += 1

        if len(dR) == 0:
            counters["right_missing"] += 1
        
        if shape == "Square":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\wehao\Downloads\Objects\Cubegeometry.coord_systems_rel_Apriltag_fileCoM_semicolon.csv", obj_name="CoM")
        elif shape == "Dodecahedron":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\wehao\Downloads\Objects\Dodecacorrect.coord_systems_rel_Apriltag_fileCoM_semicolon.csv", obj_name="CoM")
        elif shape == "Icosahedron":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\wehao\Downloads\Objects\Truncasted icosahedron.coord_systems_rel_Apriltag_fileCoM_semicolon.csv", obj_name="CoM")
        elif shape == "Winged":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\wehao\Downloads\Objects\LFD_handle_REV-1.1_WC.coord_systems_rel_test_fileCoM_semicolon_version4.csv", obj_name="CoM")
            if frame_contour_name == "skates":
                marker_obj_dict[Endeffector][2, 3] = marker_obj_dict[Endeffector][2, 3] - skate_length
            elif frame_contour_name == "hemisphere":
                marker_obj_dict[Endeffector][2, 3] = marker_obj_dict[Endeffector][2, 3] - hemi_sphere_length

        base_plate_dict = load_marker_obj_dict(r"C:\Users\wehao\Downloads\Objects\baseplate(Correct orientation).coord_systems_rel_Trial_fileCoM_semicolon.csv", obj_name="CoM")
        for c in dL:  
            for l in range(c.corners.shape[0]):
                cv2.circle(left_img, center=(int(c.corners[l][0]), int(c.corners[l][1])), radius=5, color=(0, 0,250))

            if c.tag_id in sizeByShape["BasePlate"]:
                mids_base_left.append(c.tag_id)
                markerPose(c.tag_id, "BasePlate", c.corners, c.center, left_img, cameraMatrixLeft, distortionCoefficientsLeft, T_cam_base_left)

            if c.tag_id in sizeByShape[shape]:
                mids_obj_left.append(c.tag_id)
                markerPose(c.tag_id, shape, c.corners, c.center, left_img, cameraMatrixLeft, distortionCoefficientsLeft, T_cam_marker_meas_left)

        Tvec_obj_left = posePicker(mids_obj_left, T_cam_marker_meas_left, left_img, cameraMatrixLeft, distortionCoefficientsLeft, marker_obj_dict, "left")
        if Tvec_obj_left is not None:
            Tvec_ee_left = Tvec_obj_left @ np.linalg.inv(marker_obj_dict[Endeffector])
            t_ee_left = Tvec_ee_left[:3, 3]
            r_ee_left, _ = cv2.Rodrigues(Tvec_ee_left[:3, :3])
            cv2.drawFrameAxes(left_img, cameraMatrixLeft, distortionCoefficientsLeft, r_ee_left, t_ee_left, 0.02)

        if mids_base_left:
            Tvec_base_left = posePicker(mids_base_left, T_cam_base_left, left_img, cameraMatrixLeft, distortionCoefficientsLeft, base_plate_dict, "left")
            if Tvec_base_left is not None and T_base_reference is None:
                T_base_reference = Tvec_base_left.copy()

        if Tvec_ee_left is not None and T_base_reference is not None:
            Tvec_base_obj_left = (np.linalg.inv(T_base_reference) @ Tvec_ee_left)
            Tvec_pose_left[iteration] = Tvec_base_obj_left.copy()

        else:
            Tvec_pose_left[iteration] = None     

        for d in dR:  
            for f in range(d.corners.shape[0]):
                cv2.circle(right_img, center=(int(d.corners[f][0]), int(d.corners[f][1])), radius=5, color=(0, 0,250))
            if d.tag_id in sizeByShape["BasePlate"]:
                mids_base_right.append(d.tag_id)
                markerPose(d.tag_id, "BasePlate", d.corners, d.center, right_img, cameraMatrixRight, distortionCoefficientsRight, T_cam_base_right)

            if d.tag_id in sizeByShape[shape]:
                mids_obj_right.append(d.tag_id)
                markerPose(d.tag_id, shape, d.corners, d.center, right_img, cameraMatrixRight, distortionCoefficientsRight, T_cam_marker_meas_right)

        Tvec_obj_right = posePicker(mids_obj_right, T_cam_marker_meas_right, right_img, cameraMatrixRight, distortionCoefficientsRight, marker_obj_dict, "right")
        if Tvec_obj_right is not None:
            Tvec_ee_right = Tvec_obj_right @ np.linalg.inv(marker_obj_dict[Endeffector])
            t_ee = Tvec_ee_right[:3, 3]
            r_ee, _ = cv2.Rodrigues(Tvec_ee_right[:3, :3])
            cv2.drawFrameAxes(right_img, cameraMatrixRight, distortionCoefficientsRight, r_ee, t_ee, 0.02)

        if mids_base_right:
            Tvec_base_right = posePicker(mids_base_right, T_cam_base_right, right_img, cameraMatrixRight, distortionCoefficientsRight, base_plate_dict, "right")

        if Tvec_ee_right is not None and Tvec_base_right is not None:
                Tvec_base_obj_right = np.linalg.inv(Tvec_base_right) @ Tvec_ee_right
                Tvec_pose_right[iteration] = Tvec_base_obj_right.copy()
                
        else:
            Tvec_pose_right[iteration] = None   

        cv2.imshow('detecting markers left', left_img)
        cv2.imshow('detecting markers right', right_img)

        print(used_clahe_L, used_clahe_R)

        print(f"Currently inspecting:"
                f"{tag + ' ' if tag else ' '}"
                f"{shape + " at "}"
                f"{degrees + "°" + ' ' if degrees else ''}" 
                f"{distance}")
        return T_base_reference, Tvec_pose_left




def detection(shape, contour_name = None,path=None, zed_data = None, distance=None, tag=None, degrees=None, number_files = None, iteration = None, T_base_reference = None):
    
    if path is None and zed_data is None:
        print("Provide image or zed data")

    if zed_data is not None and path is not None:
        print("Provide only one of either image or zed data")

    if path is not None:
        image = cv2.imread(path)
        T_base_reference, Tvec_pose_left = process_frame(image, image, iteration, T_base_reference, shape, frame_contour_name = contour_name)
        


    else: 
        frame_choice_end = zed_data["frame_end"]
        zed_left = zed_data["zed_left"]
        zed_right = zed_data["zed_right"]
        runtime_params = zed_data["runtime_params"]
        depth_zed = zed_data["depth"]
        while zed.get_svo_position() <= frame_choice_end:
                err = zed.grab(runtime_params)
                frame_position = zed.get_svo_position()
                if err == sl.ERROR_CODE.SUCCESS:
                    zed.retrieve_image(zed_left, sl.VIEW.LEFT)
                    zed.retrieve_image(zed_right, sl.VIEW.RIGHT)
                    zed.retrieve_measure(depth_zed, sl.MEASURE.DEPTH)
                    frame_left = zed_left.get_data()
                    depth_map = depth_zed.get_data()
                    frame_right = zed_right.get_data()
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                    T_base_reference, Tvec_pose_left = process_frame(frame_left, frame_right, frame_position, T_base_reference, shape)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                elif err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                    print("End of SVO reached")
                    break


    cv2.destroyAllWindows()
    return T_base_reference, Tvec_pose_left


        
        
        

# To avoid trouble with the already programmed code
Endeffector = 000
T_base_reference = None
contour_name = None
shape = ["Square", "Dodecahedron", "Icosahedron", "Winged"]
distance = ["0.25", "0.5", "0.75", "1"]
degrees = ["10", "20", "30", "40"]
degrees = ["10", "20", "30", "40", "45"]
tag = ["Aruco", "Apriltag"]
folder = ["First day", "Second day", "Straight"]
experiments = ["Straight", "Rectangle", "Roll", "Contour (HemiSphere)" , "Contour (Skates)", "Draw", "Railroad"]
roll_experiments = ["-X", "+X", "-Y", "+Y", "-Z", "+Z"]

Tvec_pose_left = {}
Tvec_pose_right = {}
experiment_i = 0
frame_i = 0
csv_file = {}
EPS = 1E-6
step = 30
axis_length = 0.03
hemi_sphere_length = 72 / 1000
skate_length = 53 / 1000
Zed = False
Png = False
csv_save_path = Path(r"C:\Users\wehao\Downloads\Python\Pathing files")


fx1 = 772.2
fy1 = 772.345
cx1 = 617.27
cy1 = 374.896

fx2 = 771.1150
fy2 = 771.2800
cx2 = 647.9950
cy2 = 349.3545

k11 = -0.0293
k12 = 0.0063
p11 = 0.0000
p12 = 0.0000
k13 = 0.0114
k14 = 0.0000
k15 = -0.0000
k16 = 0.0000

k21 = -0.0297
k22 = 0.0088
p21 = 0.0000
p22 = 0.0000
k23 = 0.0050
k24 = 0.0000
k25 = -0.0000
k26 = 0.0000



counters = {
    "left_missing": 0,
    "right_missing": 0,
    "left_correct_objectframe": 0,
    "right_correct_objectframe": 0,
    "total": 0,
    "total 0.25m":0,
    "total 0.5m":0,
    "total 0.75m":0,
    "total 1m":0
}

distortionCoefficientsLeft = np.array([k11, k12, p11, p12, k13, k14, k15, k16])

distortionCoefficientsRight = np.array([k21, k22, p21, p22, k23, k24, k25, k26])

cameraMatrixLeft= np.array([[fx1, 0, cx1],
               [0, fy1, cy1],
               [0, 0, 1]])

cameraMatrixRight= np.array([[fx2, 0, cx2],
               [0, fy2, cy2],
               [0, 0, 1]])


choice = int(input("Please input, which data file you would wish to access from: First Day (1), Second Day (2), Winged(3)\n"))

if choice != 3:
    shapechoice = int(input(
        "Rectangle (1), Dodecahedron (2), "
        "Truncated Icosahedron (3), Winged (4), "
        "All shapes (5): "
    ))
    if int(shapechoice) == 5:
        shape_used = shape
    else:
        shape_used = [shape[int(shapechoice)-1]]




if int(choice) == 1:    
        newImgPath = img_path / folder[int(choice) - 1]
        for x in range(len(shape_used)):
             for l in range(len(distance)):
                currentImgPath = newImgPath / (shape_used[x] + " " + distance[l] + "m")
                for f in currentImgPath.iterdir():
                    if f.is_file() and f.suffix.lower() == ".png":
                        i+=1
                        print("Current iteration", i)
                        Tvec_pose_left  = detection(f, shape_used[x], distance[l],)
            
elif int(choice) == 2:
        distance = distance [0:2]
        newImgPath = img_path / folder[int(choice) - 1]
        for x in range(len(shape_used)):
                for l in range(len(distance)):
                    for d in range(len(degrees)):
                        currentImgPath = newImgPath / (tag[1] + " " + shape_used[x] + " " + degrees[d] + "deg " + distance[l] + "m")
                        for f in currentImgPath.iterdir():
                            if f.is_file() and f.suffix.lower() == ".png":
                                i+=1
                                print("Current iteration", i)
                                Tvec_pose_left = detection(f, shape_used[x], distance[l], tag[1], degrees[d])
elif int(choice) == 3:
        T_base_reference = None
        Tvec_pose_left.clear()
        experiment_number = int(input("Choose experiment: Straight(1), Rectangle(2), Roll(3), Contour (Hemisphere)(4), Contour (Skates)(5),  Draw(6), Railroad(7)"))
        newImgPath = img_path / "Winged" / experiments[experiment_number - 1]
        experiment_type = experiments[experiment_number-1]
        autoplay_choice = int(input("Autoplay: Active(1), Inactive(2)"))
        experimental_data = {}
        axes_choice = int(input("Would you like axes with that?: Yes(1), No (2)"))

        for f in newImgPath.iterdir():
            print(experiment_i, f.name)
            print("Found:", f.name)
            number_folders = len([folders for folders in newImgPath.iterdir() if folders.is_dir()])
            if experiment_number == 3:
                Roll_choice = input("Please choose from the following experiments: -X(1), +X(2), -Y(3), +Y(4), -Z(5), +Z(6)")
                print(int(Roll_choice)-1)
                Roll_choice = input("Please choose from the following experiments: -X(1), +X(2), -Y(3), +Y(4), -Z(5), +Z(6)")
                for folder in sorted(Path(".").glob(f"**/*{roll_experiments[int(Roll_choice)-1]}")):
                    for file in folder.iterdir():
                        if file.is_file() and file.suffix.lower() == ".svo2":
                            print(Path(file), "OKAY")
                            Tvec_pose_left.clear()
                            T_base_reference = None
                            Zed = True
                            zed_data = zed_picker(file, autoplay_choice)
                            total_frames = zed.get_svo_number_of_frames()
                            T_base_reference, Tvec_pose_left = detection("Winged",zed_data =  zed_data, T_base_reference = T_base_reference)
                            zed.close()
                            experiment_i += 1
                            figure_plotting(Tvec_pose_left, experiment_i, file.name, axes_choice, experiments[experiment_number - 1],Roll = True)
                            experimental_data[f"experiment {experiment_i}"]["name"]= Path(file.name).stem
                
                
            elif f.is_file() and f.suffix.lower() == ".svo2":
                Tvec_pose_left.clear()
                T_base_reference = None
                Zed = True
                zed_data = zed_picker(f, autoplay_choice)
                total_frames = zed.get_svo_number_of_frames()
                T_base_reference, Tvec_pose_left = detection("Winged",zed_data =  zed_data, T_base_reference = T_base_reference)
                zed.close()
                experiment_i += 1
                figure_plotting(Tvec_pose_left, experiment_i, f.name, axes_choice, experiments[experiment_number - 1])
                experimental_data[f"experiment {experiment_i}"]["name"] = Path(f.name).stem
            
                


            elif f.is_dir():
                Tvec_pose_left.clear()
                T_base_reference = None
                file_path = f/ "zed_zed_node_rgb_color_rect_image_compressed"
                sorted_files = sorted([doc for doc in file_path.iterdir()], key = lambda doc : int(doc.stem))
                png_files = list(file_path.glob("*.png"))
                total_frames = len(png_files)
                frame_i =0
                experiment_i += 1
                # K = input( "we interupt your usual program for urgent news")
                if experiments[experiment_number - 1] == "Contour (HemiSphere)":
                    contour_name = "hemisphere"

                elif experiments[experiment_number - 1] == "Contour (Skates)":
                    contour_name = "skates"

                for file in sorted_files:
                    Png = True
                    frame_i+=1
                    T_base_reference, Tvec_pose_left = detection("Winged", contour_name =  contour_name, path = file, number_files= total_frames, iteration = frame_i, T_base_reference = T_base_reference)
                figure_plotting(Tvec_pose_left, experiment_i, f.name, axes_choice, experiments[experiment_number - 1])
                experimental_data[f"experiment {experiment_i}"]["name"]= f.name
                for comma in f.iterdir():
                    if comma.suffix.lower() == ".csv":
                        experimental_data[f"experiment {experiment_i}"]["csv"]= pd.read_csv(comma)

                
            print("Current iteration", experiment_i)

            print("Total frames:", total_frames)

        resampled_positions = []
        resampled_quaternions = []
        durations = []
        mean_quaternions = []
        n_points = 1000
        rgb_col = "zed.zed_node.rgb.color.rect.image.compressed"
        fps = int(input("Please input a choice for fps. Only enter 0 if there is a CSV file available"))
        for experiment_name, experiment in sorted(
            experimental_data.items(),
            key=lambda item: int(item[1]["name"].split("_")[-1])):

            if experiment["csv"] is not None:
                valid_rgb = (experiment["csv"][rgb_col].notna() & (experiment["csv"][rgb_col] != 0))
                first_valid_idx = experiment["csv"].index[valid_rgb][0]
                last_valid_idx = experiment["csv"].index[valid_rgb][-1]
                csv_section = experiment["csv"].loc[first_valid_idx:last_valid_idx].copy()
                temp_time = pd.to_datetime(csv_section["bota_driver_node.wrench.timestamp"])
                time_sec = (temp_time - temp_time.iloc[0]).dt.total_seconds().to_numpy()
                common_progress = time_sec / time_sec[-1]
            else:
                n_points = 1000
                common_progress = np.linspace(0,1,n_points)
                
            

            mean_progress = np.linspace(0,1,n_points)
            t = np.asarray([experiment["frames"]], dtype = float).flatten()

            progress = (t-t[0])/(t[-1]-t[0])
            rotations = R.from_quat(experiment["poses"])  
            slerp = Slerp(progress, rotations)

            quat_interp = slerp(common_progress).as_quat()
            position = np.asarray([experiment["positions"]], dtype = float)
            position = np.squeeze(position)

            x = np.interp(common_progress, progress, position[:, 0])
            y = np.interp(common_progress, progress, position[:,1])
            z = np.interp(common_progress, progress, position[:,2])

            x_mean = np.interp(mean_progress, progress, position[:, 0])
            y_mean = np.interp(mean_progress, progress, position[:,1])
            z_mean = np.interp(mean_progress, progress, position[:,2])
            quat_mean_interp = slerp(mean_progress).as_quat()

            resampled_positions.append(np.column_stack([x_mean, y_mean, z_mean]))
            durations.append(t[-1]-t[0])
            resampled_quaternions.append(quat_mean_interp)

            


            if experiment["csv"] is not None: 
                time_spline = time_sec
                time_sec_int = (csv_section["bota_driver_node.wrench.header.stamp.sec"]).to_numpy()
                int_ns_time = (csv_section["bota_driver_node.wrench.header.stamp.nanosec"]).to_numpy()
                fx = (csv_section["bota_driver_node.wrench.wrench.force.x"]).to_numpy()
                fy = (csv_section["bota_driver_node.wrench.wrench.force.y"]).to_numpy()
                fz = (csv_section["bota_driver_node.wrench.wrench.force.z"]).to_numpy()
                tau_x = (csv_section["bota_driver_node.wrench.wrench.torque.x"]).to_numpy()
                tau_y = (csv_section["bota_driver_node.wrench.wrench.torque.y"]).to_numpy()
                tau_z = (csv_section["bota_driver_node.wrench.wrench.torque.z"]).to_numpy()
                individual_data = {
                    "NS_1.franka_robot_state_broadcaster.current_pose.header.stamp.sec" : time_sec_int,
                    "NS_1.franka_robot_state_broadcaster.current_pose.header.stamp.nanosec" : int_ns_time,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.w" : quat_interp[:,3],
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.x" : quat_interp[:,0],
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.y" : quat_interp[:,1],
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.z" : quat_interp[:,2],
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.x" : x,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.y" : y,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.z" : z,
                    "bota_post.wrench_body_compensated.wrench.torque.x" : tau_x, 
                    "bota_post.wrench_body_compensated.wrench.torque.y" : tau_y,
                    "bota_post.wrench_body_compensated.wrench.torque.z" : tau_z,
                    "bota_post.wrench_body_compensated.wrench.force.x" : fx,
                    "bota_post.wrench_body_compensated.wrench.force.y" : fy,
                    "bota_post.wrench_body_compensated.wrench.force.z" : fz
                }

                df = pd.DataFrame(individual_data)
                df.to_csv(csv_save_path/experiments[experiment_number-1]/f"Trajectory {experiments[experiment_number-1]} {experiment_name}.csv", index = False)

                
            else:
                median_duration = np.median(durations)/fps
                time_spline = common_progress * median_duration
                time_sec_int = time_spline.astype(int)
                ns_time_spline = ((time_spline - time_sec_int)* 1000000000).astype(int)
                smoothed_experimental_data = {
                    "NS_1.franka_robot_state_broadcaster.current_pose.header.stamp.sec" : time_sec_int,
                    "NS_1.franka_robot_state_broadcaster.current_pose.header.stamp.nanosec" : ns_time_spline,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.x" : None,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.y" : None,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.z" : None,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.w" : None,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.x" : None,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.y" : None,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.z" : None,
                }


        mean_quaternions = []

        
        resampled_positions = np.array(resampled_positions)
        mean_trajectory = np.mean(resampled_positions, axis = 0)
        std_trajectory = np.std(resampled_positions, axis=0)    
        resampled_quaternions = np.array(resampled_quaternions)
        for i in range(len(mean_progress)):
            rotations_at_i = R.from_quat(resampled_quaternions[:, i, :])
            mean_rotation = rotations_at_i.mean()
            mean_quaternions.append(mean_rotation.as_quat())

        mean_quaternions = np.array(mean_quaternions)



        x_spline = make_smoothing_spline(mean_progress, mean_trajectory[:, 0], lam=0.00005)
        y_spline = make_smoothing_spline(mean_progress, mean_trajectory[:, 1], lam=0.00005)
        z_spline = make_smoothing_spline(mean_progress, mean_trajectory[:, 2], lam=0.00005)


        x_smooth = x_spline(mean_progress)
        y_smooth = y_spline(mean_progress)
        z_smooth = z_spline(mean_progress)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title(f"{experiments[experiment_number-1]} splined graph")
        ax.plot(mean_trajectory[:,0], mean_trajectory[:,1], mean_trajectory[:,2], label = "Mean trajectory")
        ax.scatter( mean_trajectory[:,0][0],  mean_trajectory[:,1][0],  mean_trajectory[:,2][0], label="Start")
        ax.scatter( mean_trajectory[:,0][-1],  mean_trajectory[:,1][-1],  mean_trajectory[:,2][-1], label="End")
        max_range = max(
            mean_trajectory[:,0].max() - mean_trajectory[:,0].min(),
            mean_trajectory[:,1].max() - mean_trajectory[:,1].min(),
            mean_trajectory[:,2].max() - mean_trajectory[:,2].min())

        # Centre of each axis
        x_mid = ( mean_trajectory[:,0].max() +  mean_trajectory[:,0].min()) / 2
        y_mid = ( mean_trajectory[:,1].max() +  mean_trajectory[:,1].min()) / 2
        z_mid = ( mean_trajectory[:,2].max() +  mean_trajectory[:,2].min()) / 2

        half = max_range / 2

        ax.set_xlim(x_mid - half, x_mid + half)
        ax.set_ylim(y_mid - half, y_mid + half)
        ax.set_zlim(z_mid - half, z_mid + half)

        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel("Z [m]")
        
        ax.plot(
            x_smooth,
            y_smooth,
            z_smooth,
            label="Spline"
        )


        for i in range(0,len(mean_quaternions),step):
            rot = R.from_quat(mean_quaternions[i])
            R_mat = rot.as_matrix()

            x_axis = R_mat[:, 0] * axis_length
            y_axis = R_mat[:, 1] * axis_length
            z_axis = R_mat[:, 2] * axis_length

            ax.quiver(
                x_smooth[i], y_smooth[i], z_smooth[i],
                x_axis[0], x_axis[1], x_axis[2]
            )

            ax.quiver(
                x_smooth[i], y_smooth[i], z_smooth[i],
                y_axis[0], y_axis[1], y_axis[2]
            )

            ax.quiver(
                x_smooth[i], y_smooth[i], z_smooth[i],
                z_axis[0], z_axis[1], z_axis[2]
            )

        ax.legend()
        
        plt.show()

        print(mean_trajectory[0])
        print([x_smooth[0], y_smooth[0], z_smooth[0]])

        print(mean_trajectory[-1])
        print([x_smooth[-1], y_smooth[-1], z_smooth[-1]])
        if experiment["csv"] is None: 
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.position.x"] = x_smooth
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.position.y"] = y_smooth
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.position.z"] = z_smooth
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.w"] = mean_quaternions[:,3],
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.x"] = mean_quaternions[:,0],
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.y"] = mean_quaternions[:,1],
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.orientation.z"] = mean_quaternions[:,2],

            df = pd.DataFrame(smoothed_experimental_data)
            df.to_csv(csv_save_path/experiments[experiment_number-1]/f"Trajectory {experiments[experiment_number-1]} {experiment_name}.csv", index = False)
                                    
print("Markers missed left", counters["left_missing"],"/", counters["total"])
print("Markers missed right", counters["right_missing"],"/", counters["total"])
print("Orientation left object frame correctness", counters["left_correct_objectframe"],"/", counters["total"]-counters["left_missing"])
print("Orientation right object frame correctness", counters["right_correct_objectframe"],"/", counters["total"]-counters["right_missing"])