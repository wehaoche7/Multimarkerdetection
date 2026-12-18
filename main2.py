import cv2
from pupil_apriltags import Detector
import os, os.path
from pathlib import Path
import numpy as np
import csv
#THIS IMPORT REQUIRES YOU TO DOWNLOAD NVIDIA CUDA AND ZED SDK (if you're not going to use zed software and just the BOTA stuff I recommend commenting some things, which will be mentioned in the read me)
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
from matplotlib.ticker import MaxNLocator

zed = sl.Camera()
init_params = sl.InitParameters()

#Pathing files: csv_save_path is the path to where your files are saved, the code assumes that the files are in a seperate folder
#Pathing files: img_path is the place where all the .svo2 or image files are saved if the files are svo2 a seperate file is sufficient. Otherwise refer to the README.txt
csv_save_path = Path(r"C:\Users\BigBoi\Downloads\Python\Pathing files")
img_path=Path(r"C:\Users\BigBoi\Downloads\Python\Markers")

def calculate_angular_changes(trajectory, threshold_deg=20.0):
    angular_changes = {}
    flagged_frames = []

    frames = sorted(trajectory.keys())

    for previous_frame, current_frame in zip(frames[:-1], frames[1:]):

        # Only compare consecutive original video frames
        if current_frame - previous_frame != 1:
            continue

        T_previous = trajectory[previous_frame]
        T_current = trajectory[current_frame]

        # Skip invalid pose estimates
        if T_previous is None or T_current is None:
            continue

        R_previous = T_previous[:3, :3]
        R_current = T_current[:3, :3]

        if not (
            np.all(np.isfinite(R_previous))
            and np.all(np.isfinite(R_current))
        ):
            continue

        # Relative rotation between consecutive frames
        R_difference = R_previous.T @ R_current

        # Angular difference in degrees
        delta_angle = np.degrees(
            R.from_matrix(R_difference).magnitude()
        )

        angular_changes[current_frame] = delta_angle

        if delta_angle > threshold_deg:
            flagged_frames.append(current_frame)

    return angular_changes, flagged_frames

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
#size of the each marker in a dictionary (markerID : size (in m))
# to alter what markers are tracked you need to change sizeByShape and the csv, as the csv doesn't naturally contain the size of each of the markers
sizeByShape = {
    "Square" : {12 : 0.036, 146 : 0.036, 173 : 0.036, 255 : 0.036, 206 : 0.036},
    "Dodecahedron" : {193 : 0.019, 556 : 0.019, 386 : 0.019, 462 : 0.019, 360 : 0.019, 340 : 0.019, 284 : 0.019, 70 : 0.019, 493 : 0.019, 300 : 0.019, 183 : 0.019},
    "Icosahedron" : {348 : 0.013, 495 : 0.013, 163 : 0.013, 392 : 0.013, 93 : 0.013, 123 : 0.013, 92 : 0.013, 290 : 0.013, 169 : 0.013, 12 : 0.013, 416 : 0.013, 394 : 0.013, 513 : 0.013, 203 : 0.013, 434 : 0.013, 380 : 0.013,
                     45 : 0.013, 33 : 0.013,576 : 0.013, 324 : 0.013, 494 : 0.01, 536 : 0.01, 321 : 0.01, 349 : 0.01, 586 : 0.01, 293 : 0.01, 582 : 0.01, 222 : 0.01, 18 : 0.01, 337 : 0.01, 339 : 0.01, 510 : 0.01},
    "Winged" : {341 : 0.065, 185 : 0.065, 24 : 0.065, 226 : 0.065, 547 : 0.065, 78 : 0.05 , 511 : 0.05, 26 : 0.05, 438 : 0.05, 254 : 0.053, 69 : 0.05, 32 : 0.05, 200 : 0.05},
    "BasePlate" :{373 : 0.0792, 503  : 0.0792, 284 : 0.0792, 323 : 0.0792, 463 : 0.0792, 10 : 0.0792}
}



# 
def Rz(rad):
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c,-s,0],
                     [s, c,0],
                     [0, 0,1]], float)


def pose_delta(T_a, T_b):
    # returns translation diff (m) and rotation diff (deg)
    dT = np.linalg.inv(T_a) @ T_b
    dt = np.linalg.norm(dT[:3,3])
    R = dT[:3,:3]
    ang = np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))
    return dt, np.degrees(ang)
# Function to load in markers into homogenous matrices and returns a dictionary with all markers related to the object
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
# Unused but function to get the depth data for an area by inserting the depth map and getting the depth value at that area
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

# Takes the corners points (in the image) and the order of definition for the corners (refer to cornerStone function) to calculate a pose with solvePnP and tries to get the lowest projection error for each marker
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

# Simple function that returns the size of a specific marker from sizeByShape
def getMarkerSize(markerId, shape):
    markerId = int(markerId)
    return sizeByShape.get(shape, {}).get(markerId, None)
#marker corner order definition (Starts bottom left (0) of a marker and moves in a counter-clockwise motion to reach the top-left corner (3))
def cornerStone(markerSize):
    h=markerSize/2
    return np.array([
        [-h,  h, 0.0],   # top-left
        [ h,  h, 0.0],   # top-right
        [ h, -h, 0.0],   # bottom-right
        [-h, -h, 0.0],   # bottom-left
    ], dtype=np.float32)
# calculates takes the detected markers and assigns each as the "central marker". The other markers are compared to this marker and the "Central marker" with the lowest error, the scores of this calculation are returned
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
            T_cam_obj_B = T_cam_marker_meas[B] @ marker_dict[B]

            dt, dang = pose_delta(T_cam_obj_ref, T_cam_obj_B)
            res = {
                "yaw": 0,
                "dt": dt,
                "dang": dang
            }
            score = res["dang"] + 50.0*res["dt"]
            totalScore += score
            perB[B] = res
        if totalScore < bestScore:
            bestScore = totalScore
            bestA = A
            bestB = perB
    return bestA, bestScore, bestB
# method to average the pose of the inserted markers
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

def trajectory_calc(ID_run, disabled_ids = None, contour_name = None):
    if disabled_ids is None:
        disabled_ids = set()
    else:
        disabled_ids = set(disabled_ids)

    T_base_reference = None
    trajectory = {}
    all_inliers_left = {}
    for frame_i, frame_data in ID_run.items():

        # Filter left camera markers
        allowed_left = {
            marker_id: data
            for marker_id, data in frame_data["left"].items()
            if marker_id not in disabled_ids
        }

        # Filter right camera markers
        allowed_right = {
            marker_id: data
            for marker_id, data in frame_data["right"].items()
            if marker_id not in disabled_ids
        }
        left_img = frame_data.get("image")
        # Calculate pose for THIS frame

        if contour_name != "Workspace": 
            T_base_reference, pose, inliers = process_frame(
                iteration=frame_i,
                T_base_reference=T_base_reference,
                shape="Winged",
                allowed_left=allowed_left,
                allowed_right=allowed_right,
                cameraMatrix_left = cameraMatrixLeft_720p,
                distortionCoefficients_left = distortionCoefficientsLeft_720p,
                frame_contour_name=contour_name,
                left_img = left_img,
            )
        elif contour_name == "Workspace":
            T_base_reference, pose, inliers = process_frame(
                iteration=frame_i,
                T_base_reference=T_base_reference,
                shape="Winged",
                allowed_left=allowed_left,
                allowed_right=allowed_right,
                cameraMatrix_left = cameraMatrixLeft_1080p,
                distortionCoefficients_left = distortionCoefficientsLeft_1080p,
                frame_contour_name=contour_name,
                left_img = left_img,
            )
 
        trajectory[frame_i] = pose

        all_inliers_left[frame_i] = (
            0 if inliers is None
            else 1 if isinstance(inliers, (int, np.integer))
            else len(inliers)
        )

        if left_img is not None:
            cv2.imshow("Left detection image", left_img)

            if cv2.waitKey(500) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()
    return T_base_reference, trajectory, all_inliers_left
# uses homogenous matrix and extracts quaternions from it
def H_to_pose(H_matrix):
    rotation_matrix = H_matrix[:3,:3]
    qx, qy, qz, qw = R.from_matrix(rotation_matrix).as_quat()

    return np.array([qx, qy, qz, qw])

# Draws the marker corners and puts text on them, also puts the calculated markers into dictionary
def markerPose(markerId, shape, markerCorner, markerMiddle, cameraMatrix, distortionCoefficients, T_cam_marker_meas, side = None):
    tagId =  int(markerId)
    Size = getMarkerSize(tagId, shape)

    if Size is None:
        print("not in working order")
        return
    
    CornerPoints = cornerStone(float(Size))
    CornerPoints = CornerPoints.reshape(4, 3).astype(np.float32)
    imagePoint = markerCorner[[3, 2, 1, 0]].astype(np.float32)
    if side is not None:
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
    if side is not None:
        cv2.circle(side, center=(int(markerMiddle[0]), int(markerMiddle[1])), radius=5, color=(0, 250,0))
        cv2.drawFrameAxes(side, cameraMatrix, distortionCoefficients, rVec_markers, tVec_markers, 0.02)

#based on the "Central marker" the function calculates which markers are considered inliers and outliers based on how different the detected marker orientation are compared to the expected orientation (done by comparing the object frame calcualted by each marker)
def posePicker(mids_obj, T_cam_tracked_obj, cameraMatrix, distortionCoefficients, marker_dictionary, side_name, side = None):
    if len(mids_obj) < 2:
        if len(mids_obj) == 0:
            print("Consistency check skipped: <2 markers detected in left frame.")
            return None, []
        else:
            T_cam_obj = T_cam_tracked_obj[mids_obj[0]] @ marker_dictionary[mids_obj[0]]
            R_obj = T_cam_obj[:3, :3]
            T_obj = T_cam_obj[:3, 3]
            rVec_obj,_  =cv2.Rodrigues(R_obj)
            tVec_obj = T_obj
            # if side is not None:
            #     cv2.drawFrameAxes(side, cameraMatrix, distortionCoefficients, rVec_obj, tVec_obj, 0.03)
            return T_cam_obj, mids_obj[0]
    else:
        A, score, perB = referencePicker(mids_obj, T_cam_tracked_obj, marker_dictionary)
        inliers = [A]
        outliers = []
        for B, res in perB.items():
            if res["dang"] > 12.0 or res["dt"] > 0.02:
                outliers.append(B)
            else:
                inliers.append(B)
        # if side is not None:
        #     print(side_name, " inliers:", inliers,"\n", side_name, " outliers:", outliers, "\n", sep="")
        # if side is None:
        #     print(" inliers:", inliers,"\n", side_name, " outliers:", outliers, "\n", sep="")

        T_list = [
    T_cam_tracked_obj[mid] @ marker_dictionary[mid]
    for mid in inliers
]
        T_cam_obj = fuse_T(T_list)
        R_obj= T_cam_obj[:3, :3]
        T_obj = T_cam_obj[:3, 3]
        rVec_obj,_  = cv2.Rodrigues(R_obj)
        tVec_obj = T_obj
        # if side is not None:
        #     cv2.drawFrameAxes(side, cameraMatrix, distortionCoefficients, rVec_obj, tVec_obj, 0.05)

    return T_cam_obj, inliers
# function purely made to plot each trajectory for the experiments I did. Is not vital to the detection code
def figure_plotting(Tvec_pose, current_experiment_number, file_name, axes_choice, experiment, plate_distance ,Roll = None, trial_number = None, height_experiment = None):

    print("Total frames:", total_frames)
    step = 10
    mean_positions = []
    variability = []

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

    experimental_data[f"Experiment {experiment_i}"] = {
        "positions" : positions,
        "poses" : pose_data,
        "frames" : np.array(valid_frames),
        "csv" : None,
        "name" : None
    }
    start_frame = 0
    end_frame = len(valid_frames)-1


    

    fig = plt.figure()
    if experiment == "Workspace":
        fig_3d = plt.figure(figsize=(7, 6))
        ax_3d = fig_3d.add_subplot(111, projection="3d")

        difference = np.linalg.norm(
            workspace_measured_points - workspace_expected,
            axis=1
        ) * 100
        ax_3d.scatter(workspace_measured_points[:,0], workspace_measured_points[:,1], workspace_measured_points[:,2])
        ax_3d.scatter(workspace_expected[:,0], workspace_expected [:,1], workspace_expected[:,2])
        heatmap = np.full((4, 4), np.nan)

        x_values = np.linspace(-0.6, 0.6, 4)
        z_values = np.linspace(-0.6, 0.6, 4)


        for i in range(1, 17):
            mask = workspace_point_id == i
            points = workspace_measured_points[mask]
            mean_position = np.mean(points, axis=0)
            mean_positions.append(mean_position)

            if len(points) > 1:
                spread = np.linalg.norm(points - mean_position, axis=1)
                variability.append(np.sqrt(np.mean(spread**2)) * 1000)
            else:
                variability.append(np.nan)

            if not np.any(mask):
                mean_positions.append([np.nan] * 3)
                variability.append(np.nan)
                continue

            x, y, z = workspace_expected[mask][0]

            col = np.argmin(np.abs(x_values - x))
            row = np.argmin(np.abs(z_values - z))

            heatmap[row, col] = np.mean(difference[mask])
        print("Mean stationary variability [mm]:", np.nanmean(variability))
        print("Max stationary variability [mm]:", np.nanmax(variability))

        mean_positions = np.array(mean_positions)

        distances = np.linalg.norm(
            np.diff(mean_positions, axis=0),
            axis=1
        )

        distance_error = np.abs(distances - 0.4) * 100

        print("Mean distance deviation [cm]:", np.nanmean(distance_error))
        print("Max distance deviation [cm]:", np.nanmax(distance_error))
        fig, ax = plt.subplots(figsize=(6, 5))

        im = ax.imshow(heatmap, cmap="viridis", origin="lower")

        for row in range(4):
            for col in range(4):
                ax.text(
                    col, row,
                    f"{heatmap[row, col]:.1f}",
                    ha="center",
                    va="center",
                    color="white"
                )

        ax.set_xticks(range(4), np.round(x_values, 1))
        ax.set_yticks(range(4), np.round(z_values, 1))

        ax.set_xlabel("X [m]")
        ax.set_ylabel("Z [m]")
        ax.set_title(f"Workspace experiment - {height_experiment}")

        fig.colorbar(im, ax=ax, label="Mean positional deviation [cm]")

        plt.tight_layout()
        plt.show(block = False)

        k = input("sdf")
        return
        

    ax = fig.add_subplot(111, projection="3d")
    if trial_number == 0:
        ax.set_title(f"{experiments[experiment_number-1]} experiment(n={Path(file_name).stem.split("_")[-1]})", fontsize=12, fontweight = "bold")
    else:
        ax.set_title(f"{experiments[experiment_number-1]} experiment(n={Path(file_name).stem.split("_")[-1]}{trial_number})", fontsize=12, fontweight = "bold")

    if Roll is not None:

        x = np.zeros(len(valid_frames))
        y = np.zeros(len(valid_frames))
        z = np.zeros(len(valid_frames))
    else:
        
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]

    

    trajectory = np.column_stack([x,y,z])

    if experiment == "Draw":
        arg = []
        new_x = []
        new_y = []
        new_z = []
        for point in range(0, len(z)):
            if z[point]> .2 and z[point] < 0.25:
                arg.append(point)
                new_x.append(x[point])
                new_y.append(y[point])
                new_z.append(z[point])


        x = np.array(new_x)
        y = np.array(new_y)
        z = np.array(new_z)
        
        draw[int(Path(file_name).stem.split("_")[-1])] = {"x" : x,
                                                        "y" : y,
                                                        "z" : z
                                                        }
        ax.scatter(x, y, z)
        ax.view_init(elev=90, azim=-90)
        


    if experiment == "Straight":
        
        line = np.array([[0.19010424, 0.58318173, -0.01433989],[0.19010424-0.5, 0.58318173, -0.01433989]])

        start = line[0,:]
        end = line[1,:]

        direction = end - start
        direction = direction / np.linalg.norm(direction)

        errors = []

        for point in trajectory:
            diff = point - start
            perpendicular = diff - np.dot(diff, direction) * direction
            errors.append(np.linalg.norm(perpendicular))

        errors = np.array(errors)

        mean_deviation.append(np.mean(errors))
        RMSE_value.append(np.sqrt(np.mean(errors**2)))
        max_deviation.append(np.max(errors))


        ax.plot(line[:,0], line[:,1], line[:,2], label = "Expected path")
        difference = np.sqrt((line[1,0]-x[-1])**2 + (line[1,1]-y[-1])**2 + (line[1,2]- z[-1])**2)
        # ax.text(line[1,0], line[1,1], line[1,2], f"Difference = {np.round(difference * 100, 2)} cm")
        ax.scatter(line[1,0], line[1,1], line[1,2], label = "Expected end point", color = "red")
        ax.view_init(elev=90, azim=-90)
    
    if (
        Roll is None and experiment not in [
            "Railroad",
            "Contour (HemiSphere)",
            "Contour (Skates)",
            "Draw",
            "Workspace"
        ]
    ):
        ax.plot(x, y, z, label = "Actual path")

    

    ax.scatter(x[0], y[0], z[0], label="Start")
    ax.scatter(x[-1], y[-1], z[-1], label="End")
    max_range = max(
        x.max() - x.min(),
        y.max() - y.min(),
        z.max() - z.min()
    )

    if axes_choice == 1:
        first_frame = True
        for i in range(0, len(valid_frames), step):
            frame = valid_frames[i]
            R_mat = Tvec_pose[frame][:3,:3]

            x_axis = R_mat[:, 0] * axis_length
            y_axis = R_mat[:, 1] * axis_length
            z_axis = R_mat[:, 2] * axis_length

            axes = [
                ("X", x_axis, "r"),
                ("Y", y_axis, "g"),
                ("Z", z_axis, "b")
            ]
            arrow_length = 0.5


            for name, axis_vec, colour in axes:

                
                ax.quiver(
                    x[i], y[i], z[i],
                    axis_vec[0], axis_vec[1], axis_vec[2],
                    length = arrow_length,
                    color = colour,
                    label = name if first_frame else None
                )

                tip = np.array([x[i], y[i], z[i]]) + axis_vec  * arrow_length
            first_frame = False


        R_end = Tvec_pose[valid_frames[-1]][:3, :3]
        R_start = Tvec_pose[valid_frames[0]][:3, :3]
        if Roll is not None:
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

                tip = np.array([x[0], y[0], z[0]]) + axis_vec  * arrow_length

                ax.text(
                    tip[0], tip[1], tip[2],
                    name
                )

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
                    x[0], y[0], z[0],
                    axis_vec[0], axis_vec[1], axis_vec[2],
                    linewidth = 5,
                    color = "black",
                    label = "End"
                )

                tip = np.array([x[0], y[0], z[0]]) + axis_vec  * arrow_length

                ax.text(
                    tip[0], tip[1], tip[2],
                    name
                )


            stationary_frames = []
            start_stationary_indices = []
            end_stationary_indices = []
            search_window = 30
            for i in range(len(valid_frames) - 1):
                R1 = Tvec_pose[valid_frames[i]][:3, :3]
                R2 = Tvec_pose[valid_frames[i + 1]][:3, :3]

                R_diff = R1.T @ R2

                angle = np.degrees(
                    R.from_matrix(R_diff).magnitude()
                )
                if angle < 0.5:
                    stationary_frames.append(i)

                start_stationary_indices = [        
                    i for i in stationary_frames
                    if i < search_window
                ]

                end_stationary_indices = [
                    i for i in stationary_frames
                    if i >= len(valid_frames) - search_window
                ]
                
            start_frames = [
                valid_frames[i]
                for i in start_stationary_indices
            ]
            end_frames = [
                valid_frames[i]
                for i in end_stationary_indices
            ]

            R_start_all = np.array([
                Tvec_pose[frame][:3, :3]
                for frame in start_frames
            ])

            R_end_all = np.array([
                Tvec_pose[frame][:3, :3]
                for frame in end_frames
            ])

            mean_R_start =  R.from_matrix(R_start_all).mean().as_matrix()
            mean_R_end =  R.from_matrix(R_end_all).mean().as_matrix()
            R_relative_local = mean_R_start.T @ mean_R_end
            R_relative_base = mean_R_end @ mean_R_start.T

            angle_deg = np.degrees(R.from_matrix(R_relative_local).magnitude())
            axis = str(Roll[-1]).lower()
            sign = 1 if Roll[0] == "+" else -1
            R_expected = R.from_euler(axis, sign * 90, degrees=True).as_matrix()

            R_error = R_expected.T @ R_relative_base
            
            angular_error = np.degrees(
                R.from_matrix(R_error).magnitude()
            )
            ax.text2D(
                1.05, 1,
                f"Angular deg: {angle_deg:.2f}°",
                transform=ax.transAxes
            )

            ax.text2D(
                1.05, 0.9,
                f"Angular error: {angular_error:.2f}°",
                transform=ax.transAxes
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
    ax.set_xlabel("X [m]",fontsize=12, fontweight="bold", labelpad = 7)
    ax.set_ylabel("Y [m]",fontsize=12, fontweight="bold", labelpad = 7)
    # ax.set_zticks([])
    # ax.set_xticks(np.linspace(-0.5, 0.1, 4))
    ax.set_zlabel("Z [m]",fontsize=12, fontweight="bold", labelpad = 7)

                                     

    if experiment == "Railroad":
        plate_distance = plate_distance[:3,3]
        y_mean = np.mean(y)
        rectangle_corners = np.array([[0.1475, 0.465, 0],
                                      [0.1475, 0.465, 0 +0.645], 
                                      [0.1475-0.664, 0.465, 0+0.645], 
                                      [0.1475-0.664, 0.465, 0],
                                      [0.1475, 0.465, 0]])

        corner_indices = []
        ax.plot(rectangle_corners[:,0], rectangle_corners[:,1], rectangle_corners[:,2], label = "Expected path")
        ax.view_init(elev=0, azim=-90)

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
                segment_errors.append(distance * 100)
                segment_closest_points.append(closest)

            best_segment = np.argmin(segment_errors)
            errors.append(segment_errors[best_segment])
            closest_points.append(segment_closest_points[best_segment])

        errors = np.array(errors)
        closest_points = np.array(closest_points)
        scatter = ax.scatter(trajectory[:,0], trajectory[:,1], trajectory[:,2], c = errors, cmap = "viridis", label = "Actual path")
        mean_deviation.append(np.mean(errors))
        max_deviation.append(max(errors))
        segment_errors = np.array(segment_errors)
        RMSE_value.append(np.sqrt(np.mean(errors**2)))
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Distance to expected path [cm]")

    if experiment == "Contour (HemiSphere)" or experiment == "Contour (Skates)":
        mesh = trimesh.load("Franka Emika Skatebaan 750x150x230.stl")
        mesh.apply_scale(0.001)
        landmarks = None



        if experiment == "Contour (Skates)":
            measured_features = np.array([[-0.2793585998213232, 0.4555793825651001 +.115,  0.0562935058130023],[-0.07406293579847205, 0.45524383683578407 +.115, 0.17576549563915167], [0.06447407423371669, 0.47050373371991017 + 0.115, 0.17943783826976145]])
            landmarks = np.array([[0.15, 0.029, 0],
                                    [0.36, 0.149, 0],
                                    [0.460, 0.149, 0]]
                                    )
            

        else:
            measured_features = np.array([[-0.23954077548629538, 0.44566789423227693+.115, 0.05752326941306718],[-0.06525600470370067, 0.4506335626430076 +.115, 0.18078264978629477], [0.03722975840697547, 0.4584975632328735 +0.115, 0.1834066164927075]])
            landmarks = np.array([[0.2, 0.029, 0],
                                    [0.36, 0.149, 0],
                                    [0.460, 0.149, 0]]
                                     )

        T = np.eye(4)
        r_cad = R.from_euler("x", 90, degrees=True).as_matrix()
        translation = []
        cad_feature_rotated = np.array([[r_cad@landmarks[0]], [r_cad@landmarks[1]], [r_cad@landmarks[2]]]) 
    

        for a in range(0, len(measured_features)):
            translation.append(measured_features[a] - cad_feature_rotated[a])

        translation = np.mean(translation, axis = 0)


        T[:3,:3] = r_cad 
        T[:3,3] = translation

        mesh.apply_transform(T)
        corner_indices = []
        ax.view_init(elev=25, azim=90)


        i = 1
        errors = []
        closest_points, distances, triangle_ids = trimesh.proximity.closest_point(mesh, trajectory)
        errors = distances * 100
        mean_deviation.append(np.mean(errors))
        max_deviation.append(max(errors))
        RMSE_value.append(np.sqrt(np.mean(errors**2)))
        ax.plot(trajectory[:,0], trajectory[:,1], trajectory[:,2])
        # scatter = ax.scatter(trajectory[:,0], trajectory[:,1], trajectory[:,2], c = errors, cmap = "viridis", label = "Actual path")

        # cbar = fig.colorbar(scatter, ax=ax)
        # cbar.set_label("Distance to CAD surface [cm]")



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
            edgecolor="none",
            label = "CAD of the contour"
        )

        ax.add_collection3d(mesh_collection)
        


    



    if experiment == "Rectangle":
        print("x=", straight_x, "y=", straight_y, "z=", straight_z)
        
        rectangle_corners = np.array([[0.24837867, 0.57250036, 0.0135858],[0.24837867 - 0.5, 0.57250036, 0.0135858], [0.24837867 - 0.5, 0.57250036 - 0.25, 0.0135858], [0.24837867, 0.57250036 - 0.25, 0.0135858], [0.24837867, 0.57250036, 0.0135858]])
        corner_indices = []
        ax.plot(rectangle_corners[:,0], rectangle_corners[:,1], rectangle_corners[:,2], label = "Expected path")
        ax.view_init(elev=90, azim=-90)

        print("Order: Top left -> Bottom left -> Bottom right -> Top right")
        corner_points = plt.ginput(3, show_clicks = True, timeout = 0)
        x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
        corner_index = []
        corner_indices = []
        projected = ax.transData.transform(np.column_stack((x2, y2)))
        i = 1
        colours = ['R', "g", "black", "brown"]
        for cx, cy in corner_points:
            
            clicked = ax.transData.transform((cx, cy))
            distances = np.linalg.norm(projected - clicked, axis = 1)
            
            corner_index = np.argmin(distances)
            corner_indices.append(np.argmin(distances))

            measured = trajectory[corner_index]
            expected = rectangle_corners[i]
            error = np.linalg.norm(measured - expected)
            ax.text(measured[0]-0.1, measured[1]+0.05, measured [2], f"Difference = {round(error * 100, 2)} cm")
            ax.scatter(*measured, label = f"Measured corner {i}", color = colours[i])
            i += 1
        measured = trajectory[-1]
        expected = rectangle_corners[4]
        error = np.linalg.norm(measured - expected)
        ax.text(measured[0]-0.1, measured[1]+0.05, measured [2], f"Difference = {round(error * 100, 2)} cm")
        ax.scatter(*measured, label = f"Measured end point", color = "red")
        segments = [
            trajectory[:corner_indices[0]],
            trajectory[corner_indices[0]:corner_indices[1]],
            trajectory[corner_indices[1]:corner_indices[2]],
            trajectory[corner_indices[2]:-1]
        ]
        expected_segments = [
            (rectangle_corners[0], rectangle_corners[1]),
            (rectangle_corners[1], rectangle_corners[2]),
            (rectangle_corners[2], rectangle_corners[3]),
            (rectangle_corners[3], rectangle_corners[4])
        ]

        segment_errors =[]
        for measured_segment, (a,b) in zip(segments, expected_segments):
            errors = []
            for point in measured_segment:
                error, _ = point_to_segment_distance(point, a,b)
                errors.append(error)
            segment_errors.append(np.array(errors))
        all_errors = np.concatenate(segment_errors)

        mean_deviation.append(np.mean(all_errors))
        max_deviation.append(max(all_errors))
        RMSE_value.append(np.sqrt(np.mean(all_errors**2)))
            

        distance = []
        # plt.show(block = False)
        for point in tool_distance[:(len(trajectory)-1)]:
            distance.append(np.linalg.norm(point))


        # fig = plt.figure()

        # plt.scatter(distance, all_errors)
    
    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc='lower center',
        bbox_to_anchor=(0.43, 0.08),
        ncol=2,
        fontsize=10,
        frameon=False
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.80,
        bottom=0.20,
        top=0.90
    )

    plt.show(block = False)

    # plt.savefig("plot.png", transparent=True, dpi=600, bbox_inches="tight")
    
def calculate_jitter(trajectory, disabled):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")


    valid_frames = sorted(
        frame for frame, pose in trajectory.items()
        if pose is not None
    )

    if len(valid_frames) < 5:
        return np.nan

    # Original frame indices, including gaps
    frames = np.asarray(valid_frames, dtype=float)

    # Raw positions (not interpolated)
    positions = np.array([
        trajectory[frame][:3, 3]
        for frame in valid_frames
    ])

    # Normalize actual frame indices
    progress = (frames - frames[0]) / (frames[-1] - frames[0])

    # Fit smoothing splines
    smooth_positions = np.column_stack([
        make_smoothing_spline(
            progress, positions[:, axis], lam=0.000005
        )(progress)
        for axis in range(3)
    ])

    # Residuals from smoothed trajectory
    residuals = positions - smooth_positions
    plt.plot(smooth_positions[:, 0], smooth_positions[:, 1], smooth_positions[:, 2])


    max_range = max(
        positions[:, 0].max() - positions[:, 0].min(),
        positions[:, 1].max() - positions[:, 1].min(),
        positions[:, 2].max() - positions[:, 2].min()
    )

    plt.plot(positions[:, 0], positions[:, 1], positions[:, 2])
    x_mid = (positions[:, 0].max() + positions[:, 0].min()) / 2
    y_mid = (positions[:, 1].max() + positions[:, 1].min()) / 2
    z_mid = (positions[:, 2].max() + positions[:, 2].min()) / 2

    half = max_range / 2

    ax.set_xlim(x_mid - half, x_mid + half)
    ax.set_ylim(y_mid - half, y_mid + half)
    ax.set_zlim(z_mid - half, z_mid + half)

    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X [m]",fontsize=12, fontweight="bold", labelpad = 7)
    ax.set_ylabel("Y [m]",fontsize=12, fontweight="bold", labelpad = 7)
    # ax.set_zticks([])
    # ax.set_xticks(np.linspace(-0.5, 0.1, 4))
    ax.set_zlabel("Z [m]",fontsize=12, fontweight="bold", labelpad = 7)
    # ax.title(f"{disabled}")
    plt.show(block = False)
    jitter_rms = np.sqrt(
        np.mean(np.sum(residuals**2, axis=1))
    )
    return jitter_rms * 1000  # metres to millimetres

# function to calculate the euclidean distance from a measured point to expected (also just for the graphs) (non-essential)
def point_to_segment_distance(p, a, b):
    ab = b - a

    t = np.dot(p - a, ab) / np.dot(ab, ab)
    t = np.clip(t, 0, 1)

    closest = a + t * ab
    distance = np.linalg.norm(p - closest)

    return distance, closest

def workspace_grid(height_str, starting_corner):

    x_values = np.linspace(-0.6, 0.6, 4)
    z_values = np.linspace(-0.6, 0.6, 4)

    heights = {
        "Lowest": -0.575,
        "Mid": 0,
        "High": 0.575
    }

    height = heights[height_str]
    starting_corner = starting_corner.lower()

    if starting_corner in ("top right", "bottom right"):
        x_values = x_values[::-1]

    if starting_corner in ("bottom left", "bottom right"):
        z_values = z_values[::-1]

    return np.array([
        [x, height, z]
        for i, z in enumerate(z_values)
        for x in (x_values if i % 2 == 0 else x_values[::-1])
    ])

def detect_tags(left_img, right_img):
    # CLAHE is used to increase contrast but is risky cause it can decrease accuracy/make wrong estimate. So it's only used if nothing is detected
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

    left_g  = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
    right_g = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

    dL = detector.detect(left_g)
    dR = detector.detect(right_g)

    if not dL:
        dL = detector.detect(clahe.apply(left_g))


    if not dR:
        dR = detector.detect(clahe.apply(right_g))

    return {
        "left": {c.tag_id: {"corners" : c.corners.copy(), "center" : c.center.copy()}for c in dL},
        "right": {d.tag_id: {"corners" : d.corners.copy(), "center" : d.center.copy()}for d in dR}}

# big function will explain as we go
def process_frame(iteration, T_base_reference, shape, allowed_left,
    allowed_right, cameraMatrix_left, distortionCoefficients_left, frame_contour_name = None, distance=None, tag=None, degrees=None, one_by_one_marker = None, left_img = None, right_img = None):
        # initiating all variables before the code starts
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


        # gathers all tags within either right or left camera (since ZED camera's have a right and left one) in one variable

        # tag_ids_left = [tag.tag_id for tag in dL]
        # tag_ids_right = [tag.tag_id for tag in dR]

        # print("\nMarkers detected left:", tag_ids_left)
        # print("Markers detected right:", tag_ids_right)

        # if len(dL) == 0:
        #     counters["left_missing"] += 1

        # if len(dR) == 0:
        #     counters["right_missing"] += 1

        # loads in the library with markers and their relative distance to the object reference frame (I generated this one using Solidworks, but becareful if you do can be very finicky with the commands)
        # I recommend having a seperate folder where you save these kinds of data if you're going to continue using this method
        # Winged is the design I ended up with
        if shape == "Square":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\BigBoi\Downloads\Python\Tracking\Cubegeometry.coord_systems_rel_Apriltag_fileCoM_semicolon.csv", obj_name="CoM")
        elif shape == "Dodecahedron":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\BigBoi\Downloads\Python\Tracking\Dodecacorrect.coord_systems_rel_Apriltag_fileCoM_semicolon.csv", obj_name="CoM")
        elif shape == "Icosahedron":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\BigBoi\Downloads\Python\Tracking\Truncasted icosahedron.coord_systems_rel_Apriltag_fileCoM_semicolon.csv", obj_name="CoM")
        elif shape == "Winged":
            marker_obj_dict = load_marker_obj_dict(r"C:\Users\BigBoi\Downloads\Python\Tracking\LFD_handle_REV-1.1_WC.coord_systems_rel_test_fileCoM_semicolon_version4.csv", obj_name="CoM")

            #These are specifically for experiments I ran. (Non-essential)
            if frame_contour_name == "skates": 
                marker_obj_dict[Endeffector][2, 3] = marker_obj_dict[Endeffector][2, 3] - skate_length
            elif frame_contour_name == "Workspace":
                marker_obj_dict[Endeffector][2, 3] = marker_obj_dict[Endeffector][2, 3] - force_sensor_length
            elif frame_contour_name == "hemisphere":
                marker_obj_dict[Endeffector][2, 3] = marker_obj_dict[Endeffector][2, 3] - hemi_sphere_length
        # A seperate loader for the base plate
        base_plate_dict = load_marker_obj_dict(r"C:\Users\BigBoi\Downloads\Python\Tracking\baseplate(Correct orientation).coord_systems_rel_Trial_fileCoM_semicolon.csv", obj_name="CoM")

        
        # code starts for the left camera (but both do the same thing)
        for marker_id, data in allowed_left.items():

            if marker_id in sizeByShape["BasePlate"]:

                mids_base_left.append(marker_id)

                markerPose(marker_id, "BasePlate", data["corners"], data["center"], cameraMatrix_left, distortionCoefficients_left, T_cam_base_left, side =  left_img)

            if marker_id in sizeByShape[shape]:

                mids_obj_left.append(marker_id)

                markerPose(marker_id, shape, data["corners"], data["center"], cameraMatrix_left, distortionCoefficients_left, T_cam_marker_meas_left, side = left_img)


                
        # for c in dL:  
        #     # Draws circles on the corners of the markers in the image
        #     for l in range(c.corners.shape[0]):
        #         cv2.circle(left_img, center=(int(c.corners[l][0]), int(c.corners[l][1])), radius=5, color=(0, 0,250))

        #     if c.tag_id in sizeByShape["BasePlate"]:
        #         mids_base_left.append(c.tag_id)
        #         markerPose(c.tag_id, "BasePlate", c.corners, c.center, left_img, cameraMatrixLeft, distortionCoefficientsLeft, T_cam_base_left)


        for marker_id, data in allowed_right.items():

            if marker_id in sizeByShape[shape]:

                mids_obj_right.append(marker_id)

                markerPose(marker_id, shape, data["corners"], data["center"], cameraMatrixRight_720p, distortionCoefficientsRight_720p, T_cam_marker_meas_right, side = right_img)

            if marker_id in sizeByShape["BasePlate"]:

                mids_base_right.append(marker_id)

                markerPose(marker_id, "BasePlate", data["corners"], data["center"], cameraMatrixRight_720p, distortionCoefficientsRight_720p, T_cam_base_right, side = right_img)

        # for d in dR:  
        #     for f in range(d.corners.shape[0]):
        #         cv2.circle(right_img, center=(int(d.corners[f][0]), int(d.corners[f][1])), radius=5, color=(0, 0,250))
        #     if d.tag_id in sizeByShape["BasePlate"]:
        #         mids_base_right.append(d.tag_id)
        #         markerPose(d.tag_id, "BasePlate", d.corners, d.center, right_img, cameraMatrixRight, distortionCoefficientsRight, T_cam_base_right)

        #     if d.tag_id in sizeByShape[shape]:
        #         mids_obj_right.append(d.tag_id)
        #         markerPose(d.tag_id, shape, d.corners, d.center, right_img, cameraMatrixRight, distortionCoefficientsRight, T_cam_marker_meas_right)


        # Uses posePicker to calculate the object frame expressed in the camera frame
        Tvec_obj_left, obj_inliers = posePicker(mids_obj_left, T_cam_marker_meas_left, cameraMatrix_left, distortionCoefficients_left, marker_obj_dict, "left", side = left_img)
        if Tvec_obj_left is not None:
            #End effector expressed in camera frame
            Tvec_ee_left = Tvec_obj_left @ np.linalg.inv(marker_obj_dict[Endeffector])
            t_ee_left = Tvec_ee_left[:3, 3]
            r_ee_left, _ = cv2.Rodrigues(Tvec_ee_left[:3, :3])
            if left_img is not None:
                cv2.drawFrameAxes(left_img, cameraMatrix_left, distortionCoefficients_left, r_ee_left, t_ee_left, 0.02)

        # Uses posePicker to calculate the base plate expressed in the camera frame
        if mids_base_left:
            Tvec_base_left, base_inliers = posePicker(mids_base_left, T_cam_base_left, cameraMatrix_left, distortionCoefficients_left, base_plate_dict, "left", side = left_img)
            if Tvec_base_left is not None and T_base_reference is None:
                T_base_reference = Tvec_base_left.copy()

        # calculates the object frame relative to the base plate frame if both exist/are detected otherwise skips the calculation
        if Tvec_ee_left is not None and T_base_reference is not None:
            Tvec_base_obj_left = np.linalg.inv(T_base_reference) @ Tvec_ee_left
            # Tvec_pose_left[iteration] = Tvec_base_obj_left.copy()
            min_value.append(np.linalg.norm(Tvec_ee_left[:3,3]))
            tool_distance.append(Tvec_ee_left[:3,3]) 

        else:
            # Tvec_pose_left[iteration] = None     
            Tvec_base_obj_left = None



        Tvec_obj_right, _ = posePicker(mids_obj_right, T_cam_marker_meas_right, cameraMatrixRight_720p, distortionCoefficientsRight_720p, marker_obj_dict, "right", side = right_img)
        if Tvec_obj_right is not None:
            Tvec_ee_right = Tvec_obj_right @ np.linalg.inv(marker_obj_dict[Endeffector])
            t_ee = Tvec_ee_right[:3, 3]
            r_ee, _ = cv2.Rodrigues(Tvec_ee_right[:3, :3])
            if right_img is not None:
                cv2.drawFrameAxes(right_img, cameraMatrixRight_720p, distortionCoefficientsRight_720p, r_ee, t_ee, 0.02)

        if mids_base_right:
            Tvec_base_right, _ = posePicker(mids_base_right, T_cam_base_right, cameraMatrixRight_720p, distortionCoefficientsRight_720p, base_plate_dict, "right", side = right_img)

        if Tvec_ee_right is not None and Tvec_base_right is not None:
                Tvec_base_obj_right = np.linalg.inv(Tvec_base_right) @ Tvec_ee_right
                Tvec_pose_right[iteration] = Tvec_base_obj_right.copy()
                
        else:
            Tvec_pose_right[iteration] = None   


        # print(f"Currently inspecting:"
        #         f"{tag + ' ' if tag else ' '}"
        #         f"{shape + " at "}"
        #         f"{degrees + "°" + ' ' if degrees else ''}" 
        #         f"{distance}")
        # T_base_reference, Tvec_pose_left
        if left_img is not None:
            cv2.imshow("Left", left_img)
            print(iteration)
            # cv2.imshow(f"{str(iteration)}_Left", left_img)

        # if right_img is not None:
        #     cv2.imshow(f"{str(iteration)}_Right", right_img)

        return T_base_reference, Tvec_base_obj_left, obj_inliers



# Runs most of the previously mentioned functions and packages that information as t_base reference(base plate in camera frame) and tvec_pose_left (object frame relative to the base plate)
def detection(shape, contour_name = None, path=None, zed_data = None, iteration = None, T_base_reference = None, one_by_one_marker = None):
    
    if path is None and zed_data is None:
        print("Provide image or zed data")

    if zed_data is not None and path is not None:
        print("Provide only one of either image or zed data")

    if path is not None:
        image = cv2.imread(path)
        T_base_reference, Tvec_pose_left = process_frame(image, image, iteration, T_base_reference, shape, frame_contour_name = contour_name, one_by_one_marker = one_by_one_marker, 
                                                         cameraMatrix_left= cameraMatrixLeft_720p, distortionCoefficients_left= distortionCoefficientsLeft_720p)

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
                # depth_map = depth_zed.get_data()
                frame_right = zed_right.get_data()
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                T_base_reference, Tvec_pose_left = process_frame(frame_position, T_base_reference, shape, one_by_one_marker = one_by_one_marker, cameraMatrix_left= cameraMatrixLeft_720p, distortionCoefficients_left= distortionCoefficientsLeft_720p,
                                                                  left_img = frame_left, right_img = frame_right)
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
experiments = ["Straight", "Rectangle", "Rotation", "Contour (HemiSphere)" , "Contour (Skates)", "Draw", "Railroad", "Workspace"]
coordinate_system = ["-X", "+X", "-Y", "+Y", "-Z", "+Z"]
orientation = [-45, 0, 45]
height_experiment = ["Lowest", "Mid", "High", "Second highest"]
workspace_points = {"Lowest" : np.array([[0.6, -0.575, -0.6],[0.2, -0.575, -0.6],[-0.2, -0.575, -0.6],[-0.6, -0.575, -0.6],
                                [0.6, -0.575, -0.2], [0.2, -0.575, -0.2],[-0.2, -0.575, -0.2] ,[-0.6, -0.575, -0.2],
                                [0.6, -0.575, 0.2], [0.2, -0.575, 0.2], [-0.2, -0.575, 0.2], [-0.6, -0.575, 0.2],
                                [0.6, -0.575, 0.6], [0.2, -0.575, 0.6], [-0.2, -0.575, 0.6], [-0.6, -0.575, 0.6]]),
                                "Mid" : np.array([[0.6, 0, -0.6],[0.2, 0, -0.6],[-0.2, 0, -0.6],[-0.6, 0, -0.6],
                                [0.6, 0, -0.2], [0.2, 0, -0.2],[-0.2, 0, -0.2] ,[-0.6, 0, -0.2],
                                [0.6, 0, 0.2], [0.2, 0, 0.2], [-0.2, 0, 0.2], [-0.6, 0, 0.2],
                                [0.6, 0, 0.6], [0.2, 0, 0.6], [-0.2, 0, 0.6], [-0.6, 0, 0.6]]),
                                "High" : np.array([[0.6, 0.575, -0.6],[0.2, 0.575, -0.6],[-0.2, 0.575, -0.6],[-0.6, 0.575, -0.6],
                                [0.6, 0.575, -0.2], [0.2, 0.575, -0.2],[-0.2, 0.575, -0.2] ,[-0.6, 0.575, -0.2],
                                [0.6, 0.575, 0.2], [0.2, 0.575, 0.2], [-0.2, 0.575, 0.2], [-0.6, 0.575, 0.2],
                                [0.6, 0.575, 0.6], [0.2, 0.575, 0.6], [-0.2, 0.575, 0.6], [-0.6, 0.575, 0.6]])}

workspace_order = {"Lowest 0" : "Bottom left", "Lowest 45" : "Top Right", "Lowest -45" : "Bottom Right",
                   "Mid 0" : "Bottom Left", "Mid 45" : "Top Left", "Mid -45" : "Bottom Right",
                   "High 0" : "Top Right", "High 45" : "Top Right", "High -45" : "Top Right"}

gravity_acceleration = 9.81

Trial = {1 : [152, 155, 236, 237, 242, 243, 246, 247, 248, 249, 259, 260, 264, 266, 278, 279, 284, 286, 298, 299, 303, 304, 310, 311, 315, 316, 323, 328, 331, 336], 
         2 : [300, 301, 310, 311, 314, 315, 316, 317, 321, 325, 326, 327, 329, 332, 333, 339, 340, 345, 346, 350, 351, 354, 355, 356, 357, 358, 360, 367, 369, 370, 371, 373, 375, 378, 385, 387, 393, 394, 398, 400, 411, 412],
         3 : [238, 262, 263, 265, 266, 267, 268, 273, 274, 275, 276, 280, 281, 282, 283, 291, 292, 329, 330, 347, 348, 353, 354, 368, 370],
         4 : [319, 320, 327, 328, 329, 330, 332, 333, 337, 338, 342, 343, 367, 369, 372, 373, 374, 375, 377, 378, 379, 380, 384, 386, 399, 400, 401, 402, 404, 407],
         5 : [286, 288, 339, 340],
         6 : [287, 288], 
         7 : [291, 292],
         8 : [255, 257], 
         9 : [267],
         10 : [408, 410, 413, 415]}


ID_run = {}
ID_corners = {}
run_through = False

straight_x = []
straight_y = []
straight_z = []
RMSE_value = []
max_deviation =[]
mean_deviation = []
tool_distance = []
Tvec_pose_left = {}
Tvec_pose_right = {}
angular_changing = []
draw = {}
experiment_i = 0
frame_i = 0
csv_file = {}
EPS = 1E-6
step = 30
axis_length = 0.03
hemi_sphere_length = 72 / 1000
skate_length = 53 / 1000
force_sensor_length = -38/1000
Zed = False
Png = False
min_value = []
l=0


# camera information you can get this from the zed cameras
fx=1545.34
fy=1545.23
cx=965.12
cy=549.06
k1=-0.0350476
k2=0.0189104
k3=-0.00164579
k4=-0.000970431
k5 = 0
k6 = 0
p1= 0
p2 = 0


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

distortionCoefficientsLeft_720p = np.array([k11, k12, p11, p12, k13, k14, k15, k16])
distortionCoefficientsLeft_1080p = np.array([k1, k2, p1, p2, k3, k4, k5, k6])

distortionCoefficientsRight_720p = np.array([k21, k22, p21, p22, k23, k24, k25, k26])

cameraMatrixLeft_720p= np.array([[fx1, 0, cx1],
               [0, fy1, cy1],
               [0, 0, 1]])

cameraMatrixLeft_1080p= np.array([[fx, 0, cx],
               [0, fy, cy],
               [0, 0, 1]])

cameraMatrixRight_720p= np.array([[fx2, 0, cx2],
               [0, fy2, cy2],
               [0, 0, 1]])

# start of the actually interactive part of the code. Numbers 1 and 2 are essentially irrelevant since I used these parts for experimental data collecting, only 3 is useful for others
choice = int(input("Please input, which data file you would wish to access from: First Day (1), Second Day (2), Winged(3), Workspace (4) \n"))

if choice != 3 and choice != 4:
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
elif int(choice) == 4:
    T_base_reference = None
    Tvec_pose_left.clear()
    ID_run = {}
    experimental_data = {}
    height_choice = int(input("Please choose a height: Low (1), Mid (2), High (3), Second heighest (4)"))
    orientation_choice = int(input("Please choose an orientation: -45° (1), 0° (2), 45 (3)"))
    axes_choice = int(input("Would you like axes with that?: Yes(1), No (2)"))
    chosen_folder =str(height_experiment[height_choice - 1] +" "+ str(orientation[orientation_choice - 1]))
    newImgPath = img_path / "Workspace" / chosen_folder
    experiment_number = 8
    sorted_files = sorted([doc for doc in newImgPath.iterdir()])

    for frame_i, file in enumerate(sorted_files, start=1):

        image = cv2.imread(str(file))
        if image is None:
            continue
        height, width = image.shape[:2]
        image = image[:, :width//2].copy()
        ID_run[frame_i] = detect_tags(image, image)
        ID_run[frame_i]["image"] = image
    T_base_reference, trajectory, all_inliers = trajectory_calc(
        ID_run, contour_name="Workspace"
    )
    reference = workspace_grid(
        height_experiment[height_choice - 1],
        workspace_order[chosen_folder]
    )

    workspace_positions = {}

    for frame_id, pose in trajectory.items():

        workspace_positions[frame_id] = {
            "measured": pose[:3, 3] if pose is not None else None,
            "expected": reference[(frame_id - 1) // 5],
            "point_id": (frame_id - 1) // 5 + 1
        }
    workspace_measured_points = np.array([data["measured"] for data in workspace_positions.values()])
    workspace_expected = np.array([data["expected"] for data in workspace_positions.values()])
    workspace_point_id = np.array([data["point_id"] for data in workspace_positions.values()])
    total_frames = len(sorted_files)
    # angular_changes, flagged_frames = calculate_angular_changes(trajectory)
    total_frames = len(ID_run)
    figure_plotting(trajectory, experiment_i, chosen_folder, axes_choice, experiments[experiment_number - 1], T_base_reference, height_experiment = str(chosen_folder+"°"))


elif int(choice) == 3:
        T_base_reference = None
        Tvec_pose_left.clear()
        experiment_number = int(input("Choose experiment: Straight(1), Rectangle(2), Rotation(3), Contour (Hemisphere)(4), Contour (Skates)(5),  Draw(6), Railroad(7)"))
        # gravity compensation answer where the gravity pointing relative to the base plate. For example, base plate is just regularly on table with markers pointing up the gravity would be -Z, since the Z axis of the markers points in the same direction as the markers
        gravity_direction = int(input("Please select a direction for the gravity relative to the base plate X(0), Y(1), Z(2)"))
        plus_minus = input("Gravity direction (+/-): ").strip()
        # this is absolutely dependend on your layout/file structure mine is (general python file) / (Marker folder) / (specific experiments)
        newImgPath = img_path / shape[3] / experiments[experiment_number - 1]
        experiment_type = experiments[experiment_number-1]
        # asks whether you want to go through all recorded data in a folder or one by one through them
        autoplay_choice = int(input("Autoplay: Active(1), Inactive(2)"))
        experimental_data = {}
        all_results = {}
        # Adds axes to graphs if yes kinda non-essential
        axes_choice = int(input("Would you like axes with that?: Yes(1), No (2)"))
        decreasing_markers = int(input("Would you like to run through the decreasing marker protocol?: Yes(1), No(2)"))
        # Runs through the folder selected (for me it was used to run through the trials of one experiment)
        for f in newImgPath.iterdir():
            print(experiment_i, f.name)
            print("Found:", f.name)
            # if using the Bota recording method(this method gives you seperate folders for each recording), this is used to track how many folders are within that initial experiment folder
            number_folders = len([folders for folders in newImgPath.iterdir() if folders.is_dir()])
            # Kind of non essential this is specifically for one of the experiments I did where I measured rotational data
            if experiment_number == 3:
                Roll_choice = input("Please choose from the following experiments: -X(1), +X(2), -Y(3), +Y(4), -Z(5), +Z(6)")
                for folder in sorted(Path(".").glob(f"**/*{coordinate_system[int(Roll_choice)-1]}")):
                    for file in folder.iterdir():
                        if file.is_file() and file.suffix.lower() == ".svo2":
                            print(Path(file), "OKAY")
                            Tvec_pose_left.clear()
                            T_base_reference = None
                            Zed = True
                            zed_data = zed_picker(file, autoplay_choice)
                            total_frames = zed.get_svo_number_of_frames()
                            # T_base_reference, Tvec_pose_left = detection("Winged",zed_data =  zed_data, T_base_reference = T_base_reference, one_by_one_marker = decreasing_markers)
                            zed.close()
                            experiment_i += 1
                            figure_plotting(Tvec_pose_left, experiment_i, file.name, axes_choice, experiments[experiment_number - 1], T_base_reference, Roll = coordinate_system[int(Roll_choice)-1])
                            experimental_data[f"Experiment {experiment_i}"]["name"]= Path(file.name).stem
                
            # Used to process SVO2 files(from the ZED camera) the structure of the files that I used will be explained in the README.txt 
            # THIS CODE REQUIRES YOU TO DOWNLOAD NVIDIA CUDA AND ZED DK (otherwise just comment this out)
            elif f.is_file() and f.suffix.lower() == ".svo2":
                Tvec_pose_left.clear()
                T_base_reference = None
                Zed = True
                zed_data = zed_picker(f, autoplay_choice)
                total_frames = zed.get_svo_number_of_frames()
                experiment_i += 1


                ID_run = {}
                zed_left = zed_data["zed_left"]
                zed_right = zed_data["zed_right"]
                runtime_params = zed_data["runtime_params"]

                frame_end = zed_data["frame_end"]

                while zed.get_svo_position() <= frame_end:
                    
                    err = zed.grab(runtime_params)

                    if err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                        break

                    if err != sl.ERROR_CODE.SUCCESS:
                        continue

                    frame_i = zed.get_svo_position()

                    if frame_i > frame_end:
                        break

                    # Retrieve actual images from the SVO2 recording
                    zed.retrieve_image(zed_left, sl.VIEW.LEFT)
                    zed.retrieve_image(zed_right, sl.VIEW.RIGHT)

                    left_img = zed_left.get_data()
                    right_img = zed_right.get_data()

                    ID_run[frame_i] = detect_tags(left_img, right_img)


                    trial_number = int(Path(f.name).stem.split("_")[-1])
                    context_frames = 2  # Number of frames before and after

                    selected_frames = Trial.get(trial_number, [])

                    frames_to_process = {
                        f
                        for target_frame in selected_frames
                        for f in range(target_frame - context_frames, target_frame + context_frames + 1)
                        if 0 <= f < total_frames
                    }
                    if frame_i in frames_to_process:

                        process_frame(
                            iteration=frame_i,
                            T_base_reference=None,
                            shape="Winged",
                            allowed_left=ID_run[frame_i]["left"],
                            allowed_right=ID_run[frame_i]["right"],
                            cameraMatrix_left= cameraMatrixLeft_720p, 
                            distortionCoefficients_left= distortionCoefficientsLeft_720p,
                            frame_contour_name=contour_name,
                            left_img=left_img.copy(),
                            right_img=right_img.copy()
                        )
                        cv2.waitKey(0)
                        # if cv2.waitKey(0) & 0xFF == ord("q"):
                        #     break
                cv2.destroyAllWindows()

                zed.close()
                    
                    

                
                wing_ids = [78, 511, 26, 438, 254, 69, 32, 200]


                if decreasing_markers == 1:
                    configurations = range(len(wing_ids) + 1)

                else:
                    configurations = range(1)


                results = {}

                for n_disabled in configurations:

                    disabled_ids = wing_ids[:n_disabled]

                    T_base_reference, trajectory, all_inliers = trajectory_calc(ID_run, disabled_ids = disabled_ids, contour_name = contour_name)
                    angular_changes, flagged_frames = calculate_angular_changes(trajectory)

                    total_frames = len(ID_run)

                    valid_frames = []

                    for frame_id, pose in trajectory.items():
                        if pose is None:
                            continue

                        position = pose[:3, 3]
                        rotation = pose[:3, :3]

                        if (
                            np.all(np.isfinite(position))
                            and np.all(np.isfinite(rotation))
                            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                            and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)
                        ):
                            valid_frames.append(frame_id)

                    valid_count = len(valid_frames)
                    invalid_count = total_frames - valid_count

                    success_rate = (
                        valid_count / total_frames * 100
                        if total_frames else 0.0
                    )

                    print(
                        f"Excluded markers: {n_disabled} | "
                        f"Total frames: {total_frames} | "
                        f"Valid poses: {valid_count} | "
                        f"Invalid poses: {invalid_count} | "
                        f"Tracking availability: {success_rate:.2f}%"
                    )

                    jitter_rms = calculate_jitter(trajectory, disabled_ids)
                    results[n_disabled] = {
                        "disabled_ids": disabled_ids.copy(),
                        "trajectory": trajectory.copy(),
                        "valid_frame_rate": success_rate,
                        "jitter_rms_mm": jitter_rms,
                        "All_inliers" : np.mean([list(all_inliers.values())]),
                        "angular_changes": angular_changes,
                        "flagged_frames": flagged_frames,
                        "flagged_transition": len(flagged_frames),
                        "max_angular_change_deg": max(
                            angular_changes.values(), default=np.nan
                        ),
                        "flagged_transition_count": len(flagged_frames),
                        "95%" : np.percentile(
                                    list(angular_changes.values()), 95
                                ) if angular_changes else np.nan
                                                        
                    }




                    print(
                        f"Recording: {f.name}, "
                        f"Configuration: {n_disabled}, "
                        f"Tracking success: {success_rate:.2f}%"
                    )

                    if n_disabled == 0 and valid_frames:
                        figure_plotting(trajectory, experiment_i, f.name, axes_choice, experiments[experiment_number - 1], T_base_reference, trial_number = n_disabled)
                    # Full-marker trajectory is the reference

                if 0 in results and 8 in results:
        
                    full = results[0]["trajectory"]
                    cube = results[8]["trajectory"]

                    orientation_differences = []

                    for frame in sorted(set(full) & set(cube)):

                        T_full = full[frame]
                        T_cube = cube[frame]

                        if T_full is None or T_cube is None:
                            continue

                        R_full = T_full[:3, :3]
                        R_cube = T_cube[:3, :3]

                        difference = np.degrees(
                            R.from_matrix(R_full.T @ R_cube).magnitude()
                        )

                        orientation_differences.append(difference)

                    if orientation_differences:
                        print("\nFULL vs CUBE-ONLY ORIENTATION COMPARISON")
                        print(f"Mean difference: {np.mean(orientation_differences):.6f}°")
                        print(f"Maximum difference: {np.max(orientation_differences):.6f}°")
                        print(f"Frames compared: {len(orientation_differences)}")


                reference = results[0]["trajectory"]

                for n_disabled, result in results.items():

                    trajectory = result["trajectory"]

                    # Only compare frames where both configurations have valid poses
                    common_frames = [
                        frame for frame in reference
                        if frame in trajectory
                        and reference[frame] is not None
                        and trajectory[frame] is not None
                    ]

                    if common_frames:

                        differences = np.array([
                            trajectory[frame][:3, 3] - reference[frame][:3, 3]
                            for frame in common_frames
                        ])

                        # 3D RMS positional difference in millimetres
                        rms_difference = np.sqrt(
                            np.mean(np.sum(differences**2, axis=1))
                        ) * 1000

                    else:
                        rms_difference = np.nan

                    result["rms_difference_mm"] = rms_difference
                    result["common_frames"] = len(common_frames)

                all_results[Path(f.name).stem] = results

                # Retain the original full-marker trajectory
                Tvec_pose_left = results[0]["trajectory"]


                experimental_data[f"Experiment {experiment_i}"]["name"] = Path(f.name).stem


            

            # code used to process the BOTA data runs through one folder at a time and runs through all png's in one go (file structure required is in the README.txt, though you could alter the code for simpler access)
            elif f.is_dir():
                Tvec_pose_left.clear()
                T_base_reference = None
                file_path = f/ "zed_zed_node_rgb_color_rect_image_compressed"
                sorted_files = sorted([doc for doc in file_path.iterdir()], key = lambda doc : int(doc.stem))
                png_files = list(file_path.glob("*.png"))
                total_frames = len(png_files)
                ID_run = {}
                frame_i = 0
                experiment_i += 1
                # These if statements were used for experiments (non-essential)
                if experiments[experiment_number - 1] == "Contour (HemiSphere)":
                    contour_name = "hemisphere"

                elif experiments[experiment_number - 1] == "Contour (Skates)":
                    contour_name = "skates"
                # The actual part that runs through the files goes through each experiment folder one by one. Figure plotting is non-essential for the function of the code but is nice for visualization

                for frame_i, file in enumerate(sorted_files, start=1):

                    image = cv2.imread(str(file))

                    if image is None:
                        continue
                    
                    ID_run[frame_i] = detect_tags(image, image)


                wing_ids = [78, 511, 26, 438, 254, 69, 32, 200]

                if decreasing_markers == 1:
                    configurations = range(len(wing_ids) + 1)
                else:
                    configurations = range(1)  


                results = {}

                for n_disabled in configurations:

                    disabled_ids = wing_ids[:n_disabled]

                    T_base_reference, trajectory, all_inliers = trajectory_calc(ID_run, disabled_ids=disabled_ids, contour_name=contour_name)
                    
                    angular_changes, flagged_frames = calculate_angular_changes(trajectory)
                    total_frames = len(ID_run)

                    valid_frames = []

                    for frame_id, pose in trajectory.items():
                        if pose is None:
                            continue

                        position = pose[:3, 3]
                        rotation = pose[:3, :3]

                        if (
                            np.all(np.isfinite(position))
                            and np.all(np.isfinite(rotation))
                            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
                            and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)
                        ):
                            valid_frames.append(frame_id)

                    valid_count = len(valid_frames)
                    invalid_count = total_frames - valid_count

                    success_rate = (
                        valid_count / total_frames * 100
                        if total_frames else 0.0
                    )

                    print(
                        f"Excluded markers: {n_disabled} | "
                        f"Total frames: {total_frames} | "
                        f"Valid poses: {valid_count} | "
                        f"Invalid poses: {invalid_count} | "
                        f"Tracking availability: {success_rate:.2f}%"
                    )

                    jitter_rms = calculate_jitter(trajectory, disabled_ids)
                    results[n_disabled] = {
                        "disabled_ids": disabled_ids.copy(),
                        "trajectory": trajectory.copy(),
                        "valid_frame_rate": success_rate,
                        "jitter_rms_mm": jitter_rms,
                        "All_inliers" : np.mean([list(all_inliers.values())]),
                        "angular_changes": angular_changes,
                        "flagged_frames": flagged_frames,
                        "max_angular_change_deg": max(
                            angular_changes.values(), default=np.nan
                        ),
                        "flagged_transition_count": len(flagged_frames),
                        "95%" : np.percentile(
                                    list(angular_changes.values()), 95
                                ) if angular_changes else np.nan
                    }

                    print(
                        f"Trial: {f.name}, "
                        f"Disabled: {disabled_ids}, "
                        f"Tracking success: {success_rate:.2f}%"
                    )

                    if n_disabled == 0 and valid_frames:
                        figure_plotting(trajectory, experiment_i, f.name, axes_choice, experiments[experiment_number - 1], T_base_reference, trial_number=n_disabled)
                    # Full-marker trajectory is the reference
                    reference = results[0]["trajectory"]

                    

                if 0 in results and 8 in results:
                
                        full = results[0]["trajectory"]
                        cube = results[8]["trajectory"]
    
                        orientation_differences = []
    
                        for frame in sorted(set(full) & set(cube)):
    
                            T_full = full[frame]
                            T_cube = cube[frame]
    
                            if T_full is None or T_cube is None:
                                continue
    
                            R_full = T_full[:3, :3]
                            R_cube = T_cube[:3, :3]
    
                            difference = np.degrees(
                                R.from_matrix(R_full.T @ R_cube).magnitude()
                            )
    
                            orientation_differences.append(difference)
    
                        if orientation_differences:
                            print("\nFULL vs CUBE-ONLY ORIENTATION COMPARISON")
                            print(f"Mean difference: {np.mean(orientation_differences):.6f}°")
                            print(f"Maximum difference: {np.max(orientation_differences):.6f}°")
                            print(f"Frames compared: {len(orientation_differences)}")

                reference = results[0]["trajectory"]
                for n_disabled, result in results.items():
                
                        trajectory = result["trajectory"]

                        # Only compare frames where both configurations have valid poses
                        common_frames = [
                            frame for frame in reference
                            if frame in trajectory
                            and reference[frame] is not None
                            and trajectory[frame] is not None
                        ]

                        if common_frames:

                            differences = np.array([
                                trajectory[frame][:3, 3] - reference[frame][:3, 3]
                                for frame in common_frames
                            ])

                            # 3D RMS positional difference in millimetres
                            rms_difference = np.sqrt(
                                np.mean(np.sum(differences**2, axis=1))
                            ) * 1000

                        else:
                            rms_difference = np.nan

                        result["rms_difference_mm"] = rms_difference
                        result["common_frames"] = len(common_frames)
                all_results[Path(f.name).stem] = results
                
                # Keep the normal/full-marker trajectory available
                Tvec_pose_left = results[0]["trajectory"]


                    # all_results[Path(f.name).stem] = results 

                    # figure_plotting(Tvec_pose_left, experiment_i, f.name, axes_choice, experiments[experiment_number - 1], T_base_reference)



                # elif decreasing_markers == 2:    
                #     for file in sorted_files:
                #         Png = True
                #         frame_i+=1
                #         T_base_reference, Tvec_pose_left = detection("Winged", contour_name =  contour_name, path = file, iteration = frame_i, T_base_reference = T_base_reference)
                #     figure_plotting(Tvec_pose_left, experiment_i, f.name, axes_choice, experiments[experiment_number - 1], T_base_reference)
                #saves the data calculated/recovered from the files into a big dictionary that is useable later
                
                experimental_data[f"Experiment {experiment_i}"]["name"]= f.name
                # Since this is the BOTA system it also comes with a CSV file, unless you were too lazy to attach the force sensor (I don't recommend doing that). This reads that csv file and saves it to the same big dictionary
                for comma in f.iterdir():       
                    if comma.suffix.lower() == ".csv":
                        experimental_data[f"Experiment {experiment_i}"]["csv"]= pd.read_csv(comma)

            print("Current iteration", experiment_i)
            
            print("Total frames:", total_frames)
        #Experiment data processing (Non-essential)

        rows = []

        for trial, configurations in all_results.items():
            for n_disabled, result in configurations.items():
                rows.append({
                    "trial": trial,
                    "disabled": n_disabled,
                    "success_rate": result["valid_frame_rate"],
                    "rms_difference_mm": result["rms_difference_mm"],
                    "jitter_rms_mm": result["jitter_rms_mm"],
                    "All_inliers" : result["All_inliers"],
                    "max_angular_change_deg": result["max_angular_change_deg"],
                    "flagged_frames": result["flagged_frames"],
                    "flagged_transition_count": result["flagged_transition_count"],
                    "95%" : result["95%"]
                })

        df = pd.DataFrame(rows)
        df.to_csv("Railroad.csv", index = False, sep = ";")
        summary = df.groupby("disabled").agg(
            success_mean=("success_rate", "mean"),
            success_std=("success_rate", "std"),
            difference_mean=("rms_difference_mm", "mean"),
            difference_std=("rms_difference_mm", "std"),
            jitter_mean=("jitter_rms_mm", "mean"),
            jitter_std=("jitter_rms_mm", "std")
        )

        print(summary)
        k = input("DSF")
        
        print(np.array(np.mean([RMSE_value])),"±", np.mean(np.std([RMSE_value])), "RMSE")
        print(np.array(np.mean([max_deviation])),"±",np.mean(np.std([max_deviation])),   "max deviation")
        print(np.array(np.mean([mean_deviation])),"±",np.mean(np.std([mean_deviation])), "mean deviation")

        # Initializing variables
        resampled_positions = []
        resampled_quaternions = []
        jitter_data = {}
        durations = []
        mean_quaternions = []
        individual_axes = []
        # this is the folder name of the image folder within the BOTA folders. I don't recommend changes them, too much effort.
        rgb_col = "zed.zed_node.rgb.color.rect.image.compressed"

        # I couldn't think of a way to extract the fps from the ZED files so I needed this to calculate time elapsed, but since the CSV folders do have it you can simply enter 0 if you used the BOTA thingy. 
        fps = int(input("Please input the fps of the video files. Only enter 0 if there is a CSV file available"))
        # Gathers a bunch of data from the BOTA folders actual starting indexes, since the force sensor is highly inconsistent with when it actually wants to start up for some reason (if you're doing experiments I recommend waiting a couple
        # of seconds before you start the experiment, especially if the force sensor is important for the experiment. Saves a lot of hassle.)

        for experiment_name, experiment in sorted(
            experimental_data.items(),
            key=lambda item: int(item[1]["name"].split("_")[-1])):
            if experiment["csv"] is not None:
                valid_rgb = (experiment["csv"][rgb_col].notna() & (experiment["csv"][rgb_col] != 0))
                first_valid_idx = experiment["csv"].index[valid_rgb][0]
                last_valid_idx = experiment["csv"].index[valid_rgb][-1]
                # Sections the csv file into the actually important bits
                csv_section = experiment["csv"].loc[first_valid_idx:last_valid_idx].copy()
                temp_time = pd.to_datetime(csv_section["bota_driver_node.wrench.timestamp"])
                time_sec = (temp_time - temp_time.iloc[0]).dt.total_seconds().to_numpy()
                common_progress = time_sec / time_sec[-1]
                n_points = last_valid_idx - first_valid_idx 
            else:
                n_points = 1000
                common_progress = np.linspace(0,1,n_points)     

            mean_progress = np.linspace(0,1,n_points)
            t = np.asarray([experiment["frames"]], dtype = float).flatten()

            position = np.asarray([experiment["positions"]], dtype = float)
            position = np.squeeze(position)
            poses = np.asarray(experiment["poses"]) 

            progress = (t-t[0])/(t[-1]-t[0])
            rotations = R.from_quat(poses)

            slerp = Slerp(progress, rotations)
            fig = plt.figure()
            
            # interpolation for the quaternions and position 

            quat_interp = slerp(common_progress).as_quat()

            x_interp = np.interp(mean_progress, progress, position[:,0])
            y_interp = np.interp(mean_progress, progress, position[:,1])
            z_interp = np.interp(mean_progress, progress, position[:,2])

            length_data = np.linspace(0, 1, len(position[:,0]))
            x_spline = make_smoothing_spline(length_data, position[:, 0], lam=0.00005)
            y_spline = make_smoothing_spline(length_data, position[:, 1], lam=0.00005)
            z_spline = make_smoothing_spline(length_data, position[:, 2], lam=0.00005)

            x_smooth = x_spline(length_data)
            y_smooth = y_spline(length_data)
            z_smooth = z_spline(length_data)

            quat_mean_interp = slerp(mean_progress).as_quat()
            # weight_ee = float(input("Please insert the weight on the sensing side of the force sensor (in kg)"))
            resampled_positions.append(np.column_stack([x_interp, y_interp, z_interp]))
            durations.append(t[-1]-t[0])
            resampled_quaternions.append(quat_mean_interp)
            gravity_rotation = R.from_quat(quat_interp)
            gravity_base = np.zeros(3)

            #gravity compensation
            gravity_base[gravity_direction] = (
                9.81 if plus_minus == "+" else -9.81
            )   

            # gravity_compensation = (
            #     gravity_rotation.inv().apply(gravity_base) * weight_ee
            # )
            gravity_compensation = (
                gravity_rotation.inv().apply(gravity_base)
            )


            print(np.shape(gravity_compensation[:,0].squeeze()))
            plt.axhline(y = (csv_section["bota_driver_node.wrench.wrench.force.x"]).to_numpy()[0], label = "X")
            plt.axhline(y =(csv_section["bota_driver_node.wrench.wrench.force.y"]).to_numpy()[0], label = "Y")
            plt.axhline(y =(csv_section["bota_driver_node.wrench.wrench.force.z"]).to_numpy()[0], label = "Z")
            print((csv_section["bota_driver_node.wrench.wrench.force.x"]).to_numpy()[0], "we/e this is")

            # fig = plt.figure()
            # ax = fig.add_subplot(111, projection="3d")
            # individual_axes.append((ax, experiment_name))
            # ax.set_title(f"Draw {experiment_name}")
            # # ax.plot(x_mean, y_mean, z_mean, label = "Repetition")
            # # ax.scatter(x_mean[-1], y_mean[-1], z_mean[-1], label = "End point", color = "red")
            # ax.set_xlabel("X [m]")
            # ax.set_ylabel("Y [m]")
            # ax.set_zlabel("Z [m]")
            # handles, labels = ax.get_legend_handles_labels()

            # fig.legend(
            #     handles, labels,
            #     loc='lower center',
            #     bbox_to_anchor=(0.43, 0.2),
            #     ncol=2,
            #     fontsize=10,
            #     frameon=False
            # )

            # fig.subplots_adjust(
            #     left=0.05,
            #     right=0.80,
            #     bottom=0.20,
            #     top=0.90
            # )

            # ax.set_zticks([])

            # Saves the data from the experiment after interpolation into the BOTA file format so it can be used on the robot
            if experiment["csv"] is not None: 
                time_spline = time_sec
                time_sec_int = (csv_section["bota_driver_node.wrench.header.stamp.sec"]).to_numpy()
                int_ns_time = (csv_section["bota_driver_node.wrench.header.stamp.nanosec"]).to_numpy()
                # fx = (csv_section["bota_driver_node.wrench.wrench.force.x"]).to_numpy() + gravity_compensation[:,0].squeeze()*weight_ee
                # fy = (csv_section["bota_driver_node.wrench.wrench.force.y"]).to_numpy() + gravity_compensation[:,1].squeeze()*weight_ee
                # fz = (csv_section["bota_driver_node.wrench.wrench.force.z"]).to_numpy() + gravity_compensation[:,2].squeeze()*weight_ee
                fx = (csv_section["bota_driver_node.wrench.wrench.force.x"]).to_numpy() - (csv_section["bota_driver_node.wrench.wrench.force.x"]).to_numpy()[0]
                fy = (csv_section["bota_driver_node.wrench.wrench.force.y"]).to_numpy() - (csv_section["bota_driver_node.wrench.wrench.force.y"]).to_numpy()[0]
                fz = (csv_section["bota_driver_node.wrench.wrench.force.z"]).to_numpy() - (csv_section["bota_driver_node.wrench.wrench.force.z"]).to_numpy()[0]

                plt.plot(fx, label = "Xsens")
                plt.plot(fy, label = "Ysens")
                plt.plot(fz, label = "Zsens")
                fig.legend()
                plt.show()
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
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.x" : x_interp,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.y" : y_interp,
                    "NS_1.franka_robot_state_broadcaster.current_pose.pose.position.z" : z_interp,
                    "bota_post.wrench_body_compensated.wrench.torque.x" : tau_x, 
                    "bota_post.wrench_body_compensated.wrench.torque.y" : tau_y,
                    "bota_post.wrench_body_compensated.wrench.torque.z" : tau_z,
                    "bota_post.wrench_body_compensated.wrench.force.x" : fx,
                    "bota_post.wrench_body_compensated.wrench.force.y" : fy,
                    "bota_post.wrench_body_compensated.wrench.force.z" : fz
                }
                # exports the data into a CSV file that should work on the robot (not tested as of writting)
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
        print(jitter_data)
        # The rest of the code is for calculating a spline and comparing that to the trajectory data of an individual experiment (non-essential)
        mean_quaternions = []

        mean_trajectory = np.mean(resampled_positions, axis = 0)
        std_trajectory = np.std(resampled_positions, axis=0)    
        resampled_quaternions = np.array(resampled_quaternions)
        resampled_positions = np.array(resampled_positions)
        x_all = resampled_positions[:, :, 0]
        y_all = resampled_positions[:, :, 1]
        z_all = resampled_positions[:, :, 2]
        x_min, x_max = x_all.min(), x_all.max()
        y_min, y_max = y_all.min(), y_all.max()
        z_min, z_max = z_all.min(), z_all.max()

        max_range = max(
            x_max - x_min,
            y_max - y_min,
            z_max - z_min
        )
        
        x_mid = (x_max + x_min) / 2
        y_mid = (y_max + y_min) / 2
        z_mid = (z_max + z_min) / 2
        half = max_range / 2
        for ax, experiment_name in individual_axes:
            ax.set_xlim(x_mid - half, x_mid + half)
            ax.set_ylim(y_mid - half, y_mid + half)
            ax.set_zlim(z_mid - half, z_mid + half)
            ax.view_init(elev=90, azim=-90)
            ax.set_box_aspect((1, 1, 1))
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))

            ax.tick_params(axis="x", labelsize=8, pad=2)
            ax.tick_params(axis="y", labelsize=8, pad=2)
            ax.tick_params(axis="z", labelsize=8)
            ax.plot(
                mean_trajectory[:, 0],
                mean_trajectory[:, 1],
                mean_trajectory[:, 2],
                linewidth=3,
                label="Mean trajectory"
            )

            ax.figure.savefig(f"Draw {experiment_name}.png", transparent=True, dpi=1200, bbox_inches="tight")
            
        plt.show()
        for i in range(len(mean_progress)):
            rotations_at_i = R.from_quat(resampled_quaternions[:, i, :])
            mean_rotation = rotations_at_i.mean()
            mean_quaternions.append(mean_rotation.as_quat())

        mean_quaternions = np.array(mean_quaternions)


        
        mean_x_spline = make_smoothing_spline(mean_progress, mean_trajectory[:, 0], lam=0.00005)
        mean_y_spline = make_smoothing_spline(mean_progress, mean_trajectory[:, 1], lam=0.00005)
        mean_z_spline = make_smoothing_spline(mean_progress, mean_trajectory[:, 2], lam=0.00005)


        mean_x_smooth = mean_x_spline(mean_progress)
        mean_y_smooth = mean_y_spline(mean_progress)
        mean_z_smooth = mean_z_spline(mean_progress)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.set_title(f"{experiments[experiment_number-1]} splined graph")
        ax.plot(mean_trajectory[:,0], mean_trajectory[:,1], mean_trajectory[:,2], label = "Mean trajectory")
        # ax.scatter( mean_trajectory[:,0][0],  mean_trajectory[:,1][0],  mean_trajectory[:,2][0], label="Start")
        # ax.scatter( mean_trajectory[:,0][-1],  mean_trajectory[:,1][-1],  mean_trajectory[:,2][-1], label="End")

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
        ax.set_zticks([])
        
        ax.plot(
            mean_x_smooth,
            mean_y_smooth,
            mean_z_smooth,
            label="Spline"
        )


        for i in range(0,len(mean_quaternions),step):
            rot = R.from_quat(mean_quaternions[i])
            R_mat = rot.as_matrix()

            x_axis = R_mat[:, 0] * axis_length
            y_axis = R_mat[:, 1] * axis_length
            z_axis = R_mat[:, 2] * axis_length

            ax.quiver(
                mean_x_smooth[i], mean_y_smooth[i], mean_z_smooth[i],
                x_axis[0], x_axis[1], x_axis[2]
            )

            ax.quiver(
                mean_x_smooth[i], mean_y_smooth[i], mean_z_smooth[i],
                y_axis[0], y_axis[1], y_axis[2]
            )

            ax.quiver(
                mean_x_smooth[i], mean_y_smooth[i], mean_z_smooth[i],
                z_axis[0], z_axis[1], z_axis[2]
            )

        ax.legend()
        
        plt.show()

        print(mean_trajectory[0])
        print([mean_x_smooth[0], mean_y_smooth[0], mean_z_smooth[0]])

        print(mean_trajectory[-1])
        print([mean_x_smooth[-1], mean_y_smooth[-1], mean_z_smooth[-1]])
        if experiment["csv"] is None: 
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.position.x"] = mean_x_smooth
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.position.y"] = mean_y_smooth
            smoothed_experimental_data["NS_1.franka_robot_state_broadcaster.current_pose.pose.position.z"] = mean_z_smooth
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