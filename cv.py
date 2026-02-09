import pybullet as p
import pybullet_data
import numpy as np
import cv2
import cv2.aruco as aruco
import time
import os


p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)

p.loadURDF("plane.urdf")

robot = p.loadURDF(
    r"c:\Users\devya\Desktop\nir3\triple_pendulum.urdf",
    useFixedBase=True
)

camera_link_index = None
for i in range(p.getNumJoints(robot)):
    name = p.getJointInfo(robot, i)[12].decode()
    if name == "camera_link":
        camera_link_index = i

assert camera_link_index is not None, "camera_link не найден"


#Создание ArUco маркера

dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(dictionary, parameters)

marker_id = 0
marker_size_px = 800
marker_img = aruco.generateImageMarker(dictionary, marker_id, marker_size_px)
cv2.imwrite("marker.png", marker_img)

marker_texture = p.loadTexture("marker.png")

visual_shape = p.createVisualShape(
    shapeType=p.GEOM_MESH,
    fileName="marker.obj",
    rgbaColor=[1,1,1,1],
    meshScale=[1,1,1]
)

collision_shape = p.createCollisionShape(
    shapeType=p.GEOM_MESH,
    fileName="marker.obj",
    meshScale=[1,1,1]
)

marker_body = p.createMultiBody(
    baseMass=0,
    baseCollisionShapeIndex=collision_shape,
    baseVisualShapeIndex=visual_shape,
    basePosition=[0,4,1.6],
    baseOrientation=p.getQuaternionFromEuler([0,0,0])
)

p.changeVisualShape(
    marker_body,
    -1,
    textureUniqueId=marker_texture,
    specularColor=[0,0,0]
)


#  Камера

def get_camera_image(robot_id, camera_link_index,
                     width=1024, height=1024, fov=60,
                     near=0.01, far=5.0):

    state = p.getLinkState(
        robot_id,
        camera_link_index,
        computeForwardKinematics=True
    )

    cam_pos = np.array(state[4])
    cam_orn = state[5]

    R = np.array(p.getMatrixFromQuaternion(cam_orn)).reshape(3,3)

    forward = R[:,2]   # OpenGL камера смотрит вдоль -Z
    up = R[:,1]

    target = cam_pos + forward

    view_matrix = p.computeViewMatrix(
        cameraEyePosition=cam_pos,
        cameraTargetPosition=target,
        cameraUpVector=up
    )

    projection_matrix = p.computeProjectionMatrixFOV(
        fov=fov,
        aspect=width/height,
        nearVal=near,
        farVal=far
    )

    img = p.getCameraImage(
        width,
        height,
        viewMatrix=view_matrix,
        projectionMatrix=projection_matrix,
        renderer=p.ER_TINY_RENDERER
    )

    rgb = np.reshape(img[2], (height, width, 4))
    rgb = rgb[:, :, :3].astype(np.uint8)

    return rgb


#  Camera intrinsics

width = 1024
height = 1024
fov = 60

f = width / (2 * np.tan(np.deg2rad(fov)/2))

camera_matrix = np.array([
    [f,0,width/2],
    [0,f,height/2],
    [0,0,1]
])

dist_coeffs = np.zeros((5,1))


# Основной цикл

while True:



    p.stepSimulation()

    frame = get_camera_image(
        robot,
        camera_link_index,
        width,
        height,
        fov
    )

    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    corners, ids, rejected = detector.detectMarkers(frame_gray)

    if ids is not None:

        print("Маркер найден!")

        aruco.drawDetectedMarkers(frame_bgr, corners, ids)

        marker_length = 0.8

        obj_points = np.array([
            [-marker_length/2,  marker_length/2, 0],
            [ marker_length/2,  marker_length/2, 0],
            [ marker_length/2, -marker_length/2, 0],
            [-marker_length/2, -marker_length/2, 0]
        ], dtype=np.float32)

        for corner in corners:

            img_points = corner.reshape(4,2).astype(np.float32)

            success, rvec, tvec = cv2.solvePnP(
                obj_points,
                img_points,
                camera_matrix,
                dist_coeffs
            )

            if success:
                cv2.drawFrameAxes(
                    frame_bgr,
                    camera_matrix,
                    dist_coeffs,
                    rvec,
                    tvec,
                    0.3
                )

    cv2.imshow("camera", frame_bgr)

    if cv2.waitKey(10) & 0xFF == 27:
        break

p.disconnect()
cv2.destroyAllWindows()
