
import numpy as np
def quat_norm(q):
    n=np.linalg.norm(q)
    return q/n if n>1e-12 else np.array([1,0,0,0],float)
def quat_mul(q1,q2):
    w1,x1,y1,z1=q1; w2,x2,y2,z2=q2
    return np.array([
        w1*w2-x1*x2-y1*y2-z1*z2,
        w1*x2+x1*w2+y1*z2-z1*y2,
        w1*y2-x1*z2+y1*w2+z1*x2,
        w1*z2+x1*y2-y1*x2+z1*w2])
def quat_to_dcm(q):
    w,x,y,z=q
    return np.array([
        [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]
    ])
def quat_kinematics(q,w):
    wx,wy,wz=w
    O=np.array([[0,-wx,-wy,-wz],[wx,0,wz,-wy],[wy,-wz,0,wx],[wz,wy,-wx,0]])
    return 0.5*O@q


def dcm_to_quat(C):
    """
    Convert DCM to quaternion q=[q0,q1,q2,q3] (scalar-first).
    Assumes C maps body->inertial (right-handed).
    """
    C = np.array(C, dtype=float)
    tr = float(np.trace(C))
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        q0 = 0.25 * S
        q1 = (C[2,1] - C[1,2]) / S
        q2 = (C[0,2] - C[2,0]) / S
        q3 = (C[1,0] - C[0,1]) / S
    else:
        if (C[0,0] > C[1,1]) and (C[0,0] > C[2,2]):
            S = np.sqrt(1.0 + C[0,0] - C[1,1] - C[2,2]) * 2.0
            q0 = (C[2,1] - C[1,2]) / S
            q1 = 0.25 * S
            q2 = (C[0,1] + C[1,0]) / S
            q3 = (C[0,2] + C[2,0]) / S
        elif C[1,1] > C[2,2]:
            S = np.sqrt(1.0 + C[1,1] - C[0,0] - C[2,2]) * 2.0
            q0 = (C[0,2] - C[2,0]) / S
            q1 = (C[0,1] + C[1,0]) / S
            q2 = 0.25 * S
            q3 = (C[1,2] + C[2,1]) / S
        else:
            S = np.sqrt(1.0 + C[2,2] - C[0,0] - C[1,1]) * 2.0
            q0 = (C[1,0] - C[0,1]) / S
            q1 = (C[0,2] + C[2,0]) / S
            q2 = (C[1,2] + C[2,1]) / S
            q3 = 0.25 * S

    q = np.array([q0, q1, q2, q3], dtype=float)
    n = np.linalg.norm(q)
    if n > 1e-12:
        q /= n
    return q
