import numpy as np
import casadi as cs
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from itertools import product, combinations
from utils import unit_vec

def q_to_rot_mat(q, is_casadi=False):
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]

    if is_casadi == False:
        rot_mat = np.array([
            [1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx ** 2 + qy ** 2)]])

    else:
        rot_mat = cs.vertcat(
            cs.horzcat(1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)),
            cs.horzcat(2 * (qx * qy + qw * qz), 1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qw * qx)),
            cs.horzcat(2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx ** 2 + qy ** 2)))

    return rot_mat

class SDFObstacle:
    def __init__(self, position, orientation_quat, linear_vel, angular_vel):
        self.p = np.array(position)
        self.v = np.array(linear_vel)
        self.w = np.array(angular_vel)
        self.q = np.array(orientation_quat) if orientation_quat is not None else np.array([1,0,0,0])

        self.type = None
        self.name = None

    def to_local(self, x_world, is_casadi):
        R = q_to_rot_mat(self.q, is_casadi=is_casadi)
        return R.T @ (x_world - self.p)

    def get_velocity_at_point(self, x_world, is_casadi):
        r = x_world - self.p
        if is_casadi:
            return self.v + cs.cross(self.w, r)
        else:
            return self.v + np.cross(self.w, r)

class SphereSDF(SDFObstacle):
    def __init__(self, radius, **kwargs):
        super().__init__(**kwargs)
        self.radius = radius

    def dist(self, x_world):
        is_casadi = isinstance(x_world, (cs.SX, cs.MX))
        p_local = self.to_local(x_world, is_casadi)
        if is_casadi:
            return cs.norm_2(p_local) - self.radius
        else:
            return np.linalg.norm(p_local) - self.radius

class BoxSDF(SDFObstacle):
    def __init__(self, half_extents, **kwargs):
        super().__init__(**kwargs)
        self.b = np.array(half_extents)

    def dist(self, x_world):
        is_casadi = isinstance(x_world, (cs.SX, cs.MX))
        p_local = self.to_local(x_world, is_casadi)

        if is_casadi:
            d = cs.fabs(p_local) - self.b
            outside = cs.norm_2(cs.fmax(d, 0))
            inside = cs.fmin(cs.fmax(d[0], cs.fmax(d[1], d[2])), 0)
            return outside + inside
        else:
            d = np.abs(p_local) - self.b
            outside = np.linalg.norm(np.maximum(d, 0))
            inside = np.minimum(np.max(d), 0)
            return outside + inside

class CylinderSDF(SDFObstacle):
    def __init__(self, radius, height, **kwargs):
        super().__init__(**kwargs)
        self.r = radius
        self.h = height / 2

    def dist(self, x_world):
        is_casadi = isinstance(x_world, (cs.SX, cs.MX))
        p_local = self.to_local(x_world, is_casadi)

        if is_casadi:
            d_rho = cs.norm_2(p_local[:2]) - self.r
            d_z = cs.fabs(p_local[2]) - self.h
            outside = cs.norm_2(cs.fmax(cs.vertcat(d_rho, d_z), 0))
            inside = cs.fmin(cs.fmax(d_rho, d_z), 0)
            return outside + inside
        else:
            d_rho = np.linalg.norm(p_local[:2]) - self.r
            d_z = np.abs(p_local[2]) - self.h
            outside = np.linalg.norm(np.maximum([d_rho, d_z], 0))
            inside = np.minimum(np.max([d_rho, d_z]), 0)
            return outside + inside


def measure_risk(obstacle, agent_pos, agent_vel):
    d = obstacle.dist(agent_pos)
    is_casadi = isinstance(agent_pos, (cs.SX, cs.MX))
    v_obs = obstacle.get_velocity_at_point(agent_pos, is_casadi)
    v_rel = agent_vel - v_obs

    if is_casadi:
        grad = cs.SX.sym('grad', 3)
        d_dot = cs.dot(v_rel, grad)
    else:
        grad = np.array([1, 0, 0])
        d_dot = np.dot(v_rel, grad)

    return {
        "distance": d,
        "is_collision": d <= 0,
        "closing_velocity": d_dot
    }

def get_sdf_gradient(sdf_obj, x_world, eps=1e-4):
    if isinstance(x_world, (cs.SX, cs.MX)):
        grad = cs.MX.zeros(3)
        for i in range(3):
            step = cs.MX.zeros(3)
            step[i] = eps
            grad[i] = (sdf_obj.dist(x_world + step) - sdf_obj.dist(x_world - step)) / (2 * eps)
        norm = cs.norm_2(grad)
    else:
        grad = np.zeros(3)
        for i in range(3):
            step = np.zeros(3)
            step[i] = eps
            grad[i] = (sdf_obj.dist(x_world + step) - sdf_obj.dist(x_world - step)) / (2 * eps)
        norm = np.linalg.norm(grad)
    return grad / norm if norm > 0 else grad

class Environment:
    def __init__(self, xmin=-6.6, ymin=-6.5, zmin=-2, xmax=6.5, ymax=6.5, zmax=12):

        self.obstacles = []
        self.boundary = np.array([xmin, ymin, zmin, xmax, ymax, zmax])

    def add_obstacle(self, obs_type, name, **kwargs):
        if obs_type == 'sphere':
            obs = SphereSDF(**kwargs)
        elif obs_type == 'box':
            obs = BoxSDF(**kwargs)
        elif obs_type == 'cylinder':
            obs = CylinderSDF(**kwargs)
        else:
            raise ValueError(f"Unknown obstacle type: {obs_type}")

        obs.name = name
        obs.type = obs_type
        self.obstacles.append(obs)
        return obs

    def get_all_distances(self, x_query):
        is_casadi = isinstance(x_query, (cs.SX, cs.MX))

        distances = []
        for obs in self.obstacles:
            distances.append(obs.dist(x_query))

        if is_casadi:
            return cs.vertcat(*distances)
        else:
            return np.array(distances)

    def get_min_distance(self, x_query):
        d_vec = self.get_all_distances(x_query)
        if isinstance(x_query, (cs.SX, cs.MX)):
            return cs.mmin(d_vec)
        else:
            return np.min(d_vec)

    def plot_boundary(self, ax, boundary):
        x_min, y_min, z_min, x_max, y_max, z_max = boundary

        verts = [
            [x_min, y_min, z_min], [x_max, y_min, z_min],
            [x_max, y_max, z_min], [x_min, y_max, z_min], [x_min, y_min, z_min],
            [x_min, y_min, z_max], [x_max, y_min, z_max],
            [x_max, y_max, z_max], [x_min, y_max, z_max], [x_min, y_min, z_max],
            [x_max, y_min, z_max], [x_max, y_min, z_min],
            [x_max, y_max, z_min], [x_max, y_max, z_max],
            [x_min, y_max, z_max], [x_min, y_max, z_min]
        ]
        verts = np.array(verts)
        ax.plot(verts[:, 0], verts[:, 1], verts[:, 2], 'k--', alpha=0.2)

    def plot_aabb(self, ax, aabb):
        P = aabb.p
        E = aabb.b

        x_min, y_min, z_min = P - E
        x_max, y_max, z_max = P + E

        x = [x_min, x_max, x_max, x_min, x_min]
        y = [y_min, y_min, y_max, y_max, y_min]
        z = [z_min, z_min, z_min, z_min, z_min]

        for s, e in combinations(np.array(list(product((x_min, x_max), (y_min, y_max), (z_min, z_max)))), 2):
            if np.sum(np.abs(s - e) == 2 * E) == 1:
                ax.plot3D(*zip(s, e), color='r', alpha=0.6, linewidth=2)


    def plot_sphere(self, ax, sphere):
        C = sphere.p
        R = sphere.radius

        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        x = R * np.outer(np.cos(u), np.sin(v)) + C[0]
        y = R * np.outer(np.sin(u), np.sin(v)) + C[1]
        z = R * np.outer(np.ones(np.size(u)), np.cos(v)) + C[2]

        ax.plot_surface(x, y, z, color='b', alpha=0.3, linewidth=0)

    def plot_cylinder(self, ax, cylinder):
        C = cylinder.p
        R = cylinder.r
        H = cylinder.h * 2

        z_side = np.linspace(C[2] - H/2, C[2] + H/2, 20)
        theta = np.linspace(0, 2 * np.pi, 50)
        theta_grid, z_grid = np.meshgrid(theta, z_side)

        x_grid = R * np.cos(theta_grid) + C[0]
        y_grid = R * np.sin(theta_grid) + C[1]
        ax.plot_surface(x_grid, y_grid, z_grid, color='g', alpha=0.3, linewidth=0)

        r_cap = np.linspace(0, R, 10)
        r_grid, t_grid = np.meshgrid(r_cap, theta)

        x_cap = r_grid * np.cos(t_grid) + C[0]
        y_cap = r_grid * np.sin(t_grid) + C[1]

        ax.plot_surface(x_cap, y_cap, np.full_like(x_cap, C[2] - H/2), color='g', alpha=0.5)
        ax.plot_surface(x_cap, y_cap, np.full_like(x_cap, C[2] + H/2), color='g', alpha=0.5)


def setup_the_world():
    env = Environment()
    env.add_obstacle('sphere', name="sphere 0.8",
                     radius=0.6,
                     position=[5.3, -0.0, 1.2],
                     orientation_quat=[1,0,0,0],
                     linear_vel=[0,0,0],
                     angular_vel=[0,0,0])
    env.add_obstacle('sphere', name="sphere 1.0",
                     radius=1.0,
                     position=[-3.0, 3.0, 7.0],
                     orientation_quat=[1,0,0,0],
                     linear_vel=[0,0,0],
                     angular_vel=[0,0,0])
    env.add_obstacle('box', name="box 1",
                     half_extents=[0.5, 0.5, 1.0],
                     position=[1.0, 2.0, 4.7],
                     orientation_quat=[1,0,0,0],
                     linear_vel=[0, 0, 0],
                     angular_vel=[0, 0, 0])
    env.add_obstacle('box', name="box 2",
                     half_extents=[1.0, 0.8, 0.5],
                     position=[-2.0, -3.0, 4.2],
                     orientation_quat=[1,0,0,0],
                     linear_vel=[0, 0, 0],
                     angular_vel=[0, 0, 0])


    return env

def run_demo():
    sphere = SphereSDF(radius=1.0, position=[0, 0, 0], orientation_quat=None,
                       linear_vel=[0, 0, 0], angular_vel=[0, 0, 0])

    box = BoxSDF(half_extents=[0.5, 0.5, 0.5], position=[3, 0, 0], orientation_quat=None,
                 linear_vel=[-1.0, 0, 0], angular_vel=[0, 0, 0])

    cylinder = CylinderSDF(radius=0.3, height=2.0, position=[0, 3, 0], orientation_quat=None,
                           linear_vel=[0, 0, 0], angular_vel=[0, 0, 5.0])

    obstacles = {"Sphere": sphere, "Moving Box": box, "Spinning Cylinder": cylinder}

    agent_pos = np.array([1.2, 0.1, 0.0])
    agent_vel = np.array([0.2, 0.0, 0.0])

    print(f"{'Obstacle':<18} | {'Dist':<8} | {'Safety Dir (Grad)':<20} | {'Closing Vel':<10}")
    print("-" * 75)

    for name, obs in obstacles.items():
        d = obs.dist(agent_pos)
        grad = get_sdf_gradient(obs, agent_pos)

        v_obs = obs.get_velocity_at_point(agent_pos)
        v_rel = agent_vel - v_obs
        closing_vel = np.dot(v_rel, grad)

        status = "COLLISION" if d <= 0 else "SAFE"

        print(f"{name:<18} | {d:>7.2f}  | {str(np.round(grad,2)):<20} | {closing_vel:>10.2f} ({status})")
