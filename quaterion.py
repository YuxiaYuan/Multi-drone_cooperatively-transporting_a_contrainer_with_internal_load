import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from mpl_toolkits.mplot3d import Axes3D

def normalize(v):
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0])
    return v / n

def rodrigues_rotate(v, axis, theta):
    axis = normalize(axis)
    return (
        v * np.cos(theta)
        + np.cross(axis, v) * np.sin(theta)
        + axis * np.dot(axis, v) * (1 - np.cos(theta))
    )

v_original = np.array([1.0, 0.5, 0.0])
axis_init = np.array([0.0, 0.0, 1.0])
theta_init_deg = 45.0

fig = plt.figure(figsize=(9, 8))
ax = fig.add_subplot(111, projection='3d')
plt.subplots_adjust(left=0.12, bottom=0.32)

def draw(axis_vec, theta_deg):
    ax.cla()

    axis_unit = normalize(axis_vec)
    theta = np.deg2rad(theta_deg)
    v_rot = rodrigues_rotate(v_original, axis_unit, theta)

    lim = 1.5
    ax.set_xlim([-lim, lim])
    ax.set_ylim([-lim, lim])
    ax.set_zlim([-lim, lim])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("3D Rotation Around an Axis")

    ax.set_box_aspect([1, 1, 1])

    ax.quiver(0, 0, 0, 1, 0, 0, color='gray', alpha=0.4)
    ax.quiver(0, 0, 0, 0, 1, 0, color='gray', alpha=0.4)
    ax.quiver(0, 0, 0, 0, 0, 1, color='gray', alpha=0.4)

    ax.quiver(0, 0, 0,
              axis_unit[0], axis_unit[1], axis_unit[2],
              color='red', linewidth=2, label='Axis u')
    ax.quiver(0, 0, 0,
              -axis_unit[0], -axis_unit[1], -axis_unit[2],
              color='red', linewidth=2, alpha=0.3)

    ax.quiver(0, 0, 0,
              v_original[0], v_original[1], v_original[2],
              color='blue', linewidth=2, label='Original vector')

    ax.quiver(0, 0, 0,
              v_rot[0], v_rot[1], v_rot[2],
              color='green', linewidth=2, label='Rotated vector')

    text = (
        f"u = [{axis_unit[0]:.2f}, {axis_unit[1]:.2f}, {axis_unit[2]:.2f}]\n"
        f"theta = {theta_deg:.1f} deg"
    )
    ax.text2D(0.02, 0.95, text, transform=ax.transAxes)

    ax.legend()
    fig.canvas.draw_idle()

ax_ux = plt.axes([0.15, 0.22, 0.7, 0.03])
ax_uy = plt.axes([0.15, 0.17, 0.7, 0.03])
ax_uz = plt.axes([0.15, 0.12, 0.7, 0.03])
ax_th = plt.axes([0.15, 0.07, 0.7, 0.03])

s_ux = Slider(ax_ux, 'u_x', -1.0, 1.0, valinit=axis_init[0])
s_uy = Slider(ax_uy, 'u_y', -1.0, 1.0, valinit=axis_init[1])
s_uz = Slider(ax_uz, 'u_z', -1.0, 1.0, valinit=axis_init[2])
s_th = Slider(ax_th, 'theta (deg)', 0.0, 360.0, valinit=theta_init_deg)

def update(val):
    axis_vec = np.array([s_ux.val, s_uy.val, s_uz.val])
    draw(axis_vec, s_th.val)

s_ux.on_changed(update)
s_uy.on_changed(update)
s_uz.on_changed(update)
s_th.on_changed(update)

draw(axis_init, theta_init_deg)
plt.show()
