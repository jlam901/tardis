import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# Load your txt file
data = np.loadtxt("Ring-Sphere_OriginIntersect.txt",skiprows=1,delimiter=",")

# Extract columns
X = data[:, 0]
Y = data[:, 1]
Z = data[:, 2]
C = data[:, 3]   # color values

# 3D plot
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(X, Y, Z, c=C, cmap='bwr', s=3)

# Add colorbar (this is the key)
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Euclidicity")

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Ring-Sphere Intersection with Euclidicity Gradient")

# Ensure results folder exists
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

plt.tight_layout()

# Save into results folder
outfile = os.path.join(results_dir, "Ring_Sphere_colored.pdf")
plt.savefig(outfile, dpi=300, bbox_inches='tight')
plt.close()
