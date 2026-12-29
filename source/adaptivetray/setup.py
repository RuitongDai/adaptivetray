from setuptools import find_packages, setup

setup(
    name="adaptivetray",
    version="0.1.0",
    python_requires=">=3.11",
    packages=find_packages(),
    package_data={
        "adaptivetray": [
            "assets/models/F4/*.urdf",
            "assets/models/F4/F4_revo2_tray.json",
            "assets/models/F4/meshes/*",
            "assets/models/revo2/urdf/revo2_fixed_grasp.urdf",
            "assets/models/revo2/meshes/hands/*/*/*.STL",
        ]
    },
    install_requires=["gymnasium==1.2.1", "numpy", "scipy", "PyYAML", "tensorboard", "GitPython"],
    extras_require={"export": ["onnx"], "video": ["moviepy"], "test": ["pytest"]},
)
