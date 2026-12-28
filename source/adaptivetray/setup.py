from setuptools import find_packages, setup

setup(
    name="adaptivetray",
    version="0.1.0",
    python_requires=">=3.11",
    packages=find_packages(),
    package_data={"adaptivetray": ["assets/models/F4/*.urdf", "assets/models/F4/meshes/*"]},
    install_requires=["gymnasium==1.2.1", "numpy", "PyYAML", "tensorboard", "GitPython"],
    extras_require={"export": ["onnx"], "video": ["moviepy"], "test": ["pytest"]},
)
