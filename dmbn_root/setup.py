import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

description = (
    "Implementation of DMBN with pytorch"
)

setuptools.setup(
    name="dmbn-torch",
    version="0.1.0",
    author="Marco Gabriele Fedozzi",
    author_email="marco.fedozzi@iit.it",
    description=description,
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://gitlab.iit.it/cognitiveInteraction/dmbn-torch",
    packages=setuptools.find_packages(exclude=["tests", "tests.*"]),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v2 (GPLv2)",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.8',
    install_requires=[]
)