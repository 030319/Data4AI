from setuptools import find_packages, setup

setup(
    name="graphgen",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "networkx",
        "numpy",
        "tiktoken",
    ],
)
