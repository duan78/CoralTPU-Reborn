
from setuptools import setup, find_packages

setup(
    name="coral-reborn-nlp",
    version="1.0.0",
    packages=find_packages(include=["coral.nlp*"]),
    install_requires=[
        "numpy>=1.21.0",
        "typing-extensions>=4.0.0"
    ],
    python_requires=">=3.8",
    author="CoralTPU-Reborn Team",
    description="NLP optimizations for Coral TPU",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
