from setuptools import setup, find_packages
from pathlib import Path

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="finetunex",
    version="0.3.1",
    author="Your Name",
    author_email="you@example.com",
    description="A blazing-fast, production-ready fine-tuning framework for LLMs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/FineTuneX",
    packages=find_packages(exclude=["tests*", "notebooks*", "docs*"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.2.0",
        "transformers>=4.40.0",
        "datasets>=2.18.0",
        "peft>=0.10.0",
        "accelerate>=0.29.0",
        "bitsandbytes>=0.43.0",
        "trl>=0.8.0",
        "pydantic>=2.0",
        "pyyaml>=6.0",
        "rich>=13.0",
        "wandb>=0.16.0",
        "evaluate>=0.4.0",
        "rouge-score>=0.1.2",
        "sentencepiece>=0.2.0",
        "safetensors>=0.4.0",
        "einops>=0.7.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4",
            "pytest-cov>=4.1",
            "black>=24.0",
            "ruff>=0.3.0",
            "mypy>=1.8",
            "pre-commit>=3.6",
            "ipykernel>=6.29",
        ],
        "deepspeed": [
            "deepspeed>=0.14.0",
        ],
        "flash-attn": [
            "flash-attn>=2.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "finetunex=finetunex.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="llm fine-tuning lora qlora transformers pytorch deep-learning nlp",
)
