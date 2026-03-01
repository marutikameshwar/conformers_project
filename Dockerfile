FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# Install system dependencies for audio and networking
RUN apt-get update && apt-get install -y \
    sox \
    libsox-dev \
    libsox-fmt-all \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/voxscale

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Environment setup for torch distributed
ENV OMP_NUM_THREADS=1
ENV NCCL_DEBUG=INFO

CMD ["python", "main.py"]
