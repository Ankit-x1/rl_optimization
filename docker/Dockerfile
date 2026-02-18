FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /workspace

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch torchvision torchaudio \
    && pip install --no-cache-dir deepspeed wandb pyyaml einops

COPY . /workspace/neuralopt-alpha
WORKDIR /workspace/neuralopt-alpha

RUN pip install -e .

CMD ["python", "scripts/train_meta.py", "--task", "synthetic", "--steps", "200"]
