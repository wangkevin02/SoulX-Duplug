import torch
import subprocess

print("="*50)
print(f"GPU: {torch.cuda.get_device_name(0)}")
cap = torch.cuda.get_device_capability()
print(f"Compute Capability: {cap[0]}.{cap[1]}")
print(f"PyTorch CUDA: {torch.version.cuda}")

try:
    import tensorrt as trt
    print(f"TensorRT: {trt.__version__}")
except:
    print("TensorRT: Not installed")

result = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap',
                        '--format=csv,noheader'], capture_output=True, text=True)
print(f"nvidia-smi: {result.stdout.strip()}")
print("="*50)
