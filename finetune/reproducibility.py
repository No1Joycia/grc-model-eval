"""One enforced numerical policy, covered by the pipeline code fingerprint."""
import os

POLICY = dict(deterministic_algorithms=True, warn_only=False,
              cublas_workspace_config=':4096:8', cudnn_benchmark=False)


def worker_environment(env):
    # Set before the isolated worker imports Torch or initializes CUDA.
    return dict(env, CUBLAS_WORKSPACE_CONFIG=POLICY['cublas_workspace_config'])


def configure():
    import torch
    if torch.cuda.is_available() and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != POLICY['cublas_workspace_config']:
        raise RuntimeError('Launch through qoherent-ft: deterministic CUDA workspace must be configured before startup')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    return POLICY.copy()
