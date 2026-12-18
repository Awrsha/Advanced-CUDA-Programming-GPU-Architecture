# PyTorch models on edge devices with ExecuTorch

ExecuTorch is PyTorch's export and runtime stack for running models on mobile, embedded, and other edge devices. A typical workflow is:

1. Build and validate the model in PyTorch.
2. Export the model for the chosen backend and target device.
3. Run it with the matching ExecuTorch runtime.
4. Package and deploy the runtime and model for the target platform.

The backend affects supported operators, hardware acceleration, and build steps. Follow the [official ExecuTorch getting started guide](https://docs.pytorch.org/executorch/stable/getting-started.html) for the current export and runtime APIs, then choose a [backend for the target platform](https://docs.pytorch.org/executorch/stable/).

For a minimal PyTorch graph-export example, see [torch_export.py](torch_export.py). A PyTorch exported program is an intermediate export artifact; it is not itself the final ExecuTorch runtime package.
