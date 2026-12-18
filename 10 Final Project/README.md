# MNIST CUDA capstone

This section contains a PyTorch MNIST reference, a dataset exporter, and CUDA kernel implementations that can be studied and extended into a small MLP training project.

## What is here

- <code>python/torch_reference.py</code> — a complete PyTorch MLP reference with configurable training and test subsets.
- <code>downloader.py</code> — downloads MNIST through torchvision and exports normalized images and labels as binary files in <code>mnist_data/</code>.
- <code>cuda/</code> — baseline and optimized CUDA implementations, plus comparison programs.
- <code>assets/</code> — project diagrams.

The CUDA files are learning implementations rather than a packaged application. Use the Python model as a reference while following the CUDA code and the matrix multiplication, streams, and library lessons elsewhere in the course.

## Environment

Install CUDA-enabled PyTorch and torchvision for your operating system using the [official PyTorch selector](https://pytorch.org/get-started/locally/). Confirm that PyTorch can see the target GPU before starting a CUDA run. If you only want to study the PyTorch reference, it can also run on CPU.

The included [requirements file](requirements.txt) lists the small non-PyTorch dependency set. PyTorch and torchvision are installed separately so their build can be selected to match the machine.

## Train the PyTorch reference

From the repository root:

```sh
python -m pip install -r "10 Final Project/requirements.txt"
python "10 Final Project/python/torch_reference.py" --epochs 3 --train-limit 10000
```

The dataset downloads into <code>10 Final Project/data</code> by default. Change its location with <code>--data-dir</code>. The script uses a random, repeatable subset when a limit is supplied.

For a full training set and test set:

```sh
python "10 Final Project/python/torch_reference.py" --train-limit 60000 --test-limit 10000
```

To export the raw binary files used by some CUDA examples:

```sh
python "10 Final Project/downloader.py"
```

## Topics to follow

- Row-major storage and cuBLAS layouts: [Faster matrix multiplication](<../07 Faster Matmul/README.md>)
- Asynchronous execution and event dependencies: [CUDA streams](<../05 Writing your First Kernels/05 Streams/README.md>)
- Kernel correctness and profiling: [Profiling](<../05 Writing your First Kernels/03 Profiling/README.md>)
- CUDA library baselines: [cuBLAS](<../06 CUDA APIs/01 CUBLAS/README.md>)
