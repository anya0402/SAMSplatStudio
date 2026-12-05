# Train a Gaussian splat from a video or photos

Run the notebook in this folder to train a Gaussian splat file from a video or photos.

It has its own conda environment (`samsplat-train`) because its package versions do not match the app's.

## Requirements

- An NVIDIA GPU with a recent driver. Tested on an RTX 5060 (8 GB) with CUDA 12.8.
- The CUDA toolkit with `nvcc` on your PATH (12.8 to match the PyTorch build in `environment.yml`).
- Windows: Visual Studio 2022 (Community or Build Tools) with the "Desktop development with C++" workload. gsplat compiles CUDA code the first time it runs, and that needs the C++ compiler.
- COLMAP (see below).
- conda or miniconda.

## 1. Create the environment

```
conda env create -f training/environment.yml
conda activate samsplat-train
```

## 2. Install COLMAP

COLMAP is not installed by conda, and it's not a submodule in this repo. Instead, download a prebuilt release of COLMAP using the following steps:

1. Go to https://github.com/colmap/colmap/releases and open the release listed under **Tested COLMAP version** below.
2. Download `colmap-x64-windows-cuda.zip` (use the `nocuda` zip only if you have no NVIDIA GPU; feature extraction and matching will be much slower).
3. Unzip it so the folder containing `colmap.exe` / `colmap.bat` ends up at `training/third_party/colmap/`. For example `training/third_party/colmap/colmap.bat`. A subfolder inside it also works, as the notebook searches there.
4. Check it runs: `training\third_party\colmap\colmap.bat -h` should print a banner with the version.

## 3. Run the notebook

```
conda activate samsplat-train
cd training
jupyter lab
```

Open `train_splat.ipynb`, edit the settings cell at the top, and run the cells top to bottom.


## 4. Use the result

The splat is written to `training/exports/<NAME>/splat.ply`. Load it in the SAMSplat Studio app (see the main README). The app's up-axis setting is `+Z` for splats trained this way.

