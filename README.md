[![CircleCI](https://circleci.com/gh/LeelaChessZero/lc0.svg?style=shield)](https://circleci.com/gh/LeelaChessZero/lc0)
[![AppVeyor](https://ci.appveyor.com/api/projects/status/3245b83otdee7oj7?svg=true)](https://ci.appveyor.com/project/leelachesszero/lc0)

# mobLa

mobLa is Lc0 which can also play for reset mobility, like [mobFish](https://github.com/windfishballad/mobFish) for Stockfish. The program is called `mobLa`; everything else keeps the names of Lc0.

Lc0 is a UCI-compliant chess engine designed to play chess via neural network, specifically those of the [LeelaChessZero project](https://lczero.org).

## Reset mobility

This fork can play for [reset mobility](https://wiki.chessdom.org/R-Mobility):
if there is no mate, leave the opponent with as few legal moves as possible. All
the search algorithms support it.

### How to ask for it

**Say it twice: in `ucinewgame` for the game, and in each `go` command.** Without
`rmob` or `komi`, the engine plays normal chess, and all the draws are worth 0:

| New game | Each move | The engine plays for |
| --- | --- | --- |
| `ucinewgame` | `go nodes 10000` | normal chess |
| `ucinewgame rmob` | `go nodes 10000 rmob` | the best reset mobility, whatever it is |
| `ucinewgame komi 3.75` | `go nodes 10000 komi 3.75` | the komi, see below. `rmob` is not needed |

- **`ucinewgame` prepares the engine for this game:** it clears the tree and the
  cache of the networks, and loads the networks and the tablebases. Send `isready`
  after it and wait for `readyok`, so that this doesn't take time from the clock.
- **`go` has the last word.** If it is for another game than `ucinewgame`, the
  engine changes to it, but the clearing is then done on the clock. So GUIs which
  only send a plain `ucinewgame` still work.

For instance, to analyse an endgame for reset mobility:

```
setoption name RmobPath value /tb/rmob:/tb/dto:/tb/xtra
ucinewgame rmob
position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1
go infinite rmob
```

- **Setting `RmobPath` is not enough:** it only loads the tablebases. With a plain
  `go` they are not used.
- In `go`, `rmob` and `komi` work with all the other parameters, in any order.
  They count for this `go` only: send them each time.
- Send the game with `position ... moves ...`, as usual: the engine finds from the
  moves which reset mobility was already obtained.
- **From a GUI:** [this version of Cute
  Chess](https://github.com/windfishballad/tceccutechess) adds them by itself in its
  reset mobility games. Other GUIs send a plain `ucinewgame` and `go`, so they get
  normal chess.

### Options

The tablebases made by [rmobTB](https://github.com/windfishballad/rmobTB) are not
required, but the engine plays reset mobility much better with them.

| UCI option | Default | Description |
| --- | --- | --- |
| `RmobPath` | | Folders of the `.rmob`, `.dto` and `.xtra` files, separated by `:` |
| `RmobProbeLimit` | 6 | Largest number of pieces to probe, 0 to play without the tablebases |

- A result of G has a Q of 2^(-2G): 1 for a mate, 0.5 for a stalemate, 0.25 for
  G1, and so on. The rest is the draw probability.
- If the tables have the position to play, the best move is given at once, by
  score and then by distance. Hits are reported in `rmobtbhits`.
- In the search, a hit in these tables is terminal, with the value of its score.
- A hit in the Syzygy tables is terminal only for a win or a loss. A draw is
  searched further, with its value limited to a stalemate for both sides. A
  cursed win is only limited for the losing side, as the winning side may still
  win: there is no 50-move rule with as few pieces as in the reset mobility
  tables.
- Repetitions and the 50-move rule are worth the accrual: the best reset
  mobility since the last capture or pawn move. The search tracks it up to G5.5,
  and `dag-preview` only shares positions with the same accrual.
- With a komi, `ucinewgame komi 3.75` and `go nodes 10000 komi 3.75`, White has to
  get a better reset mobility than G3.75, otherwise Black wins. With exactly the
  komi it is a draw.
  If it is negative, Black has to get better. It is a multiple of 0.25 below 64.
  `komi 0` is the same as `rmob`.
- Self-play has no `go` command: it follows these rules with `--rmob-paths`, and its training data has the
  accruals and the scores. The other training tools use the normal rules.
  After each random blunder (`--rmob-blunder-threshold`, a loss of 0.1 of Q by
  default) another game goes on with the best move (`--rmob-forks`, no limit by
  default). It is written as `game_N_forkK.gz`, and its score replaces the one of
  the game for the positions until the blunder.
- liblzma is needed to build, and Windows is not supported.

### With BT6

This branch has the `lc0ex-cuda` backend, which BT6 needs. The network knows
normal chess only: reset mobility comes from the search and the tables. To build
only this backend, with the headers of CUDA 12.8 or later:

```shell
meson setup build/release --buildtype=release -Dplain_cuda=false -Dcudnn=false \
  -Dopencl=false -Dblas=false -Donnx=false -Dcudnn_include=/path/to/cuda/include \
  -Ddefault_search=dag-preview
ninja -C build/release mobLa
```

Options for one RTX 50 card, for instance in a `lc0.config` file next to `mobLa`:

```
weights=bt6_6000000_swa_blend_int8_carrier.pb.gz
backend=lc0ex-cuda
backend-opts=lc0ex=bt6_int8_sm120_cuda13.1.lc0ex,concurrency=2,graph=dag
threads=3
minibatch-size=128
no-use-uncertainty-weighting
cpuct=2.15
cpuct-base=45569
cpuct-factor=3.973
policy-softmax-temp=1.4715
fpu-value=0.7293
hash=2000
rmob-paths=/path/to/rmob
syzygy-paths=/path/to/syzygy
```

### With a second network for reset mobility

A second network, trained for reset mobility, can play together with the main
one. The main network can then be replaced by a better one without training
anything: only the weights of the blend have to be tuned again.

| UCI option | Default | Description |
| --- | --- | --- |
| `RmobWeightsFile` | | The second network. Empty: only the main one plays |
| `RmobBackend` | | Its backend, by default the main one |
| `RmobBackendOptions` | | The options of its backend |
| `RmobPolicyWeight` | 0.25 | a, its share of the policy |
| `RmobPolicyTemperature` | 1.359 | Its policy temperature |
| `RmobValueWeight` | 0.25 | b, its share of the value |
| `RmobDrawWeight` | 1 | c, what the games without a mate count for |

- The policy is `(1 - a) P_main + a P_rmob`.
- The value is `(1 - b) (W - L + c D g) + b Q_rmob`, with W, D and L of the main
  network. g is what the second network expects from the games without a mate.
- This g needs a network with a score head: 25 categorical outputs on the winner
  head, the probabilities of the mates, the stalemates, G1 to G5.5 for each side,
  and one for all the rest. Without it c has no effect.
- `WDLCalibrationElo` and the other WDL options sharpen the WDL of normal chess,
  and so change D. Here they are applied to each network before g counts, and the
  contempt is not used. After a change the weights have to be tuned again.
- These weights are not tuned yet. They can be changed between two searches.
- The second network is only used with `rmob` or `komi` in the `go` command.
  Normal chess is for the main one alone.
- With a komi, D is split with the probabilities of the scores of the second
  network: Q = W - L + D (P(better) - P(worse)) for the main network, where
  better, equal and worse are compared to the komi. Q_rmob gets the same from its
  own scores, and c is not used. From a komi of G6 the scores are too coarse for
  that. The policies, and networks without a score head, don't know the komi.
- With `lc0ex-cuda`, compile the second network for the batch sizes of the main
  one: it always gets the same positions.

## Downloading source

Lc0 can be acquired either via a git clone or an archive download from GitHub.

For essentially all purposes, including selfplay game generation and match play, we highly recommend using the latest `release/version` branch (for example `release/0.32`), which is equivalent to using the latest version tag.

Versioning follows the Semantic Versioning guidelines, with major, minor and patch sections. The training server enforces game quality using the versions output by the client and engine.

Download using git:

```shell
git clone -b release/0.32 https://github.com/LeelaChessZero/lc0.git
```

If you have cloned already an old version, fetch, view and checkout a new branch:
```shell
git fetch --all
git branch --all
git checkout -t remotes/origin/release/0.32
```

If you prefer to download an archive:
 * Download the [.zip](https://api.github.com/repos/LeelaChessZero/lc0/zipball/release/0.32) file ([.tar.gz](https://api.github.com/repos/LeelaChessZero/lc0/tarball/release/0.32) archive is also available)
 * Extract

Having successfully acquired Lc0 via either of these methods, proceed to the build section below and follow the instructions for your OS.


## Building and running Lc0

Building should be easier now than it was in the past. Please report any problems you have.

Building lc0 requires the Meson build system and at least one backend library for evaluating the neural network, as well as a few libraries. If your system already has these libraries installed, they will be used; otherwise Meson will generate its own copy (a "subproject"), which in turn requires that git is installed (yes, separately from cloning the actual lc0 repository). Meson also requires python and Ninja.

Backend support includes (in theory) any CBLAS-compatible library for CPU usage, but OpenBLAS or Intel's DNNL are the main ones. For GPUs, the following are supported: CUDA (with optional cuDNN), HIP/ROCm for AMD GPUs, various flavors of onnxruntime, and Apple's Metal Performance Shaders. There is also experimental SYCL support for AMD and Intel GPUs.

Finally, lc0 requires a compiler supporting C++20. Minimal versions tested are g++ v10.0, clang v12.0 and Visual Studio 2019 version 16.11.

Given those basics, the OS and backend specific instructions are below.

### Linux

#### Generic

1. Install backend (also read the detailed instructions in later sections):
    - If you want to use NVidia graphics cards Install [CUDA](https://developer.nvidia.com/cuda-zone) (and optionally [cuDNN](https://developer.nvidia.com/cudnn)).
    - If you want to use AMD graphics cards install [ROCm](https://rocm.docs.amd.com/) and build with the HIP backend.
    - If you want to use Intel graphics cards you can try SYCL.
    - if you want BLAS install either OpenBLAS or DNNL.
2. Install ninja build (`ninja-build`), meson, and (optionally) gtest (`libgtest-dev`).
3. Go to `lc0/`
4. Run `./build.sh`
5. `mobLa` will be in `lc0/build/release/` directory
6. Download a [neural network](https://lczero.org/play/networks/bestnets/) in the same directory as the binary (no need to unpack it).

If you want to build with a different compiler, pass the `CC` and `CXX` environment variables:
```shell
CC=clang CXX=clang++ ./build.sh
```

#### Ubuntu 20.04

For Ubuntu 20.04 you need meson, ninja and gcc-10 before performing the steps above. The following should work:
```shell
apt-get update
apt-get -y install git python3-pip gcc-10 g++-10 zlib1g zlib1g-dev
pip3 install meson
pip3 install ninja
CC=gcc-10 CXX=g++-10 INSTALL_PREFIX=~/.local ./build.sh
```

Make sure that `~/.local/bin` is in your `PATH` environment variable. You can now type `mobLa --help` and start.

### Windows

Here are the brief instructions for CUDA/cuDNN, for details and other options see `windows-build.md` and the instructions in the following sections.

1. Install Microsoft Visual Studio (2019 version 16.11 or later)
2. Install [CUDA](https://developer.nvidia.com/cuda-zone)
3. (Optionally install [cuDNN](https://developer.nvidia.com/cudnn)).
4. Install Python3 if you didn't install it with Visual Studio.
5. Install Meson: `pip3 install --upgrade meson`
6. If `CUDA_PATH` is not set (run the `set` command to see the full list of variables), edit `build.cmd` and set the `CUDA_PATH` with your CUDA directory
* If you also want cuDNN, set `CUDNN_PATH` with your cuDNN directory (not needed if it is the same with `CUDA_PATH`).

7. Run `build.cmd`. It will ask permission to delete the build directory, then generate MSVS project and pause.

Then either:

8. Hit `Enter` to build it.
9. Resulting binary will be `build/mobLa.exe`

Or.

8. Open generated solution `build/lc0.sln` in Visual Studio and build it yourself.

### Mac

You will need xcode and python3 installed. Then you need to install some required packages through Terminal:

1. Install meson: `pip3 install meson`
2. Install ninja: `pip3 install ninja`

Now download the lc0 source, if you haven't already done so, following the instructions earlier in the page.

3. Go to the lc0 directory.
4. Run `./build.sh -Dgtest=false`

The compiled Lc0 will be in `build/release` 

Starting with v0.32.0, we are also offering a pre-compiled version that can be downloaded from the [release page](https://github.com/LeelaChessZero/lc0/releases).

### CUDA

CUDA can be downloaded and installed following the instructions in from <https://developer.nvidia.com/cuda-downloads>. The build in most cases will pick it up with no further action. However if the cuda compiler (`nvcc`) is not found you can call the build like this: `PATH=/usr/local/cuda/bin:$PATH ./build.sh`, replacing the path with the correct one for `nvcc`.

*Note* that CUDA uses the system compiler and stops if it doesn't recognize the version, even if newer. This is more of an issue with new Linux versions, but you can get around with the `nvcc_ccbin` build option to specify a different compiler just for cuda. As an example, adding `-Dnvcc_ccbin=g++-11` to the build command line will use g++-11 with cuda instead of the system compiler.

### ONNX

Lc0 offers several ONNX based backends, namely onnx-cpu, onnx-cuda, onnx-trt, onnx-rocm and on Windows onnx-dml, utilizing the execution providers offered by onnxruntime.

Some Linux systems are starting to offer onnxruntime packages, so after installing this there is a good chance the Lc0 build will pick it up with no further action required. Otherwise you can set the `onnx_libdir` and `onnx_include` build options to point to the onnxruntime libraries and include directories respectively. The same options are used if you unpack a package downloaded from <https://github.com/microsoft/onnxruntime/releases>.

For Windows, we offer pre-compiled packages for onnx-dml and onnx-trt, see the included README for installation instructions.

### SYCL

*Note* that SYCL support is new in v0.32.0 and as such is still considered experimental.

You will need the Intel "oneAPI DPC++/C++ Compiler", "DPC++ Compatibility Tool" and (for an Intel GPU) "oneAPI Math Kernel Library (oneMKL)" or (for an AMD GPU) hipBLAS.

The Intel tools can be found in either the "oneAPI Base Toolkit" or "C++ Essentials" packages that can be downloaded from
<https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html>, while hipBLAS can be downloaded from
<https://rocm.docs.amd.com/projects/hipBLAS/en/latest/>

The compiler for C code is icx and for C++ code is icx on Windows but icpx on Linux.

To build Lc0 with SYCL you need to set the `sycl` build option using `-Dsycl=l0` (that is el zero) for an Intel GPU or `-Dsycl=amd` for (you guessed it) an AMD GPU.

You may also have to set the `dpct_include` option to point to the DPC++ Compatibility Tool includes, the `onemkl_include` similarly for the oneMKL includes, or `hip_libdirs` and `hip_include` to the AMD HIP libraries and includes respectively.

On Linux, a typical session would go like this:
```shell
. /opt/intel/oneapi/setvars.sh --include-intel-llvm
CC=icx CXX=icpx AR=llvm-ar ./build.sh release -Dgtest=false -Dsycl=l0
```
The first line is to initialize the build environment and is only needed once per session, while the build line may need modification as described above.

On windows you will have to build using `ninja`, this is provided by Visual Studio if you install the CMake component. We provide a `build-sycl.cmd` script that should build just fine for an Intel GPU. This script has not yet been tested with and AMD GPU, some editing will be required.

You can also install the [oneAPI DPC++/C++ Compiler Runtime](https://www.intel.com/content/www/us/en/developer/articles/tool/compilers-redistributable-libraries-by-version.html) so you can run Lc0 without needing to initialize the build environment every time.

On Windows with an Intel GPU, the first evaluation after the GPU has idled following a long search can fail with a device-lost error that ends the engine (`level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)`, see [intel/llvm#23209](https://github.com/intel/llvm/issues/23209); seen on an Iris Xe). The Level Zero v2 adapter of the SYCL runtime does not fail this way. It is selected by the environment variable `SYCL_UR_USE_LEVEL_ZERO_V2=1`, which the runtime reads when Lc0 starts, so it cannot be an Lc0 option. Before starting Lc0, run `setx SYCL_UR_USE_LEVEL_ZERO_V2 1` once to set the variable for your user account, and from then on Lc0 uses the v2 adapter when you start it as usual. A chess GUI that is already open has to be restarted to pick the variable up. To go back to the default adapter, run `setx SYCL_UR_USE_LEVEL_ZERO_V2 0`. The v2 adapter is slower at small batch sizes (about 25% at a batch size of 32 and 8% at 64 on the Iris Xe) and about the same from 128 up.

### HIP (ROCm)

The `hip`, `hip-fp16` and `hip-auto` backends run lc0's own CUDA NN-backend kernels (the cuBLAS + custom-kernel path) on AMD GPUs by compiling them with `hipcc`, so AMD users get a first-class ROCm path without the SYCL/DPC++ toolchain. This is distinct from the SYCL backend above (a different toolchain) and from `onnx-rocm` (which runs the network inside onnxruntime rather than lc0's own kernels). cuDNN/MIOpen and the optional CUTLASS fused-MHA are not used; the cuBLAS attention fallback runs in their place.

You will need a [ROCm](https://rocm.docs.amd.com/) installation providing `hipcc` and hipBLAS. Enable the backend with `-Dhip=true`. The target GPU architecture is taken from `-Damd_gfx` (e.g. `-Damd_gfx=gfx90a`); if it is omitted, the first architecture reported by `rocm_agent_enumerator` is used, which needs meson 1.2.0 or newer. There is no default architecture: when nothing can be detected the build stops and asks for an explicit `-Damd_gfx`, rather than guessing an architecture the machine may not have. Use `hip_libdirs` and `hip_include` if the ROCm libraries and headers are not in the default search path. lc0's HIP build links the kernels objects (built by `hipcc`) into a non-LTO host build, so pass `-Db_lto=false`.

A typical session on Linux:
```shell
meson setup build-hip -Dhip=true -Damd_gfx=gfx90a \
  -Dplain_cuda=false -Dcudnn=false -Dcutlass=false -Dnvcc=false \
  -Dgtest=true -Dblas=true -Db_lto=false \
  -Dhip_libdirs=/opt/rocm/lib -Dhip_include=/opt/rocm/include
ninja -C build-hip
```
Then select the backend at runtime with `--backend=hip` (or `hip-fp16` for the half-precision path). The HIP backends have been validated on Linux with ROCm on gfx90a (CDNA2) and gfx1100 (RDNA3).

### BLAS

Lc0 can also run (a bit slow) on CPU, using matrix multiplication functions from a BLAS library. By default OpenBLAS is used if available as it seems to offer good performance on a wide range of processors. If your system doesn't offer an OpenBLAS package (e.g. `libopenblas-dev`), or you have a recent processor you can get DNNL from [here](<https://github.com/uxlfoundation/oneDNN/releases/v2.2>). To use DNNL you have to pass `-Ddnnl=true` to the build and specify the directory where it was installed using the `-Ddnnl_dir=` option. For macs, the Accelerate library will be used.

If the "Intel Implicit SPMD Program Compiler" (`ispc`) is [installed](<https://ispc.github.io/downloads.html>), some performance critical functions will use vectorized code for faster execution. 

*Note* that Lc0 is not able to control the number of threads with all BLAS libraries. Some libraries try to exploit cores aggressively, in which case it may be best to leave the threads set to the default (i.e. automatic) setting.

## Getting help

If there is an issue or the above instructions were not clear, you can always ask for help. The fastest way is to ask in the help channel of our [discord chat](http://lc0.org/chat), but you can also open a [github issue](https://github.com/LeelaChessZero/lc0/issues) (after checking the issue hasn't already been reported).

## Python bindings

Python bindings can be built and installed as follows.

```shell
pip install --user git+https://github.com/LeelaChessZero/lc0.git
```

This will build the package `lczero-bindings` and install it to your Python user install directory.
All the `lc0` functionality related to position evaluation is now available in the module `lczero.backends`.
An example interactive session can be found [here](https://github.com/LeelaChessZero/lc0/pull/1261#issuecomment-622951248).

## License

Leela Chess is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Leela Chess is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

### Additional permission under GNU GPL version 3 section 7

_The source files of Lc0 with the exception of the BLAS, OpenCL and SYCL
backends (all files in the `blas`, `opencl` and `sycl` sub-directories) have
the following additional permission, as allowed under GNU GPL version 3
section 7:_

If you modify this Program, or any covered work, by linking or
combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
modified version of those libraries), containing parts covered by the
terms of the respective license agreement, the licensors of this
Program grant you additional permission to convey the resulting work.

