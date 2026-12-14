# Synet

Synet is a C++17 framework for neural network inference on CPU. It loads models trained in other frameworks, converts them to its own graph, and runs that graph through the [Simd](https://github.com/ermig1979/Simd) library.

The runtime is built for fast single-thread CPU inference. It has two required dependencies:

* [Cpl](https://github.com/ermig1979/Cpl) supplies parameters, logging, and file utilities.
* [Simd Library](https://github.com/ermig1979/Simd) supplies the CPU kernels.

The C API is [`src/Synet/Synet.h`](src/Synet/Synet.h). The release number is [`prj/txt/UserVersion.txt`](prj/txt/UserVersion.txt). Synet is released under the [MIT license](LICENSE).

## Requirements

* A C++17 compiler. The CI build uses g++ 13.
* CMake 3.28 or newer.
* Python 3, for `check.sh`, `perf.sh`, and the other scripts in `py/Scripts`.
* Conan 2.x, when the OpenVINO and ONNX Runtime tests are built from Conan packages.

## Getting the sources

```bash
git clone https://github.com/ermig1979/Synet.git
cd Synet
git submodule update --init 3rd/Simd 3rd/Cpl
```

`3rd/openvino` and `3rd/onnxruntime` are private forks. Initialize them only when you have access. The public ways to build the conversion tests are the prebuilt binaries in `3rd/bin` and the Conan flow below.

## Building on Linux

`./build.sh` configures a Release build in `build/` and compiles it. The first argument selects which tests to build. With no argument the script builds every test (`SYNET_TEST=all`).

| Argument | What is built |
| --- | --- |
| `all` (default), `a` | Every test application |
| `none`, `n` | The Synet library only |
| `inference_engine`, `i` | `test_inference_engine` |
| `onnx`, `o` | `test_onnx` |
| `optimizer`, `op` | `test_optimizer` |
| `low_precision`, `lp`, `l` | `test_low_precision` |
| `multi_threads`, `m` | `test_multi_threads` |
| `video`, `v` | `test_video` |
| `use_samples`, `u` | `use_face_detection` |

`all`, `inference_engine`, and `onnx` need OpenVINO, ONNX Runtime, or both. A checkout that has only `3rd/Simd` and `3rd/Cpl` can build the CPU targets:

```bash
./build.sh op
./build.sh lp
./build.sh m
./build.sh u
```

The script builds a shared library (`SYNET_SHARED=ON`) and turns performance statistics on. Put the build directory on `LD_LIBRARY_PATH` before running a binary:

```bash
export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"
```

`./build.sh` enables AVX-512, AVX-512VNNI, and AMX-BF16. That binary faults on a CPU without those extensions. The CMake command in the next section turns the three extensions off, which is what CI does on a generic host.

### OpenVINO and ONNX Runtime from prebuilt binaries

[`3rd/bin`](https://github.com/ermig1979/SynetBin) holds prebuilt OpenVINO and ONNX Runtime libraries. `./build.sh` builds those libraries from the private submodules. To link the prebuilt copies, call CMake with `-DSYNET_USE_BIN=ON`:

```bash
git submodule update --init 3rd/Cpl 3rd/Simd 3rd/bin
cmake ./prj/cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DSYNET_TEST=all -DSYNET_SIMD=1 -DSYNET_SHARED=1 -DSYNET_PERF=1 \
    -DSYNET_USE_BIN=ON -DSYNET_OPENCV=OFF \
    -DSIMD_AVX512=0 -DSIMD_AVX512VNNI=0 -DSIMD_AMXBF16=0
cmake --build build -j"$(nproc)"
```

`test_video` needs OpenCV. Add `-DSYNET_OPENCV=ON` when OpenCV is installed. With OpenCV left off, the binary builds and then exits with the message `OpenCV is not enable!`.

`CMAKE_BUILD_TYPE` also accepts `Debug` and `RelWithDebInfo`.

## Building the dependency tests with Conan

Conan 2.x can supply OpenVINO, ONNX Runtime, Simd, Cpl, and OpenCV for the video test. Install Conan (`pip3 install conan`) and configure a profile plus the remotes that host the recipes. Conan downloads binaries it already has and builds the rest.

[`prj/conan/install.sh`](prj/conan/install.sh) runs `conan install`. When the Simd or Cpl recipe is missing from the remotes, the script exports the recipe from the submodule and retries, so initialize `3rd/Simd` and `3rd/Cpl` first.

When the recipes are hosted in Nexus, add that remote before the install. Replace the example URL:

```bash
conan remote add nexus https://nexus.example.com/repository/conan-local
```

`test=all` includes `test_video`, and that binary requires OpenCV, so turn the OpenCV option on:

```bash
bash prj/conan/install.sh --output-folder=build-conan \
    -s build_type=Release \
    -o 'synet/*:test=all' \
    -o 'synet/*:opencv=True' \
    -c 'tools.cmake.cmaketoolchain:generator=Unix Makefiles'
```

The optimizer, low-precision, multi-thread, and sample targets build without OpenCV:

```bash
bash prj/conan/install.sh --output-folder=build-conan \
    -s build_type=Release \
    -o 'synet/*:test=optimizer' \
    -c 'tools.cmake.cmaketoolchain:generator=Unix Makefiles'
```

`synet/*:test` accepts `none`, `inference_engine`, `onnx`, `optimizer`, `low_precision`, `multi_threads`, `video`, `use_samples`, and `all`. `video` requires `synet/*:opencv=True`, the same as `all`.

Configure and build with the toolchain Conan wrote. That toolchain already selects the dependencies and the test set:

```bash
cmake -S prj/cmake -B build-conan/build/Release -G "Unix Makefiles" \
    -DCMAKE_TOOLCHAIN_FILE="$PWD/build-conan/build/Release/generators/conan_toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build-conan/build/Release -j"$(nproc)"
```

## Test applications

Binaries are written to the CMake build directory (`build/` after `./build.sh`).

| Binary | Role |
| --- | --- |
| `test_inference_engine` | Converts an OpenVINO IR model to Synet and compares accuracy and performance with OpenVINO. |
| `test_onnx` | Converts an ONNX model to Synet and compares accuracy and performance with ONNX Runtime. |
| `test_optimizer` | Optimizes a Synet graph and compares it with the unoptimized graph. |
| `test_low_precision` | Converts an FP32 Synet model to BF16 or INT8 and compares the results. |
| `test_multi_threads` | Checks multi-thread inference. |
| `test_video` | Runs a detector on a video. Requires OpenCV. |
| `use_face_detection` | Sample that draws detected faces onto an image. |

The models used by the scripts are listed in [`data/README.md`](data/README.md) and [`data/tests.txt`](data/tests.txt). Each model lives under `data/<framework>/<name>/`.

### OpenVINO

```bash
./build/test_inference_engine -m=convert \
    -fm=ie_model.xml -fw=ie_weights.bin \
    -sm=synet_model.xml -sw=synet_weights.bin
```

`-m=convert` writes the Synet model. `-m=compare` runs OpenVINO and Synet on the same images and checks the outputs. `-m=txt2bin` converts a text weight file to binary. Earlier Inference Engine IR versions are supported on the [`legacy_2020`](https://github.com/ermig1979/Synet/tree/legacy_2020) branch.

### ONNX

```bash
./build/test_onnx -m=convert \
    -fw=onnx_model.onnx \
    -sm=synet_model.xml -sw=synet_weights.bin
```

`-m=convert` writes the Synet model. `-m=compare` runs ONNX Runtime and Synet on the same images.

### Optimizer, low precision, and video

`test_optimizer` and `test_low_precision` use the same `-m=convert` and `-m=compare` modes. `-fm` and `-fw` are the source Synet model, and `-sm` and `-sw` are the result. `test_low_precision` enables BF16 with `-bf=1` and INT8 with `-dq=1`.

`test_video` reads a video from `-s`. `-o` is the optional output video, `-m` and `-w` are the Synet model and weights, and `-p` is the parameter file. Build it with `-DSYNET_OPENCV=ON`.

### Scripts

Run these from the repository root, with `LD_LIBRARY_PATH` set as above.

| Script | Purpose |
| --- | --- |
| `test.sh` | Manual accuracy run. Uncomment the case you want. One ONNX case is enabled in the file. |
| `test_lp.sh` | Low-precision accuracy (BF16, INT8, and BF16 together with INT8). |
| `test_mt.sh` | Multi-thread accuracy. |
| `check.sh` | Runs `py/Scripts/Check.py` over `data/tests.txt`. This is the CI check. |
| `check_mt.sh` | Multi-thread check through `py/Scripts/CheckMt.py`. |
| `perf.sh` | FP32 performance through `py/Scripts/Perf.py`. |
| `perf_lp.sh` | Low-precision performance through `py/Scripts/PerfLp.py`. |

`check.sh` needs `test_inference_engine`, `test_onnx`, and the model files named in `data/tests.txt`.

## Face detection sample

`use_face_detection` loads `face_detector.xml`, `face_detector.bin`, and `faces.jpg` from the working directory, runs the detector, and writes `annotated_faces.jpg`. The CMake build copies those three files from `data/use_samples/face_detection/` into the build directory.

```bash
./build.sh u
cd build
export LD_LIBRARY_PATH="$PWD:$LD_LIBRARY_PATH"
./use_face_detection
```

## Python wrapper

`SYNET_PYTHON` defaults to ON. The build copies `py/SynetPy/*.py` into the build directory. [`py/SynetPy/Synet.py`](py/SynetPy/Synet.py) loads `libSynet.so` (or `Synet.dll` on Windows) from that directory with ctypes and wraps the C API, so the library has to be built shared. `./build.sh` sets `SYNET_SHARED=ON`.

## Windows

The Visual Studio 2022 solution is [`prj/vs2022/Synet.sln`](prj/vs2022/Synet.sln).

## Layout

| Path | Contents |
| --- | --- |
| `src/Synet` | Inference runtime and the C API. |
| `src/Cvt` | OpenVINO and ONNX converters, and the graph optimizer. |
| `src/Test` | Test applications. |
| `src/Use` | Samples. |
| `py/SynetPy` | Python wrapper. |
| `py/Scripts` | Correctness and performance scripts. |
| `data` | Models, images, and the test list. |
| `prj/cmake` | CMake build. |
| `prj/vs2022` | Visual Studio 2022 solution. |
| `prj/conan` | Conan 2 recipe and `install.sh`. |
| `3rd/Simd`, `3rd/Cpl` | Required submodules. |
