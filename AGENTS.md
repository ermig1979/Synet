# AGENTS.md

Guidance for AI agents working in this repository. The rules below are taken from the tree on `dev` and from the 306 non-merge commits between 2026-06-16 and 2026-12-11.

## What this repo is

Synet is a C++17 CPU inference framework. It converts models from ONNX and OpenVINO, fuses the graph, and runs it through the [Simd](https://github.com/ermig1979/Simd) library. [Cpl](https://github.com/ermig1979/Cpl) supplies parameters, logging, and file utilities.

There is no web app and no long-running server. The quality gate is a CMake build plus `check.sh` (CI) or the narrower script that covers the layer you changed.

Hot areas in that half year, by files touched:

- `src/Synet/Layers` — inference layers, especially math, convolution, and `Quantized/`
- `src/Cvt/OnnxRuntime` — one `Convert<Op>Node.cpp` per ONNX operator
- `src/Cvt/Optimizer` — one fusion pass per file, called from `Optimizer::OptimizeLayers`
- `src/Cvt/Int8` and `src/Cvt/Bf16` — quantizer and BF16 setter, run by the optimizer
- `prj/vs2022` — Visual Studio projects list every `.cpp` by hand
- `3rd/Simd` — the submodule that owns the kernels

## Direction of the recent code

Follow the replacements already in the tree. Extend the current type; leave the removed type deleted.

| Former code | Current code |
| --- | --- |
| `BiasLayer` | `ScaleLayer`. `LayerTypeBias` in `src/Synet/Fabric.cpp` constructs `ScaleLayer` with norm disabled and bias enabled. |
| `LayerTypeEltwise` sum | `AddLayer` |
| `LayerTypeEltwise` product of two inputs | `MulLayer` |
| `SimdSynetAddBias`, `SimdSynetScaleLayerForward`, `SynetScale16b`, `CpuAddBias` | `Simd::SynetFloatScale` |
| Float add and float mul kernels | `Simd::SynetFloatBinaryOperation` |
| `Convolution8iLayer`, `InnerProduct8iLayer`, `MergedConvolution8iLayer` | `QuantizedConvolutionLayer`, `QuantizedInnerProductLayer`, `QuantizedMergedConvolutionLayer`, and `DynamicQuantizedInnerProductLayer` |
| UINT8 paths on Add, Scale, and SqueezeExcitation | INT8 quantized layers and `TensorType8u` buffers |
| `QuantizationMethod`, `Synet::Stat`, `src/Synet/Utils/Statistics.h`, `src/Synet/Quantization/Convert.h` | `src/Cvt/Int8/Int8Quantizer.h` |
| `TestBf16`, `TestInt8`, `TestPrecision`, `TestQuantization`, `TestStability`, `TestPerformanceDifference` | `TestLowPrecision`, `test_lp.sh`, `perf_lp.sh`, `py/Scripts/PerfLp.py` |
| `test_bf16.sh`, `perf_bf16.sh`, `prec.sh`, `quant.sh` | `test_lp.sh` and `perf_lp.sh` |
| Scalar FP32 bodies in `Convolution32fLayer`, `Deconvolution32fLayer`, `InnerProduct32fLayer` | The Simd backend. `Reshape` calls `SYNET_ERROR` when Simd is off or the backend cannot be created. The same requirement holds for the `16b` convolution, deconvolution, inner product, and merged convolution layers, and for `RnnGruBdLayer`. |

`LayerTypeBias` stays in `src/Synet/Params.h` so existing models still load. New bias math belongs in `ScaleLayer`.

## Simd is the compute path

- Call Simd from the layer. `Convolution32fLayer`, `Deconvolution32fLayer`, and `InnerProduct32fLayer` already dropped their scalar fallback (December 2026). A new FP32 math path uses the matching `Simd::Synet*` wrapper.
- Keep the integer universal function pointer where Simd has no kernel. `AddLayer` and `MulLayer` do this: `UniversalPtr` for integer tensors, `Simd::SynetFloatBinaryOperation` for float.
- Wrap Simd includes and members in `#if defined(SYNET_SIMD_LIBRARY_ENABLE)`. In `Reshape`, the disabled branch is `SYNET_ERROR("... requires Simd Library!")`. In `Forward`, a layer that cannot run without Simd uses `assert(0)` in the disabled branch, as `ScaleLayer` does.
- When Simd renames a kernel, update every call site in the same change. Recent renames: `SynetScale16b` to `SynetFloatScale`, `SynetDynamicQuantizedInnerProduct` to `SynetDynamicQuantizedInnerProduct32f`, removal of `SimdSynetAddBias` and `SimdSynetScaleLayerForward`.
- `SYNET_SIMD=1` is the default in `build.sh` and in `.github/workflows/test.yml`. A change that builds only with `SYNET_SIMD=0` is incomplete.

## Tensors, format, and numeric type

- `Synet::Tensor` is one type-erased class. Read values with `GetType()`, `Format()`, and `Data<T>()`. The old `Tensor<T>` and `SYNET_TENSOR_API_OLD` are gone.
- Formats are `TensorFormatNchw` and `TensorFormatNhwc`. NHWC is the fast path Simd and the optimizer fusions expect (`isNhwc` is passed into shuffle, normalize, and unpack merges).
- `TensorFormatUnknown` is a legal input. `src/Synet/Utils/ConvParam.h` maps unknown to NCHW before it derives the destination format (fix of 2026-12-10). Do that at the boundary. A later stage can then require a concrete format.
- `InputLayer` accepts a 3D NHWC shape. `NormalizeLayer` has a separate NHWC `channels == 1` path; keep it correct when touching normalize.
- `PadLayer` copies constant zero padding at runtime. Leave dynamic pads as a pad layer.
- `Layer::Reshape` takes `bool init`. Honor `init` when a layer distinguishes the first shape call from a later one.
- Report a user-visible shape or type failure with `SYNET_ERROR` from `src/Synet/Common.h`. It logs and returns 0, so use it only from a function that returns `bool` or a pointer.
- Implement `Flop()` when the op has a meaningful count. `ScaleLayer` uses `batch * channels * spatial * 2`.
- Implement `LowPrecision(TensorType)` for any layer that can run in BF16. With `Options().BFloat16Enable()` and `TensorType16b`, return `LowPrecisionTypeActive` when source and destination buffers differ, and `LowPrecisionTypePassive` when they are the same buffer. Otherwise return `LowPrecisionTypeNone`.

## Low precision

BF16 and INT8 are the active numeric work. FP32 layers stay, and they share the graph with these paths.

- BF16 storage is `TensorType16b`. `Bf16OptSetter` lives in `src/Cvt/Bf16` and runs twice inside `Optimizer::Run`: once before the fusion loop and once after it.
- Static INT8 goes through `Quantized*` layers. `Int8Quantizer` lives in `src/Cvt/Int8` and runs after the fusion loop, then stage 9 runs again. `int8.enable` defaults to false. When it is on, `int8.innerProduct` defaults to true and `int8.convolution` defaults to false, so partial inner-product quantization is the path that runs and quantized convolution stays opt-in.
- Dynamic activation quantization is `DynamicQuantizedInnerProductLayer`: one or two inputs, one output. Input 0 and the output are FP32, BF16 (`TensorType16b`), or FP16 (`TensorType16f`). A constant weight (one input) is FP32, FP16, or INT8. The second input is FP32, BF16, or FP16. Cover the two-input case and weights that are not pre-quantized. BF16+INT8 is a separate test combination in `test_lp.sh`. Simd kernels exist for SSE4.1, AVX2, AVX-512VNNI, and AMX-INT8; add a new kernel in Simd, then call it from the layer.
- A 1x1 convolution may be rewritten to `DynamicQuantizedInnerProduct`. Keep `MergeDynamicQuantizedInnerProduct` and `MergeDynamicQuantizedInnerProductV2` in sync with that rewrite.
- Compare an external quantized model against the reference runtime. A self-converted graph can hide a bad scale.
- `QuantizedSqueezeExcitationLayer` must stay correct for `batch > 1`, including `CompactWeight`.
- Accuracy gates already in the scripts: `test.sh` uses `0.002` for FP32 and `0.05` for BF16. `test_lp.sh` uses `0.0020` for INT8 and for BF16+INT8, and `0.0270` for BF16 alone. The compare log prints the first mismatch and the max mismatch. `exitOnError` (`-ee`) stops the run on a failing comparison.

## Adding or changing a layer

1. Add `src/Synet/Layers/<Group>/<Name>Layer.h` and `.cpp`, next to the layers of the same kind. Start from the copyright banner in `src/Synet/Layer.h` and keep the year range `2018-2026`.
2. Register the class in `src/Synet/Fabric.cpp`: include the header, and return it from the `LayerType` switch. When an older type must keep loading, map that enumerator to the same class (`LayerTypeBias` maps to `ScaleLayer`).
3. Add the enumerator and the param struct in `src/Synet/Params.h` with the `CPL_PARAM_*` macros. Insert `LayerType` enumerators in alphabetical order. Saved models store the type name (`type="Scale"`), so leave existing names unchanged.
4. CMake collects sources with `GLOB_RECURSE` in `prj/cmake/Synet.cmake`, `prj/cmake/CvtCore.cmake`, and `prj/cmake/CvtOnnx.cmake`. Re-run CMake after adding a `.cpp`. An already-generated build does not see the new file on its own.
5. Visual Studio does not glob. Add the file to the `.vcxproj` and the `.vcxproj.filters` that own that directory: `prj/vs2022/Synet.vcxproj` for layers, `CvtCore.vcxproj` for optimizer, BF16, and INT8, `CvtOnnx.vcxproj` for ONNX converters. Filters group converters by the first letter of the operator (`OnnxRuntime\R` for Relu).

## ONNX conversion

Each operator is a free function in its own translation unit.

- File: `src/Cvt/OnnxRuntime/Convert<Op>Node.cpp`, wrapped in `#if defined(SYNET_ONNXRUNTIME_ENABLE)`.
- Declaration: `src/Cvt/OnnxRuntime/Convert.h`.
- Dispatch: `src/Cvt/OnnxRuntime/OnnxRuntime.cpp`, in `op_type` order. A failed conversion returns `ErrorMessage(i, node)`:

```cpp
if (node.op_type() == "Relu" && !ConvertReluNode(node, layer))
    return ErrorMessage(i, node);
```

- Pass `trans` and `TensorFormatMap*` for any op whose layout changes. Pass `original` and `reordered` when the op reads or writes weights.
- Attributes that have already caused conversion bugs and need a test when you touch them: `auto_pad` on Conv, Sub, MatMul and Gemm in the quantized case, `ConstantOfShape` with INT32, Cast, ReduceMean, and NonMaxSuppression.
- QLinear and DynamicQuantizeLinear nodes become `Quantized*` or `DynamicQuantized*` layers, not a float layer plus a later quantize.

## Optimizer passes

`Optimizer::Run` in `src/Cvt/Optimizer/Optimizer.cpp` is a fixed pipeline: BF16 setter, twelve stages (`0` .. `11`) of `OptimizeLayers`, stub removal, a second BF16 pass, unused-const removal, `Int8Quantizer`, stage 9 again, stub removal, then `ReuseLayers` when `reuseLayers` is set (the default).

- Put a new fusion in its own `.cpp` and declare it in `src/Cvt/Optimizer/Common.h`, next to the other `Merge*` declarations.
- Return `false` when the pattern does not match, so the stage can try the next pass. On a match, append the fused `LayerParam`, advance `index` by the number of source layers consumed, and return `true`. `MergeDynamicQuantizedInnerProduct` advances by 5 with bias and by 4 without.
- Call the pass from the stage that already holds the same kind of fusion. Scale and power folding is stage 3. Activation fusions (Hswish, Mish, Gelu, Softmax) are stage 4, and the quantized elementwise merges (add, mul, prelu) are at the end of that stage. `MergeDynamicQuantizedInnerProduct` and `MergeDynamicQuantizedInnerProductV2` are stage 5.
- A pattern that is valid only in NHWC takes the `isNhwc` argument, as `MergeNormalize` does.
- `reuseLayers()` shares buffers across layers. A layer that newly supports sharing has to tolerate an alias between its source and destination (`LowPrecisionTypePassive`).

## Tests and data

- `data/tests.txt` lists `framework group name image batch bf16 int8`. `check.sh` runs `py/Scripts/Check.py` over that list. `check_mt.sh` covers threads.
- `test.sh` is the manual runner: uncomment the case you need. `test_lp.sh` is the low-precision runner. `test_mt.sh` is the multi-thread runner and takes a dynamic-quantization parameter.
- `perf.sh` and `py/Scripts/Perf.py` measure FP32. `perf_lp.sh` and `py/Scripts/PerfLp.py` measure low precision. `Perf.py` accepts `testMode` and INT8 (`-dq`).
- A model lives at `data/<framework>/<name>/` with `param.xml` and either `other.xml` plus `other.bin` (OpenVINO) or `other.onnx`. The test application writes `synet.xml` and `synet.bin`.
- Add a row to `data/tests.txt`, or a case in `test_lp.sh` / `test_mt.sh`, when the new behavior is user-visible. Delete the data, the project, and the script together when a test is retired (see `test_014f`, `test_020f`, and the removed precision projects).
- `SizeParam` is no longer a test input. Shape comes from the image list and the model.
- Thresholds: `test.sh` uses `0.002` (FP32) and `0.05` (BF16). `test_lp.sh` uses `0.0020` (INT8 and BF16+INT8) and `0.0270` (BF16 alone). `test_mt.sh` uses `0.000001`.

Cases that have broken recently, and that a change in the same area should run:

- Unknown tensor format on a convolution input.
- `DynamicQuantizedInnerProduct` with two inputs, and with weights that are not pre-quantized.
- Quantized SqueezeExcitation with `batch > 1`.
- NHWC normalize with one channel.
- ONNX Sub, quantized MatMul/Gemm, and Conv `auto_pad`.

## Submodules, version, and the C API

- CPU work needs `3rd/Simd` and `3rd/Cpl` only: `git submodule update --init 3rd/Simd 3rd/Cpl`.
- `3rd/openvino` and `3rd/onnxruntime` are private SSH forks (`git@github.com:Centimo/...` in `.gitmodules`). Leave them uninitialized unless you have that SSH access. CI and the Conan flow use prebuilt binaries (`SYNET_USE_BIN` or `SYNET_USE_CONAN_PACKAGES`). `.cursor/install.sh` builds only the CPU targets.
- On `dev`, `3rd/Simd` tracks the Simd `dev` branch. A kernel change lands in Simd first; the Synet commit then moves the gitlink (`*update Simd.`).
- On `master`, `.github/workflows/simd-pin-gate.yml` requires `3rd/Simd` to sit on a tag `vX.Y.Z` whose `X.Y.Z` equals `3rd/Simd/prj/txt/UserVersion.txt`. Conan asks for `simd/<that version>`. A pull request into `master` moves the submodule to that tag and the version file together.
- The Synet release number is `prj/txt/UserVersion.txt` (currently `1.0.15`). `prj/sh/GetVersion.sh` writes `src/Synet/Version.h` and `prj/txt/FullVersion.txt` during CMake. Those two files are generated. Leave them untracked.
- `SynetVersion()` in `src/Synet/Synet.cpp` returns a function-local `static` string. Any new C API string follows that pattern, so the pointer stays valid after the function returns.
- Public C API comments in `src/Synet/Synet.h` are the Doxygen surface. Update them when the signature changes.

## Style

Match the file you are editing. The consistent parts:

- Copyright banner, then `#pragma once` in headers. Namespace `Synet`.
- Allman braces. Four-space indent in C++. CRLF line endings, the same as `README.md` and the sources.
- Types and methods are PascalCase (`ScaleLayer::Reshape`). Members are `_camelCase`. Param fields are methods: `layer.type()`, `layer.src()`, `param.biasTerm()`.
- Recent headers attach `*` and `&` to the type (`const LayerParam&`, `const float*`). Older files put a space before `*`. Keep the style of the file.
- Enumerator names concatenate the kind and the value: `LayerTypeScale`, `TensorType32f`, `TensorType16b`, `TensorFormatNhwc`, `LowPrecisionTypeActive`.
- A separator comment `//--------------------------------------------------------------------------------------------------` splits functions in the optimizer and the converter.
- Comments are sparse. A comment that only restates the code can go. A comment that records a real constraint (legacy enumerator, NHWC special case) stays.
- Maintainer commit subjects on this repo start with `*` for a change, `+add` for an addition, or `-remove` for a deletion, and they name the layer or the pass: `*use Simd::SynetFloatScale in ScaleLayer.` One logical change per commit.

## Build and check

GCC is the compiler CI uses (g++ 13). The language is C++17 (`-std=c++17`), set by `prj/cmake/CMakeLists.txt`. The default `/usr/bin/c++` on a fresh image may be Clang without libstdc++; point CMake at g++.

From the repo root, the maintainer script is `./build.sh`. The first argument selects the test target: `all` (default), `none`, `inference_engine` (`i`), `onnx` (`o`), `optimizer` (`op`), `low_precision` (`lp`), `multi_threads` (`m`), `video` (`v`), `use_samples` (`u`).

`build.sh` enables AVX-512, AVX-512VNNI, and AMX-BF16. `.github/workflows/test.yml` turns all three off so a generic Ubuntu runner can execute the binary. Use the CI flags on a host that lacks those ISA extensions; an AVX-512 or AMX binary will fault on that host. Leave `SIMD_AMX_EMULATE` off unless the task is to test the emulator.

Shared library builds (`SYNET_SHARED=1`, which `build.sh` sets) need the build directory on `LD_LIBRARY_PATH`.

CI, from `.github/workflows/test.yml`:

```bash
git submodule update --init 3rd/Cpl 3rd/Simd 3rd/bin
cmake ./prj/cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DSIMD_TOOLCHAIN="g++-13" -DSYNET_TEST="all" -DSYNET_SIMD=1 \
  -DSYNET_SHARED=1 -DSYNET_PERF=1 -DSIMD_AVX512=0 -DSIMD_AVX512VNNI=0 \
  -DSIMD_AMXBF16=0 -DSIMD_AMX_EMULATE=0 -DSYNET_BF16_ROUND_TEST=0 \
  -DSYNET_ORT_DNNL=0 -DSYNET_OPENCV=OFF -DSYNET_USE_BIN=ON -DSYNET_INFO=ON
cmake --build build --parallel$(nproc)
bash check.sh
```

There is no in-repo formatter or linter. A green compile and the relevant script are the check. `check.sh` needs `test_inference_engine` and `test_onnx`, which need the OpenVINO and ONNX Runtime binaries. Without those binaries, run `./build.sh op`, `./build.sh lp`, or `./build.sh m` and the matching test script.

Conan 2.x builds of the dependency tests are documented in `README.md` (`prj/conan/install.sh`, `synet/*:test`, `synet/*:opencv`).

## Cursor Cloud specific instructions

The environment scripts are `.cursor/install.sh`, `.cursor/start.sh`, and `.cursor/env.sh`.

- Install initializes `3rd/Simd` and `3rd/Cpl`, points `/usr/bin/c++` at `g++-13`, and runs `build.sh` for the CPU targets in `SYNET_CPU_TARGETS`: `optimizer`, `low_precision`, `multi_threads`, `video`.
- The OpenVINO and ONNX Runtime submodules stay uninitialized here. `test_inference_engine` and `test_onnx` are out of scope for this image.
- `start.sh` restores `build/` from `~/.cache/synet/build`, because a fresh checkout removes the untracked build directory.
- CMake regenerates `src/Synet/Version.h` and `prj/txt/FullVersion.txt`. Those files, and `build/`, stay untracked.
- A layer or optimizer change is verified by rebuilding the matching `build.sh` target and running `test.sh`, `test_lp.sh`, or `test_mt.sh` for one case. `check.sh` is the full gate and needs the binaries this image does not build.
