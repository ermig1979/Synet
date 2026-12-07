Introduction
============

Synet is a small framework to infer neural network on CPU. Synet uses models previously trained by other deep neural network frameworks.

The main advantages  of Synet are:

* Synet is faster then most other DNN original frameworks (has great single thread CPU performance).
* Synet has next external dependencies - [Cpl](https://github.com/ermig1979/Cpl) and [Simd Library](https://github.com/ermig1979/Simd).

Building of test applications for Linux
==============================
To build test applications you can run following bash script:

    git clone -b master --recurse-submodules -v https://github.com/ermig1979/Synet.git clone
    cd clone
    ./build.sh

And applications `test_inference_engine`, `test_onnx`, `test_optimizer`, 
`use_face_detection` will be created in directory `build`.
There is a detail description of these test applications below.

Building tests with Conan packages (OpenVINO and ONNX Runtime)
==============================
Use [Conan](https://conan.io/) 2.x with a configured profile and remotes that provide the required recipes.
Conan downloads available binaries and builds missing ones.

If the recipes are hosted in Nexus, add your Conan repository as a remote (replace the example URL):

    conan remote add nexus https://nexus.example.com/repository/conan-local

From the repository root, install the dependencies for a Release build with Unix Makefiles.
The `test=all` option includes the video test, which requires OpenCV:

    bash prj/conan/install.sh --output-folder=build-conan \
        -s build_type=Release \
        -o 'synet/*:test=all' \
        -o 'synet/*:opencv=True' \
        -c 'tools.cmake.cmaketoolchain:generator=Unix Makefiles'

Configure and build using the generated toolchain. The toolchain selects the Conan dependencies and the requested tests:

    cmake -S prj/cmake -B build-conan/build/Release -G "Unix Makefiles" \
        -DCMAKE_TOOLCHAIN_FILE="$PWD/build-conan/build/Release/generators/conan_toolchain.cmake" \
        -DCMAKE_BUILD_TYPE=Release
    cmake --build build-conan/build/Release -j8

OpenVINO test application
========================
The test application `test_inference_engine` is used for [OpenVINO](https://github.com/openvinotoolkit/openvino) to Synet model conversion:

    ./build/test_inference_engine -m=convert -fm=ie_model.xml -fw=ie_weigths.bin -sm=synet_model.xml -sw=synet_weigths.bin

Also it is used in order to compare performance and accuracy of OpenVINO and Synet frameworks.
The current Synet and OpenVINO frameworks support only Inference Engine models version 10. 
The previous versions of Inference Engine models are supported in [legacy_2020](https://github.com/ermig1979/Synet/tree/legacy_2020) branch.
There are several test scripts:

* For manual testing you can use `./test.sh` (in the file you have to manually uncomment unit test that you need).
* Script `./check.sh` checks correctness of all tests.
* Script `./perf.sh` measures performance of Synet compare to OpenVINO.


ONNX test application
========================
The test application `test_onnx` is used for ONNX to Synet model conversion:

    ./build/test_onnx -m=convert -fw=onnx_model.onnx -sm=synet_model.xml -sw=synet_weigths.bin

Also it is used in order to compare performance and accuracy of OpenVINO (it is used to infer ONNX models) and Synet frameworks.
There are several test scripts:

* For manual testing you can use `./test.sh` (in the file you have to manually uncomment unit test that you need).
* Script `./check.sh` checks correctness of all tests.
* Script `./perf.sh` measures performance of Synet compare to OpenVINO.

Using samples
=======================================
The application `use_face_detection` is an example of using of Synet framework to face detection.

