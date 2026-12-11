/*
* Synet Framework (http://github.com/ermig1979/Synet).
*
* Copyright (c) 2018-2026 Yermalayeu Ihar.
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/

#include "Synet/Layers/InnerProduct/InnerProduct32fLayer.h"

namespace Synet
{
    InnerProduct32fLayer::InnerProduct32fLayer(const LayerParam & param, Context* context)
        : InnerProductLayer(param, context)
        , _internal(0)
    {

    }

    size_t InnerProduct32fLayer::MemoryUsage() const
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        return Layer::MemoryUsage() + _innerProduct32f.InternalBufferSize() * sizeof(float);
#else
        return Layer::MemoryUsage();
#endif
    }

    void InnerProduct32fLayer::CompactWeight()
    {
        if (_internal)
            ((Tensor&)this->Weight()[0]).Clear();
    }

    bool InnerProduct32fLayer::Reshape(const TensorPtrs& src, const TensorPtrs& buf, const TensorPtrs& dst, bool init)
    {
        if (!InnerProductLayer::Reshape(src, buf, dst, init))
            return false;
        Shape dstShape = src[0]->Shape();
        dstShape.resize(_axis + 1);
        dstShape[_axis] = _N;
        dst[0]->Reshape(TensorType32f, dstShape, TensorFormatNchw);
        if (_transA)
            SYNET_ERROR("InnerProduct32fLayer does not support transposed A matrix!");
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        _innerProduct32f.Init(_M, _N, _K, _transB ? SimdFalse : SimdTrue, src.size() == 1 ? SimdTrue : SimdFalse,
            _biasTerm ? SimdTrue : SimdFalse, (SimdConvolutionActivationType)_activation);
        if (_innerProduct32f.Enable())
        {
            const float* weight = src.size() == 1 ? this->Weight()[0].Data<float>() : NULL;
            size_t biasIndex = src.size() == 1 ? 1 : 0;
            const float* bias = _biasTerm ? this->Weight()[biasIndex].Data<float>() : NULL;
            size_t paramsIndex = biasIndex + (_biasTerm ? 1 : 0);
            const float* params = _activation == ActivationFunctionTypePrelu ? this->Weight()[paramsIndex].Data<float>() : _params;
            _innerProduct32f.SetParams(weight, (SimdBool*)&_internal, bias, params);
            Layer::Extend32f(buf, 0, Shp(_innerProduct32f.ExternalBufferSize()), src[0]->Format());
        }
        else
            SYNET_ERROR("InnerProduct32fLayer can't create SimdSynetInnerProduct32f backend!");
#else
        SYNET_ERROR("InnerProduct32fLayer requires Simd Library!");
#endif
        return true;
    }

    void InnerProduct32fLayer::Forward(const TensorPtrs& src, const TensorPtrs& buf, const TensorPtrs& dst, size_t thread)
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        if (_innerProduct32f.Enable())
        {
            const float* A = src[0]->Data<float>();
            const float* B = src.size() > 1 ? src[1]->Data<float>() : NULL;
            float* buf0 = Layer::Buf32f(buf, 0);
            float* C = dst[0]->Data<float>();
            for (size_t b = 0; b < _batch; ++b)
            {
                _innerProduct32f.Forward(A, B, buf0, C);
                A += _M * _K;
                B += _K * _N;
                C += _M * _N;
            }
        }
#endif
    }
}
