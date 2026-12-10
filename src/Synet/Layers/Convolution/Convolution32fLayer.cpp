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
#include "Synet/Layers/Convolution/Convolution32fLayer.h"

namespace Synet
{
    Convolution32fLayer::Convolution32fLayer(const LayerParam & param, Context* context)
        : ConvolutionLayer(param, context)
    {
    }

    size_t Convolution32fLayer::MemoryUsage() const
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        return ConvolutionLayer::MemoryUsage() + _convolution32f.InternalBufferSize() * sizeof(float);
#else
        return ConvolutionLayer::MemoryUsage();
#endif
    }

    String Convolution32fLayer::InternalInfo() const
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        return  String(" fp32") + (_convolution32f.Enable() ? String(" ") + _convolution32f.Info() : String());
#else
        return String(" fp32");
#endif
    }

    bool Convolution32fLayer::Reshape(const TensorPtr& src, const TensorPtrs& buf, const TensorPtr& dst)
    {
        const ConvParam& conv = this->_conv;
        AlgParam & alg = this->_alg;
        if(src->GetType() != TensorType32f || dst->GetType() != TensorType32f)
            SYNET_ERROR("Convolution32fLayer supports only FP32 input and output!");
        dst->Reshape(TensorType32f, conv.DstShape(alg.batch), src->Format());
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        const Tensors& weight = this->Weight();
        _convolution32f.Init(alg.batch, (const SimdConvolutionParameters*)&conv);
        if (_convolution32f.Enable())
        {
            Layer::Extend32f(buf, 0, Shp(_convolution32f.ExternalBufferSize()), src->Format());
            if (_alg.constW)
            {
                _convolution32f.SetParams(weight[0].Data<float>(), (SimdBool*)&alg.internal, alg.bias ? weight[1].Data<float>() : NULL,
                    conv.activation == ActivationFunctionTypePrelu ? weight.back().Data<float>() : alg.params);
            }
        }
        else
            SYNET_ERROR("Convolution32fLayer can't create SimdSynetConvolution32f backend!");
#else
        SYNET_ERROR("Convolution32fLayer requires Simd Library!");
#endif
        return true;
    }

    void Convolution32fLayer::Forward(const TensorPtrs & src, const TensorPtrs & buf, const TensorPtrs & dst, size_t thread)
    {
        Forward(src[0]->Data<float>(), _alg.constW ? NULL : src[1]->Data<float>(), Layer::Buf32f(buf, 0), dst[0]->Data<float>());
    }

    void Convolution32fLayer::Forward(const float * src, const float* wgt, float* buf, float* dst)
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        if (_convolution32f.Enable())
        {
            if (_alg.constW == 0)
            {
                const Tensors& weight = this->Weight();
                _convolution32f.SetParams(wgt, NULL, _alg.bias ? weight[0].Data<float>() : NULL,
                    _conv.activation == ActivationFunctionTypePrelu ? weight.back().Data<float>() : _alg.params);
            }
            _convolution32f.Forward(src, buf, dst);
        }
#endif
    }
}