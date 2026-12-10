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

#include "Synet/Layers/Deconvolution/Deconvolution32fLayer.h"

namespace Synet
{
    Deconvolution32fLayer::Deconvolution32fLayer(const LayerParam & param, Context* context)
        : DeconvolutionLayer(param, context)
    {
    }

    size_t Deconvolution32fLayer::MemoryUsage() const
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        return Layer::MemoryUsage() + _deconvolution32f.InternalBufferSize() * sizeof(float);
#else
        return Layer::MemoryUsage();
#endif
    }

    bool Deconvolution32fLayer::Reshape(const TensorPtr& src, const TensorPtrs& buf, const TensorPtr& dst)
    {
        if (src->GetType() != TensorType32f)
            SYNET_ERROR("DeconvolutionLayer supports only 32f input!");

        Shape dstShape(src->Shape().begin(), src->Shape().begin() + _axis);
        if (_trans)
        {
            if(_conv.group != 1)
                SYNET_ERROR("DeconvolutionLayer does not support group != 1 for NHWC format!");

            dstShape.push_back(_conv.dstH);
            dstShape.push_back(_conv.dstW);
            dstShape.push_back(_conv.dstC);
        }
        else
        {
            dstShape.push_back(_conv.dstC);
            dstShape.push_back(_conv.dstH);
            dstShape.push_back(_conv.dstW);
        }

#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        const Tensors& weight = this->Weight();
        _deconvolution32f.Init(_num, (const SimdConvolutionParameters*)&_conv);
        if (_deconvolution32f.Enable())
        {
            buf[TensorType32f*BUFFER_COUNT]->Extend(TensorType32f, Shp(_deconvolution32f.ExternalBufferSize()));
            _deconvolution32f.SetParams(weight[0].Data<float>(), (SimdBool*)&_internal, _biasTerm ? weight[1].Data<float>() : NULL,
                _conv.activation == ActivationFunctionTypePrelu ? weight.back().Data<float>() : _params);
        }
        else
            SYNET_ERROR("Deconvolution32fLayer can't create SimdSynetDeconvolution32f backend!");
#else
        SYNET_ERROR("Deconvolution32fLayer requires Simd Library!");
#endif
        dst->Reshape(TensorType32f, dstShape, src->Format());

        return true;
    }

    String Deconvolution32fLayer::InternalInfo() const
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        return String(" fp32") + (_deconvolution32f.Enable() ? String(" ") + _deconvolution32f.Info() : String());
#else
        return String(" fp32");
#endif
    }

    void Deconvolution32fLayer::Forward(const TensorPtrs & src, const TensorPtrs & buf, const TensorPtrs & dst, size_t thread)
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        if (_deconvolution32f.Enable())
            _deconvolution32f.Forward(src[0]->Data<float>(), buf[TensorType32f*BUFFER_COUNT]->Data<float>(), dst[0]->Data<float>());
#endif
    }
}