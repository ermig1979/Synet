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

#include "Synet/Layers/Math/BiasLayer.h"

#include "Synet/Quantization/Bf16.h"

namespace Synet
{
    void BiasLayerForward(const float * src, const float* bias, size_t count, size_t size, float* dst, TensorFormat format)
    {
        if (format == TensorFormatNhwc)
        {
            for (size_t j = 0; j < size; ++j)
            {
                for (size_t i = 0; i < count; ++i)
                    dst[i] = src[i] + bias[i];
                src += count;
                dst += count;
            }
        }
        else if(format == TensorFormatNchw)
        {
            for (size_t i = 0; i < count; ++i)
            {
                float b = bias[i];
                for (size_t j = 0; j < size; ++j)
                    dst[j] = src[j] + b;
                src += size;
                dst += size;
            }
        }
    }

    //-------------------------------------------------------------------------------------------------

    template<class S, class D> void BiasForward16b(const S* src, const float* bias, size_t count, size_t size, TensorFormat format, D* dst)
    {
        if (format == TensorFormatNchw)
        {
            for (size_t c = 0; c < count; ++c)
            {
                float b = bias[c];
                for (size_t s = 0; s < size; ++s)
                    dst[s] = Convert<float, D>(Convert<S, float>(src[s]) + b);
                src += size;
                dst += size;
            }
        }
        else if (format == TensorFormatNhwc)
        {
            for (size_t s = 0; s < size; ++s)
            {
                for (size_t c = 0; c < count; ++c)
                    dst[c] = Convert<float, D>(Convert<S, float>(src[c]) + bias[c]);
                src += count;
                dst += count;
            }
        }
        else
            assert(0);
    }

    //-------------------------------------------------------------------------------------------------

    BiasLayer::BiasLayer(const LayerParam & param, Context* context)
        : Layer(param, context)
        , _axis(0)
        , _num(0)
        , _count(0)
        , _size(0)
        , _format(TensorFormatUnknown)
        , _src16b(false)
        , _dst16b(false)
    {
    }

    LowPrecisionType BiasLayer::LowPrecision(TensorType type) const
    {
        const LayerParam& p = this->Param();
        if (type == TensorType16b && Options().BFloat16Enable())
            return p.src()[0] != p.dst()[0] ? LowPrecisionTypeActive : LowPrecisionTypePassive;
        return LowPrecisionTypeNone;
    }

    bool BiasLayer::CanIgnoreInSubGraph(size_t index, bool src) const
    {
        return src && index > 0;
    }

    bool BiasLayer::Reshape(const TensorPtrs& src, const TensorPtrs& buf, const TensorPtrs& dst, bool init)
    {
        if (src.size() + this->Weight().size() != 2 || dst.size() != 1)
            SYNET_ERROR("BiasLayer supports only 2 inputs or 1 input + 1 weight and 1 output!");

        const Tensor& bias = (src.size() > 1 ? *src[1] : this->Weight()[0]);
        if (src[0]->GetType() != TensorType32f && src[0]->GetType() != TensorType16b)
            SYNET_ERROR("BiasLayer input must have FP32 or BF16 type!");
        if (bias.GetType() != TensorType32f)
            SYNET_ERROR("BiasLayer bias must have FP32 type!");
        if (dst[0]->GetType() == TensorType16b)
            _dst16b = true;
        else if (dst[0]->GetType() == TensorType32f || dst[0]->GetType() == TensorTypeUnknown)
            _dst16b = false;
        else
            SYNET_ERROR("BiasLayer output must have FP32 or BF16 type!");
        _src16b = src[0]->GetType() == TensorType16b;

        const ScaleParam & param = this->Param().scale();
        _axis = src[0]->Index(param.axis());
        if (_axis >= src[0]->Count())
            SYNET_ERROR("BiasLayer has wrong axis " << param.axis() << " parameter!");

        _format = src[0]->Format();
        _count = bias.Size();
        if (bias.Size() == src[0]->Size())
        {
            _num = 1;
            _size = 1;
        }
        else
        {
            _num = src[0]->Size(0, _axis);
            _size = src[0]->Size() / _num / _count;
        }
        if (_format == TensorFormatUnknown && (_size == 1 || _count == 1))
            _format = TensorFormatNchw;
        if(src[0]->Size() != _num * _count * _size)
            SYNET_ERROR("BiasLayer has wrong input shapes!");
        if ((_src16b || _dst16b) && _format != TensorFormatNchw && _format != TensorFormatNhwc)
            SYNET_ERROR("BiasLayer: unsupported tensor format for BF16!");
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        if ((_format == TensorFormatNchw || _format == TensorFormatNhwc) && _count > 0 && _size > 0)
            _scale16b.Init(_count, _size, (SimdTensorDataType)src[0]->GetType(), _dst16b ? SimdTensorData16b : SimdTensorData32f, (SimdTensorFormatType)_format, SimdFalse, SimdTrue);
        else
            _scale16b.Clear();
#endif
        if (src[0] != dst[0])
        {
            const Strings& names = Param().src();
            TensorType dstType = _dst16b ? TensorType16b : TensorType32f;
            if (!names.empty() && _src16b == _dst16b && src[0]->GetType() == dstType && TensorUsers(names[0]) == 1 && !src[0]->Const())
                dst[0]->Share(*src[0]);
            else
                dst[0]->Reshape(dstType, src[0]->Shape(), src[0]->Format());
        }
        if (src[0]->Const() && (src.size() == 1 || src[1]->Const()))
        {
            Forward(src, buf, dst, 0);
            dst[0]->SetConst(true);
            _const = true;
        }
        else
        {
            if (Options().BFloat16Enable())
                UsePerfStat(ToChar(src[0]->GetType()) + ToChar(_dst16b ? TensorType16b : TensorType32f) + " " + Cpl::ToStr(_num) + "x" + Cpl::ToStr(_count) + "x" + Cpl::ToStr(_size));
            else
                this->UsePerfStat();
            _const = false;
        }
        return true;
    }

    int64_t BiasLayer::Flop() const
    {
        if (_const)
            return 0;
        return (int64_t)_num * _count * _size;
    }

    void BiasLayer::Forward(const TensorPtrs & src, const TensorPtrs & buf, const TensorPtrs & dst, size_t thread)
    {
        const float* pBias = src.size() > 1 ? src[1]->Data<float>() : this->Weight()[0].Data<float>();
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        if (_scale16b.Enable())
        {
            const uint8_t* src8 = src[0]->RawData();
            uint8_t* dst8 = dst[0]->RawData();
            size_t srcStep = _count * _size * (_src16b ? 2 : 4);
            size_t dstStep = _count * _size * (_dst16b ? 2 : 4);
            for (size_t n = 0; n < _num; ++n)
            {
                _scale16b.Forward(src8, NULL, pBias, dst8);
                src8 += srcStep;
                dst8 += dstStep;
            }
            return;
        }
#endif
        for (size_t n = 0; n < _num; ++n)
        {
            if (_src16b && _dst16b)
            {
                BiasForward16b(src[0]->Data<uint16_t>() + n * _count * _size, pBias, _count, _size, _format, dst[0]->Data<uint16_t>() + n * _count * _size);
            }
            else if (!_src16b && _dst16b)
            {
                BiasForward16b(src[0]->Data<float>() + n * _count * _size, pBias, _count, _size, _format, dst[0]->Data<uint16_t>() + n * _count * _size);
            }
            else if (_src16b && !_dst16b)
            {
                BiasForward16b(src[0]->Data<uint16_t>() + n * _count * _size, pBias, _count, _size, _format, dst[0]->Data<float>() + n * _count * _size);
            }
            else
            {
                BiasLayerForward(src[0]->Data<float>() + n * _count * _size, pBias, _count, _size, dst[0]->Data<float>() + n * _count * _size, _format);
            }
        }
    }
}
