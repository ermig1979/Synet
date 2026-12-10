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

#include "Synet/Layers/Math/ScaleLayer.h"

#include "Synet/Quantization/Bf16.h"

namespace Synet
{
    template<class S, class D> void ScaleForward16b(const S* src, size_t batch, size_t channels, size_t spatial,
        TensorFormat format, const float* scale, const float* shift, D* dst)
    {
        for (size_t b = 0; b < batch; ++b)
        {
            if (format == TensorFormatNchw)
            {
                for (size_t c = 0; c < channels; ++c)
                {
                    float _scale = scale[c];
                    float _shift = shift[c];
                    for (size_t s = 0; s < spatial; ++s)
                    {
                        float value = Convert<S, float>(src[s]);
                        dst[s] = Convert<float, D>(value * _scale + _shift);
                    }
                    src += spatial;
                    dst += spatial;
                }
            }
            else if (format == TensorFormatNhwc)
            {
                for (size_t s = 0; s < spatial; ++s)
                {
                    for (size_t c = 0; c < channels; ++c)
                    {
                        float value = Convert<S, float>(src[c]);
                        dst[c] = Convert<float, D>(value * scale[c] + shift[c]);
                    }
                    src += channels;
                    dst += channels;
                }
            }
            else
                assert(0);
        }
    }

    //-------------------------------------------------------------------------------------------------

    ScaleLayer::ScaleLayer(const LayerParam & param, Context* context)
        : Layer(param, context)
    {
    }

    LowPrecisionType ScaleLayer::LowPrecision(TensorType type) const
    {
        const LayerParam& p = this->Param();
        if (type == TensorType16b && Options().BFloat16Enable())
            return p.src()[0] != p.dst()[0] ? LowPrecisionTypeActive : LowPrecisionTypePassive;
        return LowPrecisionTypeNone;
    }

    bool ScaleLayer::Reshape(const TensorPtrs& src, const TensorPtrs& buf, const TensorPtrs& dst, bool init)
    {
        LayerType type = this->Param().type();
        if (type == LayerTypeBias)
        {
            const BiasParam& param = this->Param().bias();
            _axis = src[0]->Index(param.axis());
            _hasNorm = 0;
            _hasBias = 1;
        }
        else if (type == LayerTypeScale)
        {
            const ScaleParam& param = this->Param().scale();
            _axis = src[0]->Index(param.axis());
            _hasNorm = 1;
            _hasBias = param.biasTerm() ? 1 : 0;
        }
        else
            SYNET_ERROR("ScaleLayer supports Bias and Scale type!");
        if (src.size() != 1 || dst.size() != 1)
            SYNET_ERROR("ScaleLayer supports only 1 input and 1 output!");
        _srcType = src[0]->GetType();
        if (_srcType != TensorType32f && _srcType != TensorType16b)
            SYNET_ERROR("ScaleLayer input must have FP32 or BF16 type!");
        _dstType = dst[0]->GetType();
        if (_dstType != TensorType32f && _dstType != TensorType16b)
            SYNET_ERROR("ScaleLayer output must have FP32 or BF16 type!");

        _format = src[0]->Format();
        _processFormat = _format;
        if (this->Weight().size() != _hasNorm + _hasBias)
            SYNET_ERROR("Check count of " << Cpl::ToStr(type) << "Layer weights!");
        if (_hasNorm && _hasBias)
        {
            if (this->Weight()[0].Shape() != this->Weight()[1].Shape())
            {
                if (SignificantDimsCount(this->Weight()[0].Shape()) != 1 || 
                    SignificantDimsCount(this->Weight()[1].Shape()) != 1 ||
                    this->Weight()[0].Size() != this->Weight()[1].Size())
                    SYNET_ERROR("ScaleLayer scale and bias weights have different shapes: " << ToStr(this->Weight()[0].Shape()) << " != " << ToStr(this->Weight()[1].Shape()) << "!");
            }
        }
        if (_hasNorm)
        {
            _norm = this->Weight()[0].Data<float>();
            _channels = this->Weight()[0].Size();
            if (_hasBias)
                _bias = this->Weight()[1].Data<float>();
        }
        else
        {
            _bias = this->Weight()[0].Data<float>();
            _channels = this->Weight()[0].Size();
        }
        if (_channels == src[0]->Size())
        {
            _batch = 1;
            _spatial = 1;
            if (_format == TensorFormatUnknown)
            {
                _format = TensorFormatNchw;
                _processFormat = TensorFormatNhwc;
            }
        }
        else
        {
            if (_axis == 3)
            {
                _processFormat = TensorFormatNhwc;
                _batch = src[0]->Axis(0);
                _spatial = src[0]->Axis(1) * src[0]->Axis(2);
            }
            else
            {
                _batch = src[0]->Size(0, _axis);
                if (src[0]->Count() < 4)
                    _spatial = src[0]->Size() / _batch / _channels;
                else
                    _spatial = _format == TensorFormatNhwc ? src[0]->Size(1, 3) : src[0]->Size(2, 4);
            }
            if (src[0]->Count() == 3 && _format == TensorFormatNchw && src[0]->Axis(2) == _channels && src[0]->Axis(1) != _channels)
            {
                _processFormat = TensorFormatNhwc;
                _batch = src[0]->Axis(0);
                _spatial = src[0]->Axis(1);
            }
        }
        if (src[0]->Size() != _batch * _channels * _spatial)
            SYNET_ERROR("ScaleLayer: can't process input shape: " << ToStr(src[0]->Shape()) << " for weight size " << _channels << " and axis " << _axis << " !");
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        _floatScale.Init(_channels, _spatial, (SimdTensorDataType)_srcType, (SimdTensorDataType)_dstType,
            (SimdTensorFormatType)_processFormat, SimdBool(_hasNorm), SimdBool(_hasBias));
        if (!_floatScale.Enable())
#endif
            SYNET_ERROR("ScaleLayer can't initialize FloatScale engine!");
        if (src[0] != dst[0])
        {
            if (_srcType == _dstType && TensorUsers(Param().src()[0]) == 1 && !src[0]->Const())
                dst[0]->Share(*src[0]);
            else
                dst[0]->Reshape(_dstType, src[0]->Shape(), _format);
        }
        _srcStep = _channels * _spatial * GetTensorTypeSize(_srcType);
        _dstStep = _channels * _spatial * GetTensorTypeSize(_dstType);
        if (src[0]->Const())
        {
            Forward(src, buf, dst, 0);
            dst[0]->SetConst(true);
            _const = true;
        }
        else
        {
            if (Options().BFloat16Enable())
            {
                UsePerfStat(ToChar(src[0]->GetType()) + ToChar(dst[0]->GetType()) + " " + Cpl::ToStr(_batch) + "x" + Cpl::ToStr(_channels) + "x" + Cpl::ToStr(_spatial));
            }
            else
                UsePerfStat();
            _const = false;
        }
        return true;
    }

    int64_t ScaleLayer::Flop() const
    {
        return _batch * _channels * _spatial * 2;
    }

    void ScaleLayer::Forward(const TensorPtrs & src, const TensorPtrs & buf, const TensorPtrs & dst, size_t thread)
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        const uint8_t* src8 = src[0]->RawData();
        uint8_t* dst8 = dst[0]->RawData();
        for (size_t b = 0; b < _batch; ++b)
        {
            _floatScale.Forward(src8, _norm, _bias, dst8);
            src8 += _srcStep;
            dst8 += _dstStep;
        }
#else
        assert(0);
#endif
    }
}
