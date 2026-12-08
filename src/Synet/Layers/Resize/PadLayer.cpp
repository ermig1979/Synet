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

#include "Synet/Layers/Resize/PadLayer.h"

namespace Synet
{
    template<class T> SYNET_INLINE void SetZero(size_t size, T* dst)
    {
        if (size)
            CpuSet<T>(size, T(0), dst);
    }

    template<class T> void PadConstant4(const Tensor & src, const Shape& padB, const Shape& padE, Tensor & dst)
    {
        assert(src.Count() == 4 && padB.size() == 4 && padE.size() == 4 && dst.Count() == 4);
        size_t s0 = src.Axis(0), s1 = src.Axis(1), s2 = src.Axis(2), s3 = src.Axis(3);
        size_t d1 = dst.Axis(1), d2 = dst.Axis(2), d3 = dst.Axis(3);
        assert(dst.Axis(0) == s0 + padB[0] + padE[0] && d1 == s1 + padB[1] + padE[1]);
        assert(d2 == s2 + padB[2] + padE[2] && d3 == s3 + padB[3] + padE[3]);
        SetZero<T>(padB[0] * d1 * d2 * d3, dst.Data<T>());
        SetZero<T>(padE[0] * d1 * d2 * d3, dst.Data<T>() + (padB[0] + s0) * d1 * d2 * d3);
        for (size_t i0 = 0; i0 < s0; ++i0)
        {
            T* p0 = dst.Data<T>() + (i0 + padB[0]) * d1 * d2 * d3;
            SetZero<T>(padB[1] * d2 * d3, p0);
            SetZero<T>(padE[1] * d2 * d3, p0 + (padB[1] + s1) * d2 * d3);
            for (size_t i1 = 0; i1 < s1; ++i1)
            {
                T* p1 = p0 + (i1 + padB[1]) * d2 * d3;
                SetZero<T>(padB[2] * d3, p1);
                SetZero<T>(padE[2] * d3, p1 + (padB[2] + s2) * d3);
                for (size_t i2 = 0; i2 < s2; ++i2)
                {
                    const T* pSrc = src.Data<T>() + ((i0 * s1 + i1) * s2 + i2) * s3;
                    T* pDst = p1 + (i2 + padB[2]) * d3;
                    SetZero<T>(padB[3], pDst);
                    CpuCopy<T>(pSrc, s3, pDst + padB[3]);
                    SetZero<T>(padE[3], pDst + padB[3] + s3);
                }
            }
        }
    }

    //-------------------------------------------------------------------------------------------------

    PadLayer::PadLayer(const LayerParam & param, Context* context)
        : Layer(param, context)
    {
    }

    bool PadLayer::Reshape(const TensorPtrs& src, const TensorPtrs& buf, const TensorPtrs& dst, bool init)
    {
        if ((src.size() != 1 && src.size() != 2) || dst.size() != 1)
            SYNET_ERROR("PadLayer supports only 1-2 inputs and 1 output!");

        const PadParam& pad = this->Param().pad();

        _dims = src[0]->Count();
        _padB.resize(_dims);
        _padE.resize(_dims);
        if (src.size() == 1)
        {
            if (src[0]->Count() * 2 != pad.pads().size())
                SYNET_ERROR("PadLayer parameter pad().pads() has wrong size: " << pad.pads().size() << " instead of " << src[0]->Count() * 2 << " !");
            const int64_t* raw = pad.pads().data();
            for (size_t i = 0; i < _dims; ++i)
            {
                _padB[i] = (size_t)raw[0 + i];
                _padE[i] = (size_t)raw[_dims + i];
            }
            if (src[0]->Format() == TensorFormatNhwc)
            {
                if (_dims == 4)
                {
                    _padB = Shp(_padB[0], _padB[2], _padB[3], _padB[1]);
                    _padE = Shp(_padE[0], _padE[2], _padE[3], _padE[1]);
                }
                else
                    SYNET_ERROR("PadLayer can process only 4D NHWC tensor!");
            }
        }
        else if (src[1]->GetType() == TensorType64i)
        {
            if (src[0]->Count() * 2 != src[1]->Size())
                SYNET_ERROR("PadLayer src[1] has wrong size: " << src[1]->Size() << " instead of " << src[0]->Count() * 2 << " !");
            const int64_t * raw = src[1]->Data<int64_t>();
            for (size_t i = 0; i < _dims; ++i)
            {
                _padB[i] = (size_t)raw[0 + i];
                _padE[i] = (size_t)raw[_dims + i];
            }
            if (src[0]->Format() == TensorFormatNhwc)
            {
                if (_dims == 4)
                {
                    _padB = Shp(_padB[0], _padB[2], _padB[3], _padB[1]);
                    _padE = Shp(_padE[0], _padE[2], _padE[3], _padE[1]);
                }
                else
                    SYNET_ERROR("PadLayer can process only 4D NHWC tensor!");
            }
        }
        else
            SYNET_ERROR("PadLayer does not support: " << Cpl::ToStr(_type) << " src[1] type!");
        Shape dstShape = src[0]->Shape();
        for (size_t i = 0; i < _dims; ++i)
            dstShape[i] += _padB[i] + _padE[i];
        _mode = pad.mode();
        if(_mode != PadModeConstant)
            SYNET_ERROR("PadLayer supports only: " << Cpl::ToStr(_mode) << " mode!");
        if (_dims != 4)
            SYNET_ERROR("PadLayer can process only 4D tensor!");
        if (dstShape == src[0]->Shape())
        {
            dst[0]->Share(*src[0]);
            _const = true;
        }
        else
        {
            _type = src[0]->GetType();
            switch (_type)
            {
            case TensorType32f:
                dst[0]->Reshape(_type, dstShape, src[0]->Format(), 0.0f, dst[0]->Name());
                break;
            default:
                SYNET_ERROR("PadLayer does not support: " << Cpl::ToStr(_type) << " src[0] type!");
            }
            _const = false;
            this->UsePerfStat();
        }

        return true;
    }

    void PadLayer::Forward(const TensorPtrs & src, const TensorPtrs & buf, const TensorPtrs & dst, size_t thread)
    {
        switch (_dims)
        {
        case 4:
            PadConstant4<float>(*src[0], _padB, _padE, *dst[0]);
            break;
        default:
            assert(0);
        }
    }
}