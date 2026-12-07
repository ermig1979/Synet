/*
* Synet Framework (http://github.com/ermig1979/Synet).
*
* Copyright (c) 2018-2026 Yermalayeu Ihar,
*               2019-2019 Artur Voronkov.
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

#include "Synet/Layers/Math/AddLayer.h"
#include "Synet/Utils/UniversalBinary.h"

namespace Synet
{
    template <typename T> static void Add(const T& a, const T& b, T& dst)
    {
        dst = a + b;
    }

    //-------------------------------------------------------------------------------------------------

    template <typename T> static void AddUniversalAny(const T* a, const size_t* aSteps, const T* b, const size_t* bSteps, T*& dst, const size_t* dstShape, size_t count)
    {
        if (count == 1)
        {
            size_t n = dstShape[0], aStep = aSteps[0], bStep = bSteps[0];
            for (size_t i = 0; i < n; ++i)
            {
                Add(*a, *b, *dst);
                a += aStep;
                b += bStep;
                dst += 1;
            }
        }
        else
        {
            size_t n = dstShape[0], aStep = aSteps[0], bStep = bSteps[0];
            for (size_t i = 0; i < n; ++i)
            {
                AddUniversalAny<T>(a, aSteps + 1, b, bSteps + 1, dst, dstShape + 1, count - 1);
                a += aStep;
                b += bStep;
            }
        }
    }

    template <typename T> static void AddUniversal(const uint8_t* a8, const Shape& aSteps, const uint8_t* b8, const Shape& bSteps, uint8_t* dst8, const Shape& dstShape)
    {
        const T* a = (const T*)a8;
        const T* b = (const T*)b8;
        T* dst = (T*)dst8;
        if (dstShape.empty())
            return;
        AddUniversalAny<T>(a, aSteps.data(), b, bSteps.data(), dst, dstShape.data(), dstShape.size());
    }

    static AddLayer::UniversalPtr GetAddUniversal(TensorType type)
    {
        if (type == TensorType32i)
            return AddUniversal<int32_t>;
        if (type == TensorType64i)
            return AddUniversal<int64_t>;
        return NULL;
    }

    //-------------------------------------------------------------------------------------------------

    static bool IsFloatBinaryType(TensorType type)
    {
        return type == TensorType32f || type == TensorType16b || type == TensorType16f;
    }

    static bool IsIntegerBinaryType(TensorType type)
    {
        return type == TensorType32i || type == TensorType64i;
    }

    //-------------------------------------------------------------------------------------------------

    AddLayer::AddLayer(const LayerParam & param, Context* context)
        : Layer(param, context)
        , _universal(NULL)
    {
    }

    LowPrecisionType AddLayer::LowPrecision(TensorType type) const
    {
        const LayerParam& p = this->Param();
        if (type == TensorType16b && Options().BFloat16Enable() && p.lowPrecision().bf16Type() >= LowPrecisionTypePassive)
        {
            if (p.src()[0] != p.dst()[0] && (p.src().size() == 1 || p.src()[1] != p.dst()[0]))
                return p.lowPrecision().bf16Type();
            return LowPrecisionTypePassive;
        }
        return LowPrecisionTypeNone;
    }

    int64_t AddLayer::Flop() const
    {
        if (_const)
            return 0;
        return Detail::Size(_dstShape);
    }

    bool AddLayer::Reshape(const TensorPtrs& src, const TensorPtrs& buf, const TensorPtrs& dst, bool init)
    {
        if (src.size() + this->Weight().size() != 2 || dst.size() != 1)
            SYNET_ERROR("AddLayer supports 2 inputs (or 1 input and 1 weight) and 1 output!");
        TensorPtrs _src = GetSrc(src);

        _dynamic = false;
        for (size_t i = 0; i < src.size(); ++i)
            if (src[i]->Dynamic())
                _dynamic = true;

        Shape shapeA = _src[0]->Shape(), shapeB = _src[1]->Shape();
        TensorFormat formatA = _src[0]->Format(), formatB = _src[1]->Format();
        if (!IsCompatible(shapeA, shapeB))
        {
            if (formatA != formatB)
            {
                if (shapeA.size() == 4 && shapeB.size() == 3 && SignificantDimsCount(shapeB) == 1)
                {
                    shapeB = Shp(1, shapeB[1], shapeB[2], shapeB[0]);
                    formatB = formatA;
                }
                else
                    SYNET_ERROR("AddLayer can't correct incompatible input shapes!");
            }
            else
                SYNET_ERROR("AddLayer incompatible input shapes!");
        }
        Shape shapeD = OutputShape(shapeA, shapeB);

        TensorType typeA = _src[0]->GetType();
        TensorType typeB = _src[1]->GetType();
        TensorType typeD;
        if (typeA == TensorType64i || typeA == TensorType32i)
            typeD = typeA;
        else
            typeD = dst[0]->GetType();
        if (typeA == TensorType8u || typeB == TensorType8u || typeD == TensorType8u)
            SYNET_ERROR("AddLayer does not support UINT8 tensors!");
        if (dst[0] != _src[0] && dst[0])
        {
            const Strings& names = Param().src();
            if (TensorUsers(names[0]) == 1 && src[0]->GetType() == typeD && src[0]->Shape() == src[1]->Shape() && typeD != TensorType64i && !src[0]->Const())
                dst[0]->Share(*src[0]);
            else if (TensorUsers(names[1]) == 1 && src[1]->GetType() == typeD && src[0]->Shape() == src[1]->Shape() && typeD != TensorType64i && !src[1]->Const())
                dst[0]->Share(*src[1]);
            else
                dst[0]->Reshape(typeD, shapeD, formatA);
        }

        if (!shapeD.empty())
        {
            shapeA = FullSrcShape(shapeA, shapeD);
            shapeB = FullSrcShape(shapeB, shapeD);
            CompactShapes(shapeA, shapeB, shapeD);
        }
        _dstShape = shapeD;
        _universal = NULL;

        const bool integer = IsIntegerBinaryType(typeA) && typeA == typeB && typeA == typeD;
        const bool floating = IsFloatBinaryType(typeA) && IsFloatBinaryType(typeB) && IsFloatBinaryType(typeD);
        if (floating)
        {
#if !defined(SYNET_SIMD_LIBRARY_ENABLE)
            SYNET_ERROR("AddLayer requires Simd library for float tensors!");
#else
            if (Detail::Size(shapeD) == 0)
                _binary.Clear();
            else
            {
                _binary.Init(SimdSynetFloatBinaryOperationAdd, shapeA, (SimdTensorDataType)typeA, shapeB, (SimdTensorDataType)typeB, (SimdTensorDataType)typeD);
                if (!_binary.Enable())
                    SYNET_ERROR("AddLayer can't create float binary operation!");
            }
#endif
        }
        else if (integer)
        {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
            _binary.Clear();
#endif
            if (shapeD.empty() || !IsCompatible(shapeA, shapeB))
                SYNET_ERROR("AddLayer has incompatible inputs!");
            _aSteps = SourceSteps(shapeA, _dstShape);
            _bSteps = SourceSteps(shapeB, _dstShape);
            _universal = GetAddUniversal(typeA);
            if (_universal == NULL)
                SYNET_ERROR("AddLayer can't create universal worker!");
        }
        else
            SYNET_ERROR("AddLayer can't process input type!");

        if (_src[0]->Const() && _src[1]->Const())
        {
            Forward(_src, buf, dst, 0);
            dst[0]->SetConst(true);
            _const = true;
        }
        else
        {
            if (init)
            {
                if (Options().BFloat16Enable())
                    this->UsePerfStat(ToChar(typeA) + ToChar(typeB) + ToChar(typeD));
                else
                    this->UsePerfStat();
            }
            _const = false;
        }

        if (_dynamic)
            dst[0]->SetDynamic(true);

        return true;
    }

    void AddLayer::Forward(const TensorPtrs & src_, const TensorPtrs & buf, const TensorPtrs & dst, size_t thread)
    {
        TensorPtrs _src = GetSrc(src_);
        const uint8_t* srcA = _src[0]->RawData();
        const uint8_t* srcB = _src[1]->RawData();
        uint8_t* dst0 = dst[0]->RawData();
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        if (_binary.Enable())
        {
            _binary.Forward(srcA, srcB, dst0);
            return;
        }
#endif
        if (_universal)
            _universal(srcA, _aSteps, srcB, _bSteps, dst0, _dstShape);
        else
            assert(Detail::Size(_dstShape) == 0);
    }

    //-------------------------------------------------------------------------------------------------

    AddLayer::TensorPtrs AddLayer::GetSrc(const TensorPtrs& src)
    {
        TensorPtrs _src = src;
        if (this->Weight().size())
            _src.push_back((Tensor*)this->Weight().data() + 0);
        if (_src[0]->Shape() != _src[1]->Shape() && (_src[0]->Size() < _src[1]->Size() || (_src[0]->Size() == _src[1]->Size() && _src[0]->Count() < _src[1]->Count())))
            std::swap(_src[0], _src[1]);
        return _src;
    }
}
