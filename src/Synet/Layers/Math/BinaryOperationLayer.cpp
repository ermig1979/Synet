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
#include "Synet/Layers/Math/BinaryOperationLayer.h"

namespace Synet
{
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
    static bool ToFloatBinaryOp(BinaryOperationType type, SimdSynetFloatBinaryOperationType& op)
    {
        switch (type)
        {
        case BinaryOperationTypeAdd: op = SimdSynetFloatBinaryOperationAdd; return true;
        case BinaryOperationTypeSub: op = SimdSynetFloatBinaryOperationSub; return true;
        case BinaryOperationTypeDiv: op = SimdSynetFloatBinaryOperationDiv; return true;
        default:
            return false;
        }
    }
#endif

    BinaryOperationLayer::BinaryOperationLayer(const LayerParam & param, Context* context)
        : Layer(param, context)
    {
    }

    bool BinaryOperationLayer::Reshape(const TensorPtrs& src, const TensorPtrs& buf, const TensorPtrs& dst, bool init)
    {
        if (src.size() != 2 || dst.size() != 1)
            SYNET_ERROR("BinaryOperationLayer supports only 2 inputs and 1 output!");
        if (src[0]->GetType() != src[1]->GetType())
            SYNET_ERROR("BinaryOperationLayer inpus have different types: " << Cpl::ToStr(src[0]->GetType()) << " != " << Cpl::ToStr(src[1]->GetType()) << " !");
        if (!IsCompatible(src[0]->Shape(), src[1]->Shape()))
            SYNET_ERROR("BinaryOperationLayer incompatible input shapes!");

        Shape src0 = src[0]->Shape(), src1 = src[1]->Shape();
        _dstShape = OutputShape(src0, src1);
        dst[0]->Reshape(src[0]->GetType(), _dstShape, src[0]->Format());
        CompactShapes(src0, src1, _dstShape);
        if(_dstShape.size() > 4)
            SYNET_ERROR("BinaryOperationLayer too complicated shape!");
        _steps0 = SourceSteps(src0, _dstShape);
        _steps1 = SourceSteps(src1, _dstShape);
        _universalBinary = GetUniversalBinary(this->Param().binaryOperation().type(), src[0]->GetType(), _dstShape.size());
        if(_universalBinary == NULL)
            SYNET_ERROR("BinaryOperationLayer can't get universal handler!");
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        // One element leaves both broadcast steps at zero, which asserts inside SynetFloatBinaryOperation.
        SimdSynetFloatBinaryOperationType simdOp = SimdSynetFloatBinaryOperationAdd;
        if (src[0]->GetType() == TensorType32f && TensorSize(_dstShape) > 1 &&
            ToFloatBinaryOp(this->Param().binaryOperation().type(), simdOp))
            _binary.Init(simdOp, src[0]->Shape(), SimdTensorData32f, src[1]->Shape(), SimdTensorData32f, SimdTensorData32f);
        else
            _binary.Clear();
#endif

        if (src[0]->Const() && src[1]->Const())
        {
            Forward(src, buf, dst, 0);
            dst[0]->SetConst(true);
            _const = true;
        }
        else
        {
            this->UsePerfStat();
            _const = false;
        }
        return true;
    }

    int64_t BinaryOperationLayer::Flop() const
    {
        if (_const)
            return 0;
        return TensorSize(_dstShape);
    }

    void BinaryOperationLayer::Forward(const TensorPtrs & src, const TensorPtrs & buf, const TensorPtrs & dst, size_t thread)
    {
#if defined(SYNET_SIMD_LIBRARY_ENABLE)
        if (_binary.Enable())
        {
            _binary.Forward(src[0]->RawData(), src[1]->RawData(), dst[0]->RawData());
            return;
        }
#endif
        _universalBinary(src[0]->RawData(), _steps0, src[1]->RawData(), _steps1, dst[0]->RawData(), _dstShape);
    }
}