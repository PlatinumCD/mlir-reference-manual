#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"
#include <algorithm>

#include "PictureOpsDialect.h.inc"
#define GET_OP_CLASSES
#include "PictureOps.h.inc"

using namespace mlir;
using namespace picture;

#include "PictureOpsDialect.cpp.inc"
#define GET_OP_CLASSES
#include "PictureOps.cpp.inc"

LogicalResult ClipOp::verify() {
  int64_t limit = getSignedLimit();
  if (limit < 0 || limit > 255)
    return emitOpError("expected limit in [0, 255], got ") << limit;
  return success();
}

OpFoldResult ClipOp::fold(FoldAdaptor adaptor) {
  auto input = dyn_cast_if_present<IntegerAttr>(adaptor.getInput());
  if (!input)
    return {};
  int64_t value = std::clamp<int64_t>(input.getInt(), 0, getSignedLimit());
  return IntegerAttr::get(getType(), value);
}

Operation *PictureDialect::materializeConstant(OpBuilder &builder,
                                                Attribute value, Type type,
                                                Location loc) {
  return arith::ConstantOp::materialize(builder, value, type, loc);
}

LogicalResult ClipOp::canonicalize(ClipOp outer, PatternRewriter &rewriter) {
  auto inner = outer.getInput().getDefiningOp<ClipOp>();
  if (!inner)
    return failure();
  // Do not mutate the inner clip: another user may still need its wider range.
  uint32_t limit = std::min(outer.getLimit(), inner.getLimit());
  rewriter.replaceOpWithNewOp<ClipOp>(outer, inner.getInput(), limit);
  return success();
}

namespace {
struct LowerClip : OpRewritePattern<ClipOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ClipOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value zero = arith::ConstantIntOp::create(rewriter, loc, 0, 32);
    Value limit = arith::ConstantIntOp::create(rewriter, loc, op.getLimit(), 32);
    Value lo = arith::MaxSIOp::create(rewriter, loc, op.getInput(), zero);
    rewriter.replaceOpWithNewOp<arith::MinSIOp>(op, lo, limit);
    return success();
  }
};

struct LowerPicture : PassWrapper<LowerPicture, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerPicture)
  StringRef getArgument() const override { return "lower-picture"; }
  StringRef getDescription() const override {
    return "Implement pixel clipping with signed integer operations";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<arith::ArithDialect, func::FuncDialect>();
    target.addIllegalDialect<PictureDialect>();
    RewritePatternSet patterns(&getContext());
    patterns.add<LowerClip>(&getContext());
    if (failed(applyFullConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<PictureDialect, arith::ArithDialect, func::FuncDialect>();
  registerCanonicalizerPass();
  PassRegistration<LowerPicture>();
  return asMainReturnCode(
      MlirOptMain(argc, argv, "Picture dialect example\n", registry));
}
