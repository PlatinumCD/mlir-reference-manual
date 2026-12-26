#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

namespace {
struct ExpandMax : OpRewritePattern<arith::MaxSIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MaxSIOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getType().isSignlessInteger(32))
      return rewriter.notifyMatchFailure(op, "expected a scalar i32");

    Value x = op.getLhs(), y = op.getRhs();
    Value larger = arith::CmpIOp::create(rewriter, op.getLoc(),
                                         arith::CmpIPredicate::sgt, x, y);
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, larger, x, y);
    return success();
  }
};

struct ExpandPass : PassWrapper<ExpandPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandPass)

  StringRef getArgument() const override { return "expand-signed-max"; }
  StringRef getDescription() const override {
    return "Expand scalar i32 signed maximum into a comparison and selection";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ExpandMax>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

struct RequirePass : PassWrapper<RequirePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RequirePass)

  StringRef getArgument() const override { return "require-no-signed-max"; }
  StringRef getDescription() const override {
    return "Require all signed maxima to be eliminated in a small dialect set";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<func::FuncDialect, arith::ArithDialect>();
    target.addIllegalOp<arith::MaxSIOp>();

    // Both drivers use the same pattern. Only this one requires legalization.
    RewritePatternSet patterns(&getContext());
    patterns.add<ExpandMax>(&getContext());
    if (failed(applyFullConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, arith::ArithDialect>();
  PassRegistration<ExpandPass>();
  PassRegistration<RequirePass>();
  registerCanonicalizerPass();
  registerCSEPass();
  return asMainReturnCode(
      MlirOptMain(argc, argv, "MLIR Reference Manual examples\n", registry));
}
