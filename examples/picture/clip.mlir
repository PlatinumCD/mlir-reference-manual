// CLEAN-LABEL: func.func @two_outputs(
// CLEAN-SAME: %[[X:.*]]: i32
// CLEAN: %[[FULL:.*]] = picture.clip %[[X]] : i32
// CLEAN: %[[PREVIEW:.*]] = picture.clip %[[X]] to 100 : i32
// CLEAN: return %[[FULL]], %[[PREVIEW]]
// LOWER-LABEL: func.func @two_outputs(
// LOWER: arith.maxsi
// LOWER: arith.minsi
func.func @two_outputs(%x: i32) -> (i32, i32) {
  %full = picture.clip %x : i32
  %preview = picture.clip %full to 100 : i32
  return %full, %preview : i32, i32
}

// CLEAN-LABEL: func.func @swatches(
// CLEAN-DAG: %[[LO:.*]] = arith.constant 0 : i32
// CLEAN-DAG: %[[MID:.*]] = arith.constant 80 : i32
// CLEAN-DAG: %[[HI:.*]] = arith.constant 255 : i32
// CLEAN: return %[[LO]], %[[MID]], %[[HI]]
func.func @swatches() -> (i32, i32, i32) {
  %dark = arith.constant -3 : i32
  %middle = arith.constant 80 : i32
  %bright = arith.constant 270 : i32
  %a = picture.clip %dark : i32
  %b = picture.clip %middle to 100 : i32
  %c = picture.clip %bright : i32
  return %a, %b, %c : i32, i32, i32
}

// CLEAN-LABEL: func.func @widen(
// CLEAN-SAME: %[[IN:.*]]: i32
// CLEAN: %[[OUT:.*]] = picture.clip %[[IN]] to 40 : i32
// CLEAN-NEXT: return %[[OUT]]
func.func @widen(%x: i32) -> i32 {
  %small = picture.clip %x to 40 : i32
  %larger = picture.clip %small to 200 : i32
  return %larger : i32
}

func.func @main() -> i32 {
  %x = arith.constant 200 : i32
  %full, %preview = func.call @two_outputs(%x) : (i32) -> (i32, i32)
  %gap = arith.subi %full, %preview : i32
  return %gap : i32
}
