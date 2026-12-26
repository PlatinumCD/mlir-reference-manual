rtg.target @tiny : !rtg.dict<base: index> {
  %v = index.constant 40
  rtg.yield %v : index
}

rtg.test @add(base = %base: index) {
  %one = index.constant 1
  %two = index.constant 2
  %four = index.constant 4
  %choices = rtg.set_create %one, %two, %four : index
  %pick = rtg.set_select_random %choices : !rtg.set<index>
  %init = rtg.isa.int_to_immediate %base : i12
  %delta = rtg.isa.int_to_immediate %pick : i12
  %zero = rtg.constant #rtgtest.zero
  %out = rtg.constant #rtgtest.a0
  rtgtest.addi %out, %zero, %init
  rtgtest.addi %out, %out, %delta
}
