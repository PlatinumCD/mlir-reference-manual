smt.solver () : () -> () {
  smt.set_logic "QF_LIA"
  %n = smt.declare_fun "n" : !smt.int
  %i = smt.declare_fun "i" : !smt.int
  %zero = smt.int.constant 0
  %pos = smt.int.cmp gt %n, %zero
  %low = smt.int.cmp ge %i, %zero
  %guard = smt.int.cmp le %i, %n
  %inside = smt.int.cmp lt %i, %n
  %outside = smt.not %inside
  smt.assert %pos
  smt.assert %low
  smt.assert %guard
  smt.assert %outside
  smt.check sat {} unknown {} unsat {}
}
