func.func @negative_limit(%x: i32) -> i32 {
  // expected-error@+1 {{expected limit in [0, 255], got -1}}
  %r = picture.clip %x to -1 : i32
  return %r : i32
}

// -----

func.func @large_limit(%x: i32) -> i32 {
  // expected-error@+1 {{expected limit in [0, 255], got 256}}
  %r = picture.clip %x to 256 : i32
  return %r : i32
}

// -----

func.func @missing_limit(%x: i32) -> i32 {
  // expected-error@+1 {{expected attribute value}}
  %r = picture.clip %x to : i32
  return %r : i32
}
