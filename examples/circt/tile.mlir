hw.module.extern @Ram()
hw.module @Tile() {
  hw.instance "a" sym @a @Ram() -> ()
  hw.instance "b" sym @b @Ram() -> ()
}
msft.instance.hierarchy @Tile {
  msft.instance.dynamic @Tile::@b {
    msft.pd.location M20K x: 8 y: 19 n: 1 path: "|memBank2"
  }
}
