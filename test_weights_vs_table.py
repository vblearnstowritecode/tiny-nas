"""Tests for weights_vs_table.py. Each test prints PASS or FAIL."""

from weights_vs_table import (biggest_table, count_weights, mobilenet_block,
                              page_stacks, plain_block)

passed = 0
failed = 0


def check(name, condition):
    global passed, failed
    if condition:
        passed += 1
        print(f"PASS  {name}")
    else:
        failed += 1
        print(f"FAIL  {name}")


plain = plain_block()
mobile = mobilenet_block()

# --- recipe book: match the hand counts from the lesson ---
check("one normal 3x3, 16 -> 16: 16 x 16 x 9 = 2,304",
      count_weights(plain[0]) == 2304)
check("plain block = two of them = 4,608", count_weights(plain) == 4608)
check("widen 1x1, 16 -> 96: 16 x 96 = 1,536", count_weights(mobile[0]) == 1536)
check("depthwise 3x3 on 96 pages: 96 x 9 = 864", count_weights(mobile[1]) == 864)
check("shrink 1x1, 96 -> 16: 96 x 16 = 1,536", count_weights(mobile[2]) == 1536)
check("MobileNetV2 block = 3,936", count_weights(mobile) == 3936)
check("Avi's bet 1: MobileNetV2 has fewer weights",
      count_weights(mobile) < count_weights(plain))

# --- the table: pages at each step ---
check("plain pages: 16 -> 16 -> 16", page_stacks(plain) == [16, 16, 16])
check("MobileNetV2 pages: 16 -> 96 -> 96 -> 16",
      page_stacks(mobile) == [16, 96, 96, 16])
check("plain biggest table: 16 x 64 = 1,024", biggest_table(plain) == 1024)
check("MobileNetV2 biggest table: 96 x 64 = 6,144", biggest_table(mobile) == 6144)
check("the surprise: fewer weights, but a 6x bigger table",
      biggest_table(mobile) == 6 * biggest_table(plain))

# --- depthwise vs normal: cost grows with pages, not pages x pages ---
small = mobilenet_block(pages=4, widen=1)
check("depthwise on 4 pages: 4 x 9 = 36 (lesson)", count_weights(small[1]) == 36)
check("depthwise on 24 pages: 24 x 9 = 216 (lesson)",
      count_weights(mobilenet_block(pages=4, widen=6)[1]) == 216)
check("normal 3x3 on 4 pages: 144 (lesson)", count_weights(plain_block(4)[0]) == 144)

# --- the widen dial ---
for widen in [1, 2, 4, 6, 8]:
    block = mobilenet_block(widen=widen)
    check(f"widen {widen}: weights = 656 x {widen}",
          count_weights(block) == 656 * widen)
    check(f"widen {widen}: table = {16 * widen} pages x 64",
          biggest_table(block) == 16 * widen * 64)
check("widen 1: same table as plain", biggest_table(mobilenet_block(widen=1))
      == biggest_table(plain))
check("widen 7: still fewer weights than plain (4,592 < 4,608)",
      count_weights(mobilenet_block(widen=7)) < count_weights(plain))
check("widen 8: MORE weights than plain (5,248)",
      count_weights(mobilenet_block(widen=8)) > count_weights(plain))

# --- edge cases: picture size changes the table, never the recipe book ---
check("16x16 picture: weights unchanged",
      count_weights(mobilenet_block()) == 3936)
check("16x16 picture: table 4x bigger (96 x 256)",
      biggest_table(mobile, side=16) == 96 * 256)
check("1x1 picture: table is just the page count (96)",
      biggest_table(mobile, side=1) == 96)
check("output keeps 16 pages, so the bypass still fits",
      page_stacks(mobile)[-1] == page_stacks(mobile)[0])

print(f"\n{passed} passed, {failed} failed")
