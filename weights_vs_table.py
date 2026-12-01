"""
Day 11: fewer weights does not mean less memory.

Two kinds of memory:
    weights     = the recipe book. Learned once, kept forever.
    activations = the pages on the table while the block works.
                  Made fresh for every picture.

Two blocks, both 16 pages in and 16 pages out, on an 8x8 picture:

    Plain (ResNet-18 style)
    16 -[normal 3x3]-> 16 -[normal 3x3]-> 16

    MobileNetV2 (inverted bottleneck)
    16 -[1x1 widen]-> 96 -[depthwise 3x3]-> 96 -[1x1 shrink]-> 16

We build both in PyTorch and MEASURE:
    weights       -> count every number the block learns
    biggest table -> the largest stack of pages any layer makes
"""

import torch
import torch.nn as nn

PAGES = 16       # pages going in and out of both blocks
SIDE = 8         # every page is an 8x8 grid
WIDEN = 6        # MobileNetV2 widens the middle 6 times (16 -> 96)


def plain_block(pages=PAGES):
    """Two normal 3x3 layers. Every filter sees all pages."""
    return nn.Sequential(
        nn.Conv2d(pages, pages, 3, padding=1, bias=False),
        nn.Conv2d(pages, pages, 3, padding=1, bias=False),
    )


def mobilenet_block(pages=PAGES, widen=WIDEN):
    """Widen with 1x1, depthwise 3x3 (each page alone), shrink with 1x1.

    Toy: pages 16, widen 6 -> middle has 96 pages.
    """
    middle = pages * widen
    return nn.Sequential(
        nn.Conv2d(pages, middle, 1, bias=False),                   # widen
        nn.Conv2d(middle, middle, 3, padding=1, groups=middle,     # depthwise
                  bias=False),
        nn.Conv2d(middle, pages, 1, bias=False),                   # shrink
    )


def count_weights(block):
    """Recipe book: every number the block learns.

    Toy: one normal 3x3, 16 -> 16 pages: 16 filters x 16 kernels x 9 = 2,304
    """
    return sum(p.numel() for p in block.parameters())


def page_stacks(block, pages=PAGES, side=SIDE):
    """Run one picture through and record how many pages each layer makes.

    Returns a list: [pages going in, pages after layer 1, after layer 2, ...]
    """
    stacks = []

    def remember(layer, layer_input, layer_output):
        stacks.append(layer_output.shape[1])   # shape = (pictures, pages, rows, cols)

    hooks = [layer.register_forward_hook(remember) for layer in block]
    picture = torch.randn(1, pages, side, side)
    with torch.no_grad():
        block(picture)
    for hook in hooks:
        hook.remove()
    return [pages] + stacks


def biggest_table(block, pages=PAGES, side=SIDE):
    """The largest stack of pages at any moment, counted in numbers.

    Toy: 96 pages of 8x8 -> 96 x 64 = 6,144 numbers
    """
    return max(page_stacks(block, pages, side)) * side * side


def main():
    plain = plain_block()
    mobile = mobilenet_block()

    print("Two blocks, 16 pages in and out, 8x8 picture\n")
    print(f"{'block':<14}{'pages at each step':<26}{'weights':>9}{'biggest table':>15}")
    for name, block in [("Plain", plain), ("MobileNetV2", mobile)]:
        steps = " -> ".join(str(s) for s in page_stacks(block))
        print(f"{name:<14}{steps:<26}{count_weights(block):>9,}"
              f"{biggest_table(block):>15,}")

    w_ratio = count_weights(plain) / count_weights(mobile)
    t_ratio = biggest_table(mobile) / biggest_table(plain)
    print(f"\nMobileNetV2 has {w_ratio:.2f}x FEWER weights,")
    print(f"but its biggest table is {t_ratio:.0f}x BIGGER.\n")

    print("Turn the widen dial (plain block: "
          f"{count_weights(plain):,} weights, table {biggest_table(plain):,})\n")
    print(f"{'widen':>6}{'middle pages':>14}{'weights':>9}{'biggest table':>15}")
    for widen in [1, 2, 4, 6, 8]:
        block = mobilenet_block(widen=widen)
        print(f"{widen:>6}{PAGES * widen:>14}{count_weights(block):>9,}"
              f"{biggest_table(block):>15,}")


if __name__ == "__main__":
    main()
