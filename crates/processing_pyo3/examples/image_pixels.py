from mewnala import *

# Reads and writes image pixels, and aligns text to a line. The image is 50
# pixels wide on purpose: GPU copies pad such rows, and the padding must never
# show. Both squares on the right must have the same color.
W, H = 50, 40
img = None


def setup():
    global img
    size(300, 200)
    img = create_image(W, H)


def draw():
    background(51)

    if frame_count == 2:
        img.load_pixels()
        img.pixels[:] = [color(x * 5, 128, y * 6) for y in range(H) for x in range(W)]
        img.update_pixels()
        for i in range(10):
            img.set(20 + i, 15, color(200, 100, 50))

    if frame_count > 2:
        c = img.get(25, 15)
        image(img, 10, 10, 150, 120)
        no_stroke()
        fill(200, 100, 50)
        rect(200, 10, 40, 40)
        fill(c)
        rect(240, 10, 40, 40)

    stroke(255, 0, 0)
    line(200, 70, 200, 190)
    fill(255)
    text_size(16)
    text_align(LEFT)
    text("left", 200, 90)
    text_align(CENTER)
    text("center", 200, 115)
    text_align(RIGHT)
    text("right", 200, 140)
    text_align(CENTER)
    text("two\nlines here", 200, 165)


run()
