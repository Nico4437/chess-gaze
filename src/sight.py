"""The line of sight, from the eyes to the board. Five styles, the README uses "glow"."""
import cv2
import numpy as np

try:
    import cairo                                           # Windows
except ImportError:
    import cairocffi as cairo                              # Linux, macOS

from video import PLASMA

STYLES = ("beam", "glow", "fade", "dots", "arrow")
HOT = [tuple(PLASMA[k] / 255) for k in (60, 130, 190, 235)]


def layer(size, draw):
    """Draw with cairo and return (colour, alpha), as floats."""
    w, h = size
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    draw(cairo.Context(s))
    s.flush()
    a = np.frombuffer(s.get_data(), np.uint8).reshape(h, w, 4).astype(np.float32)
    return a[..., 2::-1], a[..., 3:] / 255                 # colours already multiplied by alpha


def ramp(eye, spot, stops):
    g = cairo.LinearGradient(*eye, *spot)
    for at, colour, alpha in stops:
        g.add_color_stop_rgba(at, *colour, alpha)
    return g


def draw_sight(img, eye, spot, outline, style="glow", phase=0.0):
    """img: float RGB. eye, spot: pixels. outline: contour of the zone looked at, in pixels."""
    eye, spot = np.float64(eye), np.float64(spot)
    d = (spot - eye) / max(np.hypot(*(spot - eye)), 1)
    n, white = np.array([-d[1], d[0]]), (1, 1, 1)
    side = (outline - eye) @ n / np.maximum((outline - eye) @ d, 1)
    edges = eye, outline[side.argmin()], outline[side.argmax()]
    size = img.shape[1], img.shape[0]

    def cone(c, a, b):
        near = eye + d * 6
        c.move_to(*(near - n * 1.5))
        c.line_to(*edges[1])
        c.line_to(*spot)
        c.line_to(*edges[2])
        c.line_to(*(near + n * 1.5))
        c.close_path()
        c.set_source(ramp(eye, spot, ((0, white, a), (1, white, b))))
        c.fill()

    def line(c, width, stops, start=8):
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.set_line_width(width)
        c.move_to(*(eye + d * start))
        c.line_to(*spot)
        c.set_source(ramp(eye, spot, stops))
        c.stroke()

    def ring(c, r=6.5, fill=True):
        c.arc(*spot, r, 0, 7)
        c.set_source_rgba(0, 0, 0, 0.35)
        c.set_line_width(4.5)
        c.stroke()
        c.arc(*spot, r, 0, 7)
        c.set_source_rgba(1, 1, 1, 1)
        c.set_line_width(2.2)
        c.stroke()

    over = lambda p: img * (1 - p[1]) + p[0]
    if style == "beam":                                    # a beam that opens on the zone, with a thin core
        soft = layer(size, lambda c: cone(c, 0.10, 0.42))
        img = over(tuple(cv2.GaussianBlur(x, (0, 0), 1.6).reshape(*img.shape[:2], -1) for x in soft))
        img = over(layer(size, lambda c: (line(c, 1.6, ((0, white, 0.25), (0.5, white, 0.75), (1, white, 1))), ring(c))))
    elif style == "glow":                                  # colours of the heatmap
        heat = [(k / 3, h, a) for k, (h, a) in enumerate(zip(HOT, (0.2, 0.7, 0.9, 1)))]
        soft = layer(size, lambda c: line(c, 9, heat))
        img = over(tuple(cv2.GaussianBlur(x, (0, 0), 4).reshape(*img.shape[:2], -1) for x in soft))
        img = over(layer(size, lambda c: line(c, 2.6, [(a, h, min(1, b + 0.2)) for a, h, b in heat])))
    elif style == "fade":                                  # thin line that appears on its way to the board
        img = over(layer(size, lambda c: line(c, 5, ((0, (0, 0, 0), 0), (1, (0, 0, 0), 0.35)))))
        img = over(layer(size, lambda c: (line(c, 2.4, ((0, white, 0.0), (0.35, white, 0.6), (1, white, 1))), ring(c))))
    elif style == "dots":                                  # dots that travel from the eyes to the board
        def dots(c):
            long = np.hypot(*(spot - eye))
            for s in np.arange(10 + phase % 1 * 15, long - 4, 15):
                c.arc(*(eye + d * s), 1.6 + 1.6 * s / long, 0, 7)
                c.set_source_rgba(1, 1, 1, 0.35 + 0.65 * s / long)
                c.fill()
            ring(c)
        img = over(layer(size, dots))
    elif style == "arrow":                                 # blue of the figures, white edge
        blue = (37 / 255, 125 / 255, 224 / 255)
        img = over(layer(size, lambda c: (line(c, 6, ((0, white, 0.9), (1, white, 0.9))), line(c, 3.4, ((0, blue, 1), (1, blue, 1))))))
        img = over(layer(size, ring))
    return img
