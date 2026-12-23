"""检查 check 生成的 P3 图像。无需 Pillow，也不依赖旧的参考图。"""
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "examples/basic/results"


def check(name, width, height):
    with (RESULTS / name).open() as src:
        if src.readline().strip() != "P3" or src.readline().split() != [str(width), str(height)]:
            raise ValueError(f"{name}: unexpected PPM dimensions or format")
        if src.readline().strip() != "255":
            raise ValueError(f"{name}: expected 8-bit samples")
        pixels = bytes(map(int, src.read().split()))
    if len(pixels) != width * height * 3 or pixels.count(pixels[:3]) == width * height:
        raise ValueError(f"{name}: truncated or uniform image")
    if name in ("main.ppm", "triangle_hit.ppm"):
        center = 3 * ((height // 2) * width + width // 2)
        if pixels[:3] != bytes(3) or pixels[center:center + 3] != bytes([255, 0, 0]):
            raise ValueError(f"{name}: expected black corner and red center")
    if name == "main.ppm":
        # 球心 (0,0,-1)、半径 0.5，对应 u² + v² <= 1/3。逐像素验证正向射线。
        for y in range(height):
            for x in range(width):
                u, v = 2 * x / width - 1, 1 - 2 * y / height
                i = 3 * (y * width + x)
                expected = bytes([255, 0, 0]) if u*u + v*v <= 1/3 else bytes(3)
                if pixels[i:i+3] != expected:
                    raise ValueError(f"{name}: wrong sphere hit at {x}, {y}")
    print("[PASS]", name)


if __name__ == "__main__":
    check("main.ppm", 256, 256)
    check("triangle_hit.ppm", 256, 256)
    check("smoke_spheres.ppm", 320, 180)
    check("smoke_cube.ppm", 320, 180)
    check("smoke_nailong.ppm", 640, 360)
