#include "../../tests/common/triangle_grid.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/rendering/image_writer.cuh"

#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && std::string(argv[1]) == "--benchmark";
    if (argc != 1 && !benchmark) {
        std::fprintf(stderr, "Usage: %s [--benchmark]\n", argv[0]);
        return 2;
    }
    // 日常开发配置；正式基准时再提高分辨率和图元数量。
    constexpr int width = 256;
    constexpr int height = 256;

    std::cout << "width = " << width << "\n";
    std::cout << "height = " << height << "\n";
    // 三角形网格的总图元数。可设为 1000 或 5000。
    constexpr int target_primitive_count = 500;
    std::cout << "target_primitive_count = " << target_primitive_count << "\n";

    mesh mesh_data;

    // 用 target_primitive_count 个三角形铺成平面网格。
    // 每个小方格最多由两个共边三角形组成。
    const int quad_count = (target_primitive_count + 1) / 2;

    int columns = 1;
    while (columns * columns < quad_count) {
        ++columns;
    }

    const int rows = (quad_count + columns - 1) / columns;
    const float cell_width = 7.0f / columns;
    const float cell_height = 4.0f / rows;
    const float z = -8.0f;

    // 每个网格顶点只存一次；相邻方格通过索引共享边界顶点。
    mesh_data.vertices.reserve(static_cast<size_t>(rows + 1) * (columns + 1));
    for (int row = 0; row <= rows; ++row) {
        for (int col = 0; col <= columns; ++col) {
            const float x = -3.5f + col * cell_width;
            const float y = -2.0f + row * cell_height;
            mesh_data.vertices.push_back(point3(x, y, z));
        }
    }

    // 网格坐标转成 vertices 数组下标。
    auto vertex_index = [columns](int row, int col) {
        return row * (columns + 1) + col;
    };

    mesh_data.indices.reserve(static_cast<size_t>(target_primitive_count) * 3);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < columns; ++col) {
            if (static_cast<int>(mesh_data.indices.size() / 3) >= target_primitive_count) {
                break;
            }

            const int i00 = vertex_index(row, col);
            const int i10 = vertex_index(row, col + 1);
            const int i11 = vertex_index(row + 1, col + 1);
            const int i01 = vertex_index(row + 1, col);

            // 第一个三角形：左下、右下、右上。
            mesh_data.indices.push_back(i00);
            mesh_data.indices.push_back(i10);
            mesh_data.indices.push_back(i11);

            // 第二个三角形：左下、右上、左上。
            if (static_cast<int>(mesh_data.indices.size() / 3) < target_primitive_count) {
                mesh_data.indices.push_back(i00);
                mesh_data.indices.push_back(i11);
                mesh_data.indices.push_back(i01);
            }
        }
    }

    // 完整验证一次索引数据，避免 get_triangle 对每个面重复扫描。
    if (!mesh_data.valid()) {
        std::fprintf(stderr, "Mesh 顶点索引无效\n");
        return 1;
    }
    mesh_data.compute_vertex_normals();

    // 网格共享同一材质。这里仅测试几何，材质编号供场景接口使用。
    scene_builder scene;
    const int material_id = scene.add_material(material{});
    const std::vector<int> material_ids(mesh_data.triangle_count(), material_id);
    if (mesh_data.triangle_count() != target_primitive_count ||
        !scene.add_mesh(mesh_data, material_ids) ||
        !scene.build_acceleration()) {
        std::fprintf(stderr, "Failed to build triangle grid or BVH.\n");
        return 1;
    }

    // 所有权保留到 main 退出，提前返回时也能自动释放场景和图像显存。
    device_scene gpu_scene;
    device_framebuffer frame;
    std::string error;
    if (!gpu_scene.upload(scene, error) ||
        !frame.resize(width, height, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }

    constexpr int block_size = 16;
    const dim3 block(block_size, block_size);
    const dim3 grid(
        (width + block_size - 1) / block_size,
        (height + block_size - 1) / block_size
    );

    std::vector<float3> pixels;
    // 失败时停止后续步骤，避免为错误结果报告加速比。
    if (!validate_bvh(gpu_scene.view(), frame, grid, block) ||
        !frame.download(pixels, error) ||
        !write_ppm("results/triangle_hit.ppm", pixels, width, height) ||
        (benchmark && !benchmark_bvh(gpu_scene.view(), frame, grid, block))) {
        if (!error.empty()) std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    return 0;
}
