#include "../../src/scene/mesh_library.cuh"
#include <cstdio>

#define CHECK(expr) do { \
    if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } \
} while (false)

int main(){
    mesh_library resources;
    CHECK(!resources.find(0) && !resources.find(1));
    CHECK(resources.add({}, {}) == invalid_mesh_id);
    obj_mesh_data data;
    data.geometry.append_quad(vertex(point3(0,0,0)), vertex(point3(1,0,0)),
                              vertex(point3(1,1,0)), vertex(point3(0,1,0)));
    CHECK(resources.add(data, {obj_material{}}) == invalid_mesh_id);
    CHECK(resources.materials().empty());
    data.triangle_material_ids = {0, -1};
    const auto first = resources.add(data, {obj_material{}});
    const auto second = resources.add(data, {obj_material{}});
    CHECK(first && second && first != second);
    CHECK(resources.size() == 2 && resources.materials().size() == 2);
    CHECK(resources.find(first)->triangle_material_ids[0] == 0);
    CHECK(resources.find(second)->triangle_material_ids[0] == 1);
    CHECK(resources.find(second)->triangle_material_ids[1] == -1);
    CHECK(!resources.find(3));
    data.geometry.indices[0] = 100;
    CHECK(!resources.add(data, {}));
    CHECK(resources.find(first)->geometry.indices[0] == 0);
    return 0;
}
