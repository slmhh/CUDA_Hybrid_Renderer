#include "../../src/editor/object_controls.hpp"
#include <cstdio>
#include <limits>

#define CHECK(expr) do { \
    if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } \
} while (false)

int main(){
    scene world;
    world_sphere_light light;
    CHECK(world.world_light(light) && !light.enabled());
    light_properties props;
    props.radius = 0;
    CHECK(!world.add_light("Bad",props) && world.revision() == 0);
    props.radius = 0.5f;
    props.color = {1,0.5f,0};
    transform local;
    local.position = {1,2,0};
    const auto id = world.add_light("Lamp",props,local);
    CHECK(id && world.find(id)->is_light());
    CHECK(!world.add_light("Duplicate",props));
    CHECK(!world.set_material(id,{1,1,1},1,0));
    CHECK(world.set_light(id,props) && world.revision() == 1);
    CHECK(world.update_world_transforms() && world.world_light(light));
    CHECK(light.enabled() && light.radius == 0.5f);
    CHECK(light.emission.x == 4 && light.emission.y == 2 && light.emission.z == 0);
    CHECK(std::abs(light.point_intensity().x - 3.14159265f) < 1e-5f);

    transform parent;
    parent.position = {3,0,0};
    parent.scale = {2,2,2};
    parent.rotation.y = math3d::radians(90);
    const auto root = world.add_mesh("Parent",1,parent);
    CHECK(!world.set_light(root,props));
    CHECK(world.set_parent(id,root));
    CHECK(world.update_world_transforms() && world.world_light(light));
    CHECK(std::abs(light.center.x - 3) < 1e-5f && light.center.y == 4);
    CHECK(std::abs(light.center.z + 2) < 1e-5f && light.radius == 1);
    CHECK(std::abs(light.point_intensity().x - 12.5663706f) < 1e-5f);
    CHECK(world.set_scale(root,{1,2,1}));
    CHECK(world.update_world_transforms() && !world.world_light(light));
    CHECK(world.remove(root) && world.update_world_transforms());
    const auto revision = world.revision();
    auto invalid = props;
    invalid.intensity = -1;
    CHECK(!world.set_light(id,invalid));
    invalid = props;
    invalid.color.x = std::numeric_limits<float>::quiet_NaN();
    CHECK(!world.set_light(id,invalid) && world.revision() == revision);

    object_controls controls(world,id);
    input_frame f{};
    f.keys_down[to_index(key_code::Q)] = true;
    f.keys_down[to_index(key_code::RIGHT)] = true;
    f.keys_pressed[to_index(key_code::RIGHT_BRACKET)] = true;
    controls.update(world,f,1);
    CHECK(world.update_world_transforms() && world.world_light(light));
    CHECK(light.center.y == 4 && light.radius == 1);
    CHECK(std::abs(light.emission.x - 4 * std::sqrt(2.f)) < 1e-5f);
    f = {};
    f.keys_pressed[to_index(key_code::H)] = true;
    controls.update(world,f,1);
    CHECK(world.world_light(light) && !light.enabled());
    controls.reset(world);
    CHECK(world.update_world_transforms() && world.world_light(light));
    CHECK(light.radius == 0.5f && light.emission.x == 4 && light.center.y == 2);
    props.intensity = 0;
    CHECK(world.set_light(id,props) && world.world_light(light) && !light.enabled());
    CHECK(world.remove(id) && world.add_light("New lamp",{}));
    return 0;
}
