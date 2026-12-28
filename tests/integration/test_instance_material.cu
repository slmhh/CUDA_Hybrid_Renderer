#include "../../src/scene/trace_scene.cuh"
#include "../../src/editor/object_controls.hpp"
#include "../../src/rendering/path_tracer/path_trace_cache.hpp"
#include <limits>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr,"Line %d: %s failed (%s)\n",__LINE__,#expr,error.c_str()); \
    return 1; \
} } while(false)

int main(){
    std::string warning, error;
    mesh_library assets;
    const auto cube = assets.load("assets/models/test_cube.obj",{},warning,error);
    CHECK(cube);
    scene world;
    const auto a = world.add_mesh("first",cube);
    const auto b = world.add_mesh("second",cube);
    CHECK(world.set_position(b,{3,0,0}));
    trace_request q{};
    CHECK(world.prepare_frame(640,360,q.frame));
    path_trace_cache cache;
    trace_scene tracer(assets,world);
    CHECK(tracer.rebuild(q.frame.light,error));
    cache.scene_uploaded(q.frame);
    cache.image_uploaded(q);
    const auto initial = tracer.view();
    // 两个实例，每个实例两个材质槽，底色图片共享。
    CHECK(initial.material_count == 4);
    material slots[4];
    auto read = [&](){
        const auto v = tracer.view();
        return v.objects == initial.objects && v.vertices == initial.vertices &&
               v.bvh_nodes == initial.bvh_nodes && v.materials == initial.materials &&
               cudaMemcpy(slots,v.materials,sizeof(slots),cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    CHECK(read());
    const int i = slots[0].image_pixels ? 0 : 1;
    const auto pixels = slots[i].image_pixels;
    CHECK(pixels && pixels == slots[i+2].image_pixels);
    const float original = slots[i].roughness;
    material_override edit{std::nullopt,0.18f,0.0f};
    CHECK(world.set_material_override(b,edit));
    const auto revision = world.revision();
    CHECK(world.set_material_override(b,edit));
    CHECK(!world.set_material_override(a,{std::nullopt,-1.0f,0.0f}));
    CHECK(!world.set_material_override(a,{std::nullopt,std::numeric_limits<float>::quiet_NaN(),0.0f}));
    CHECK(world.revision() == revision && world.materials().size() == 1);
    CHECK(world.prepare_frame(640,360,q.frame));
    CHECK(cache.decide(q) == trace_action::update_materials);
    CHECK(tracer.update_materials(error) && read());
    CHECK(slots[i].roughness == original && slots[i+2].image_pixels == pixels);
    CHECK(slots[2].roughness == 0.18f && slots[3].roughness == 0.18f);
    CHECK(slots[2].metallic == 0 && slots[3].metallic == 0);

    object_controls editor(world,b);
    auto press = [&](key_code key){
        input_frame frame{};
        frame.keys_pressed[to_index(key)] = true;
        editor.update(world,frame,0);
    };
    press(key_code::C);
    CHECK(tracer.update_materials(error) && read());
    CHECK(!slots[i+2].use_image_texture && !slots[i+2].image_pixels && slots[i].image_pixels == pixels);
    press(key_code::U);
    CHECK(tracer.update_materials(error) && read());
    CHECK(slots[i+2].image_pixels == pixels && slots[i+2].roughness == original);
    press(key_code::R);
    CHECK(world.materials().get(b) == edit);
    CHECK(world.remove(b) && world.materials().size() == 0);
    CHECK(world.prepare_frame(640,360,q.frame));
    CHECK(cache.decide(q) == trace_action::rebuild);
    return 0;
}
