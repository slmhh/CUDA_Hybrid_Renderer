cmake_minimum_required(VERSION 3.22)

# 默认面向开发机的 RTX 3060。可在首次配置时用 -DCMAKE_CUDA_ARCHITECTURES=... 覆盖。
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA target architectures")
project(CUDA_Hybrid_Render LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)
find_package(glfw3 REQUIRED)
include(CTest)

# 共享实现按模块编译。两个第三方实现宏各自只在一个翻译单元中定义。
add_library(asset_loader STATIC
    src/loading/obj_loader.cpp
    src/loading/texture_library.cpp
    src/loading/image_loader.cpp
    src/loading/stb_image_impl.cpp
    src/loading/tinyobj_impl.cpp)
add_library(bvh STATIC src/acceleration/bvh_builder.cu)
add_library(path_tracer STATIC src/rendering/path_tracer/renderer.cu)
target_link_libraries(path_tracer PUBLIC bvh)

add_library(window STATIC src/platform/gl_window.cpp src/core/input.cpp)
target_link_libraries(window PUBLIC glfw GLEW::GLEW OpenGL::GL)

# Dear ImGui v1.91.9b。GLFW 处理平台输入，OpenGL3 提交绘制命令。
set(imgui_dir third_party/imgui)
add_library(imgui STATIC
    ${imgui_dir}/imgui.cpp
    ${imgui_dir}/imgui_draw.cpp
    ${imgui_dir}/imgui_tables.cpp
    ${imgui_dir}/imgui_widgets.cpp
    ${imgui_dir}/backends/imgui_impl_glfw.cpp
    ${imgui_dir}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui PUBLIC ${imgui_dir})
target_link_libraries(imgui PRIVATE glfw OpenGL::GL ${CMAKE_DL_LIBS})
add_library(editor_ui STATIC
    src/editor/editor_ui.cpp
    src/editor/hierarchy_panel.cpp
    src/editor/inspector_panel.cpp)
target_link_libraries(editor_ui PRIVATE imgui)
add_library(gl_passes STATIC
    src/rendering/rasterizer/raster_renderer.cpp
    src/rendering/display/post_process_pass.cpp)
target_link_libraries(gl_passes PUBLIC window)

# 源码中的模型和着色器路径以 examples/basic 为基准。生成物留在本次构建目录。
set(example_dir "${CMAKE_CURRENT_SOURCE_DIR}/examples/basic")
file(MAKE_DIRECTORY "${example_dir}/results")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
set(examples basic many_spheres triangle_hit triangle_mesh_path_trace
             nailong_obj_path_trace nailong_gl glfw_windows)
foreach(name IN LISTS examples)
    if(name STREQUAL "glfw_windows")
        add_executable(${name} examples/basic/glfw_windows.cpp)
    else()
        add_executable(${name} examples/basic/${name}.cu)
    endif()
endforeach()
# triangle_hit 的两条路径共用网格，即使关闭 CTest 也要编译。
target_sources(triangle_hit PRIVATE
    tests/integration/triangle_validation.cu
    tests/benchmarks/bvh.cu)
target_link_libraries(triangle_hit PRIVATE bvh)
target_link_libraries(many_spheres PRIVATE path_tracer)
target_link_libraries(triangle_mesh_path_trace PRIVATE path_tracer asset_loader)
target_link_libraries(nailong_obj_path_trace PRIVATE path_tracer asset_loader)
target_link_libraries(glfw_windows PRIVATE window)
target_link_libraries(nailong_gl PRIVATE path_tracer asset_loader gl_passes editor_ui)

# 使用目标路径启动，避免误运行旧脚本留下的同名程序。
add_custom_target(run
    COMMAND $<TARGET_FILE:nailong_gl>
    DEPENDS nailong_gl WORKING_DIRECTORY "${example_dir}" USES_TERMINAL VERBATIM)
add_custom_target(benchmark
    COMMAND $<TARGET_FILE:triangle_hit> --benchmark
    COMMAND $<TARGET_FILE:nailong_gl> --benchmark
    DEPENDS triangle_hit nailong_gl WORKING_DIRECTORY "${example_dir}" USES_TERMINAL VERBATIM)

if(BUILD_TESTING)
    find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests")
    # 按测试目的分组，文件扩展名决定使用 C++ 还是 CUDA 编译器。
    set(unit_sources
        test_math.cpp
        test_app_state.cpp
        test_path_trace_cache.cpp
        test_scene_objects.cpp
        test_transform.cpp
        test_scene_hierarchy.cpp
        test_world_transform.cpp
        test_transform_dirty.cpp
        test_normal_matrix.cpp
        test_normal_cache.cpp
        test_scene_revision.cpp
        test_mesh_object.cpp
        test_mesh_library.cu
        test_selection.cpp
        test_scene_light.cpp
        test_scene_camera.cu
        test_material.cu
        test_aabb.cu
        test_bvh.cu
        test_path_lighting.cu
        test_mesh_transform.cu
    )
    set(integration_sources test_window.cpp test_editor_ui.cpp test_scene.cu test_loader.cu
                            test_resources.cu test_instance_material.cu test_integrator.cu test_odr.cu)
    set(test_targets)
    foreach(group IN ITEMS unit integration)
        foreach(source IN LISTS ${group}_sources)
            get_filename_component(name ${source} NAME_WE)
            add_executable(${name} tests/${group}/${source})
            add_test(NAME ${name} COMMAND ${name} WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
            set_tests_properties(${name} PROPERTIES LABELS ${group})
            list(APPEND test_targets ${name})
        endforeach()
    endforeach()
    target_link_libraries(test_window PRIVATE gl_passes)
    target_link_libraries(test_editor_ui PRIVATE editor_ui imgui window)
    foreach(name IN ITEMS test_scene test_bvh test_path_lighting)
        target_link_libraries(${name} PRIVATE bvh)
    endforeach()
    foreach(name IN ITEMS test_loader test_resources test_instance_material)
        target_link_libraries(${name} PRIVATE bvh asset_loader)
    endforeach()
    target_link_libraries(test_integrator PRIVATE path_tracer)
    # ODR 测试需要两个独立的 .cu 文件来检查跨翻译单元的定义。
    target_sources(test_odr PRIVATE tests/integration/test_odr_peer.cu)
    target_link_libraries(test_odr PRIVATE path_tracer asset_loader)

    foreach(name IN LISTS examples)
        set(args --smoke)
        if(name STREQUAL "basic" OR name STREQUAL "triangle_hit")
            set(args "")
        endif()
        add_test(NAME smoke_${name} COMMAND ${name} ${args} WORKING_DIRECTORY "${example_dir}")
        set_tests_properties(smoke_${name} PROPERTIES LABELS smoke TIMEOUT 120)
    endforeach()
    # 单独运行图像测试时，CTest 也会先生成所需的五幅图，避免读取上次的结果。
    set_tests_properties(smoke_basic smoke_triangle_hit smoke_many_spheres
        smoke_triangle_mesh_path_trace smoke_nailong_obj_path_trace PROPERTIES FIXTURES_SETUP ppm)
    add_test(NAME test_images COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/test_images.py")
    set_tests_properties(test_images PROPERTIES LABELS images FIXTURES_REQUIRED ppm)

    # CTest 本身不编译。通过目标依赖确保测试前更新相关二进制文件。
    add_custom_target(unit
        COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure -L "^(unit|integration)$" -C $<CONFIG>
        DEPENDS ${test_targets} USES_TERMINAL VERBATIM)
    add_custom_target(check
        COMMAND "${CMAKE_CTEST_COMMAND}" --output-on-failure -C $<CONFIG>
        DEPENDS ${test_targets} ${examples} USES_TERMINAL VERBATIM)
endif()
