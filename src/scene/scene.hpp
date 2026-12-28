#pragma once

#include "material_library.hpp"
#include "scene_camera.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include <cstdint>
#include <unordered_map>

struct transform_update_stats{
    bool hierarchy_rebuilt = false;     // 本次是否重新构建场景树
    std::size_t visited_nodes = 0;      // 实际遍历的节点数量
    std::size_t local_recomputed = 0;   // 局部矩阵重新计算次数
    std::size_t world_recomputed = 0;   // 世界矩阵重新计算次数
    std::size_t normal_recomputed = 0;  // 法线矩阵计算尝试次数
    std::size_t normal_failed = 0;      // 本次计算失败的法线矩阵数量
};

class scene{
    math3d::vec3 raster_ambient_;
    scene_camera camera_;
    public:
        scene() : scene(scene_settings{}) {}
        explicit scene(const scene_settings& settings)
            : raster_ambient_(settings.raster_ambient), camera_(settings) {}
        scene_camera& active_camera() { return camera_; }
        const scene_camera& active_camera() const { return camera_; }

        // 一次更新世界矩阵，再为两个后端提取同一时刻的相机、灯光和版本号。
        bool prepare_frame(int width, int height, scene_frame& out){
            scene_frame next{};
            next.camera = camera_.snapshot(width,height);
            if(!next.camera.valid() || !update_world_transforms() || !world_light(next.light))
                return false;
            next.raster_ambient = raster_ambient_;
            next.scene_revision = revision();
            next.geometry_revision = geometry_revision_;
            out = next;
            return true;
        }

        object_id add_solid(
            std::string name,
            const solid_properties& solid,
            const transform& local_transform = transform{}
        ){
            scene_object object;

            object.name = std::move(name);
            object.local_transform_ = local_transform;
            object.solid = solid;
            return insert_object(std::move(object));
        }

        // 当前积分器只对一个球灯计算 NEE 和 MIS，拒绝第二盏灯。
        object_id add_light(std::string name, const light_properties& light,
                            const transform& local = transform{}){
            if(!light.valid()) return invalid_object_id;
            for(const auto& obj : objects_){
                if(obj.is_light()) return invalid_object_id;
            }
            scene_object obj;
            obj.name = std::move(name);
            obj.type_ = object_type::light;
            obj.light_ = light;
            obj.local_transform_ = local;
            return insert_object(std::move(obj));
        }

        bool set_light(object_id id, const light_properties& value){
            auto* obj = find_mutable(id);
            if(!obj || !obj->is_light() || !value.valid()) return false;
            const auto& old = obj->light_;
            if(old.type == value.type && same_vec3(old.color, value.color) &&
               old.intensity == value.intensity && old.radius == value.radius) return true;
            obj->light_ = value;
            mark_scene_changed();
            return true;
        }

        // 在世界矩阵更新后调用。非等比缩放与剪切会把球变成椭球。
        bool world_light(world_sphere_light& result) const {
            result = {};
            for(const auto& obj : objects_){
                if(!obj.is_light() || !obj.visible) continue;
                const auto& light = obj.light();
                const auto emission = light.color * light.intensity;
                if(same_vec3(emission, {})) return true;
                float scale = 0;
                if(!obj.has_valid_normal_matrix() ||
                   !extract_sphere_radius(obj.world_matrix(), scale)) return false;
                const world_sphere_light candidate{obj.world_position(), light.radius * scale, emission};
                const auto finite = [](const math3d::vec3& v){
                    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
                };
                if(!candidate.enabled() || !finite(candidate.center) ||
                   !finite(candidate.point_intensity())) return false;
                result = candidate;
                break;
            }
            return true;
        }

        object_id add_mesh(
            std::string name,
            mesh_id resource_id,
            const transform& local_transform = transform{}
        ){
            if(resource_id == invalid_mesh_id){
                return invalid_object_id;
            }
            scene_object object;
            object.name = std::move(name);
            object.type_ = object_type::mesh;
            object.mesh_id_ = resource_id;
            object.local_transform_ = local_transform;
            return insert_object(std::move(object));
        }

    private:
        // 统一维护对象索引、层级缓存和场景版本。
        object_id insert_object(scene_object object){
            const object_id id = next_id_++;
            object.id_ = id;
            const std::size_t index = objects_.size();
            objects_.push_back(std::move(object));

            try{
                id_to_index_.emplace(id,index);
            }
            catch(...){
                objects_.pop_back();
                throw;
            }
            mark_hierarchy_dirty();
            mark_scene_changed();
            return id;
        }
    public:
        const scene_object* find(object_id id) const {
            auto it = id_to_index_.find(id);
            if(it == id_to_index_.end()){
                return nullptr;
            }
            return &objects_[it->second];
        }
        bool set_parent(
            object_id child_id,
            object_id parent_id
        ){
            scene_object* child = find_mutable(child_id);
            if(child == nullptr){
                return false;
            }
            if(child_id == parent_id){
                return false;
            }
            if(child->parent_id_ == parent_id){
                return true;
            }

            if(parent_id == invalid_object_id){
                child->parent_id_ = invalid_object_id;
                mark_hierarchy_dirty();
                mark_scene_changed();
                return true;
            }

            if(find(parent_id) == nullptr){
                return false;
            }

            if(would_create_cycle(child_id,parent_id)){
                return false;
            }
            child->parent_id_ = parent_id;
            mark_hierarchy_dirty();
            mark_scene_changed();
            return true;
        }

        bool clear_parent(object_id child_id){
            return set_parent(child_id,invalid_object_id);
        }

        // 先序 DFS。回调返回 false 表示折叠该子树，遍历期间不要增删或换父节点。
        template<class Visitor>
        bool visit_hierarchy(Visitor&& visit){
            if(hierarchy_dirty_ && !update_world_transforms()) return false;
            const auto n = objects_.size();
            for(auto root : roots_){
                auto index = root;
                std::size_t depth = 0;
                while(true){
                    const scene_object& obj = objects_[index];
                    const auto child = first_child_[index];
                    if(visit(obj,depth,child != n) && child != n){
                        index = child;
                        ++depth;
                        continue;
                    }
                    // 沿父链回溯到第一个还有兄弟的节点，避免深树递归爆栈。
                    while(index != root && next_sibling_[index] == n){
                        index = id_to_index_.at(objects_[index].parent_id_);
                        --depth;
                    }
                    if(index == root) break;
                    index = next_sibling_[index];
                }
            }
            return true;
        }

        bool update_world_transforms(){
            last_update_stats_ = {};

            if(!transforms_dirty_ && !hierarchy_dirty_){
                return true;
            }

            const std::size_t n = objects_.size();
            const std::size_t invalid_index = n;

            const bool force_world_update = hierarchy_dirty_;

            if(hierarchy_dirty_){
                if(!rebuild_hierarchy()){
                    return false;
                }

                last_update_stats_.hierarchy_rebuilt = true;
            }

            traversal_stack_.clear();

            for(std::size_t root : roots_){
                traversal_stack_.push_back({
                    root,
                    invalid_index,
                    force_world_update
                });
            }

            while(!traversal_stack_.empty()){
                const traversal_entry entry = traversal_stack_.back();
                traversal_stack_.pop_back();

                const std::size_t u = entry.index;
                scene_object& object = objects_[u];

                last_update_stats_.visited_nodes++;

                const bool world_dirty = object.local_dirty_ || entry.parent_dirty;

                if(object.local_dirty_){
                    object.local_matrix_ = object.local_transform_.local_matrix();
                    object.local_dirty_ = false;
                    last_update_stats_.local_recomputed++;
                }

                if(world_dirty){
                    if(entry.parent_index == invalid_index){
                        object.world_matrix_ = object.local_matrix_;
                    }                
                    else{
                        const auto& parent_world = objects_[entry.parent_index].world_matrix_;
                        object.world_matrix_ = parent_world * object.local_matrix_;
                    }
                    last_update_stats_.world_recomputed++;
                    update_normal_matrix(object);
                }

                for(std::size_t v = first_child_[u];v != invalid_index;v = next_sibling_[v]){
                    traversal_stack_.push_back({
                        v,
                        u,
                        world_dirty
                    });
                }
            }

            if(last_update_stats_.visited_nodes != n){
                mark_hierarchy_dirty();
                mark_scene_changed();
                return false;
            }

            hierarchy_dirty_ = false;
            transforms_dirty_ = false;

            return true;
        }

        bool remove(object_id id){
            const auto it = id_to_index_.find(id);

            if(it == id_to_index_.end()){
                return false;
            }
            for(auto& object : objects_){
                if(object.parent_id_ == id){
                    object.parent_id_ = invalid_object_id;
                }
            }

            const std::size_t index = it->second;
            const std::size_t last = objects_.size() - 1;

            if(index != last){
                objects_[index] = std::move(objects_[last]);
                const object_id moved_id = objects_[index].id_;
                id_to_index_.at(moved_id) = index;
            }

            objects_.pop_back();
            id_to_index_.erase(it);
            materials_.overrides_.erase(id);

            mark_hierarchy_dirty();
            mark_scene_changed();
            return true;
        }
        const transform_update_stats& last_update_stats() const noexcept {
            return last_update_stats_;
        }
        const std::vector<scene_object>& objects() const {
            return objects_;
        }
        std::uint64_t revision() const noexcept {
            return revision_;
        }
        std::size_t size() const {
            return objects_.size();
        }
        bool empty() const {
            return objects_.empty();
        }
        bool set_local_transform(
            object_id id,
            const transform& value
        ){
            scene_object* object = find_mutable(id);

            if(object == nullptr){
                return false;
            }

            if(same_transform(object->local_transform_,value)){
                return true;
            }
            object->local_transform_ = value;

            mark_transform_dirty(*object);

            return true;
        }

        bool set_position(
            object_id id,
            const math3d::vec3& position
        ){
            scene_object* object = find_mutable(id);

            if(object == nullptr){
                return false;
            }
            if(same_vec3(
                object->local_transform_.position,
                position
            )){
                return true;
            }

            object->local_transform_.position = position;
            mark_transform_dirty(*object);
            return true;
        }

        bool set_rotation(
            object_id id,
            const math3d::vec3& rotation
        ){
            scene_object* object = find_mutable(id);

            if(object == nullptr){
                return false;
            }
            if(same_vec3(
                object->local_transform_.rotation,
                rotation
            )){
                return true;
            }

            object->local_transform_.rotation = rotation;
            mark_transform_dirty(*object);
            return true;
        }

        bool set_scale(
            object_id id,
            const math3d::vec3& scale
        ){
            scene_object* object = find_mutable(id);

            if(object == nullptr){
                return false;
            }
            if(same_vec3(
                object->local_transform_.scale,
                scale
            )){
                return true;
            }

            object->local_transform_.scale = scale;
            mark_transform_dirty(*object);
            return true;
        }

        // 设置对象是否参与渲染
        bool set_visible(object_id id,bool visible){
            scene_object* object = find_mutable(id);

            if(object == nullptr){
                return false;
            }

            if(object->visible == visible){
                return true;
            }

            object->visible = visible;

            mark_scene_changed();

            return true;
        }

        // 修改基本几何体的 PBR 材质参数
        const material_library& materials() const { return materials_; }

        // 保留原始材质，清除覆盖后可以重新使用各个面的贴图。
        bool set_material_override(object_id id, material_override value){
            const auto* obj = find(id);
            if(!obj || obj->is_light() || !value.valid()) return false;
            if(materials_.get(id) == value) return true;
            if(value.empty()) materials_.overrides_.erase(id);
            else materials_.overrides_.insert_or_assign(id,value);
            ++revision_;
            return true;
        }

        bool set_material(
            object_id id,
            const math3d::vec3& base_color,
            float roughness,
            float metallic
        ){
            scene_object* object = find_mutable(id);

            if(object == nullptr || !object->is_solid()){
                return false;
            }

            solid_properties& solid = object->solid;

            if(same_vec3(solid.base_color, base_color) &&
                solid.roughness == roughness &&
                solid.metallic == metallic){
                return true;
            }

            solid.base_color = base_color;
            solid.roughness = roughness;
            solid.metallic = metallic;
            ++revision_;

            return true;
        }

        // 修改对象名称
        bool rename(
            object_id id,
            std::string name
        ){
            scene_object* object = find_mutable(id);
            if(object == nullptr){
                return false;
            }

            object->name = std::move(name);
            return true;
        }

    private:
        std::vector<scene_object> objects_;
        std::unordered_map<object_id,std::size_t> id_to_index_;
        object_id next_id_ = 1;
        material_library materials_;
        std::uint64_t geometry_revision_ = 0;
        std::uint64_t revision_ = 0;

        std::vector<std::size_t> first_child_;
        std::vector<std::size_t> next_sibling_;
        std::vector<std::size_t> roots_;

        struct traversal_entry{
            std::size_t index;
            std::size_t parent_index;
            bool parent_dirty;
        };

        std::vector<traversal_entry> traversal_stack_;
        bool hierarchy_dirty_ = true;
        bool transforms_dirty_ = true;
        transform_update_stats last_update_stats_{};


        bool would_create_cycle(
            object_id child_id,
            object_id new_parent_id
        ){
            object_id current = new_parent_id;

            while(current != invalid_object_id){
                if(current == child_id){
                    return true;
                }
                const scene_object* object = find(current);
                if(object == nullptr){
                    return true;
                }

                current = object->parent_id_;
            }
            return false;
        }
        bool rebuild_hierarchy() {
            const std::size_t n = objects_.size();
            const std::size_t invalid_index = n;

            first_child_.assign(n,invalid_index);
            next_sibling_.assign(n,invalid_index);

            roots_.clear();
            roots_.reserve(n);

            traversal_stack_.reserve(n);

            for(std::size_t i = 0;i < n;i++){
                const scene_object& object = objects_[i];

                if(object.is_root()){
                    roots_.push_back(i);
                    continue;
                }

                const auto it = id_to_index_.find(object.parent_id_);

                if(it == id_to_index_.end()){
                    return false;
                }

                const std::size_t parent = it->second;

                next_sibling_[i] = first_child_[parent];
                first_child_[parent] = i;
            }

            return true;
        }
        void mark_hierarchy_dirty() noexcept {
            hierarchy_dirty_ = true;
            transforms_dirty_ = true;
        }
        void mark_transform_dirty(scene_object& object) noexcept {
            object.local_dirty_ = true;
            transforms_dirty_ = true;
            mark_scene_changed();
        }
        static bool same_vec3(
            const math3d::vec3& a,
            const math3d::vec3& b
        ) noexcept {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        static bool same_transform(
            const transform& a,
            const transform& b
        ) noexcept {
            return same_vec3(a.position,b.position)
                && same_vec3(a.rotation,b.rotation)
                && same_vec3(a.scale,b.scale);
        }
        void update_normal_matrix(scene_object& object) {
            last_update_stats_.normal_recomputed++;
            math3d::mat3 normal;
            // N = transpose(inverse(A))
            // A 为世界矩阵的 3×3 线性部分
            if(math3d::normal_matrix(object.world_matrix_,normal)){
                object.normal_matrix_ = normal;
            }
            else{
                // 清空旧缓存，避免继续使用错误的法线矩阵
                object.normal_matrix_.reset();
                last_update_stats_.normal_failed++;
            }
        }
        // 标记场景内容发生变化
        void mark_scene_changed() noexcept {
            revision_++;
            ++geometry_revision_;
        }

        scene_object* find_mutable(object_id id){
            const auto it = id_to_index_.find(id);
            if(it == id_to_index_.end()){
                return nullptr;
            }
            return &objects_[it->second];
        }
};
