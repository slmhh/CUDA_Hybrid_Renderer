#pragma once

#include "scene_object.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include <unordered_map>

class scene{
    public:
        object_id add_solid(
            std::string name,
            const solid_properties& solid,
            const transform& local_transform = transform{}
        ){
            scene_object object;

            object.id_ = next_id_++;
            object.name = std::move(name);
            object.local_transform = local_transform;
            object.solid = solid;

            const object_id id = object.id_;
            const std::size_t index = objects_.size();
            objects_.push_back(std::move(object));

            try{
                id_to_index_.emplace(id,index);
            }
            catch(...){
                objects_.pop_back();
                throw;
            }

            return id;
        }

        scene_object* find(object_id id){
            auto it = id_to_index_.find(id);
            if(it == id_to_index_.end()){
                return nullptr;
            }
            return &objects_[it->second];
        }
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
            scene_object* child = find(child_id);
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
                return true;
            }

            if(find(parent_id) == nullptr){
                return false;
            }

            if(would_create_cycle(child_id,parent_id)){
                return false;
            }
            child->parent_id_ = parent_id;
            return true;
        }

        bool clear_parent(object_id child_id){
            return set_parent(child_id,invalid_object_id);
        }
        bool update_world_transforms(){
            const std::size_t n = objects_.size();
            const std::size_t invalid_index = n;
            
            std::vector<std::size_t> first_child;
            std::vector<std::size_t> next_sibling;
            std::vector<std::size_t> stack;

            if(!build_hierarchy(
                first_child,
                next_sibling,
                stack
            )){
                return false;
            }

            for(std::size_t root : stack){
                scene_object& object = objects_[root];
                object.world_matrix_ = object.local_transform.local_matrix();
            }

            std::size_t visited = 0;
            while(!stack.empty()){
                const std::size_t u = stack.back();
                stack.pop_back();
                visited++;

                const math3d::mat4& parent_world = objects_[u].world_matrix_;

                for(std::size_t v = first_child[u];v != invalid_index;v = next_sibling[v]){
                    scene_object& child = objects_[v];

                    child.world_matrix_ = parent_world * child.local_transform.local_matrix();

                    stack.push_back(v);
                }
            }
            return visited == n;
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

            return true;
        }
        const std::vector<scene_object>& objects() const {
            return objects_;
        }
        std::size_t size() const {
            return objects_.size();
        }
        bool empty() const {
            return objects_.empty();
        }

    private:
        std::vector<scene_object> objects_;
        std::unordered_map<object_id,std::size_t> id_to_index_;
        object_id next_id_ = 1;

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
        bool build_hierarchy(
            std::vector<std::size_t>& first_child,
            std::vector<std::size_t>& next_sibling,
            std::vector<std::size_t>& roots
        ) const {
            const std::size_t n = objects_.size();
            const std::size_t invalid_index = n;
            first_child.assign(n,invalid_index);
            next_sibling.assign(n,invalid_index);
            
            roots.clear();
            roots.reserve(n);

            for(std::size_t i = 0;i < n;i++){
                const scene_object& object = objects_[i];

                if(object.is_root()){
                    roots.push_back(i);
                    continue;
                }

                const auto it = id_to_index_.find(object.parent_id_);

                if(it == id_to_index_.end()){
                    return false;
                }

                const std::size_t parent = it->second;

                next_sibling[i] = first_child[parent];
                first_child[parent] = i;
            }
            return true;
        }
};