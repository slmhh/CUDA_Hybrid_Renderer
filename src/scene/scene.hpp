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
};