#pragma once

#include "scene_object.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

class scene{
    public:
        object_id add_solid(
            std::string name,
            const solid_properties& solid,
            const transform& local_transform = transform{}
        ){
            scene_object object;

            object.id = next_id_++;
            object.name = std::move(name);
            object.local_transform = local_transform;
            object.solid = solid;

            const object_id id = object.id;
            objects_.push_back(std::move(object));

            return id;
        }

        scene_object* find(object_id id){
            auto it = find_iterator(objects_,id);
            return it == objects_.end() ? nullptr : &(*it);
        }
        const scene_object* find(object_id id) const {
            auto it = find_iterator(objects_,id);
            return it == objects_.end() ? nullptr : &(*it);
        }
        bool remove(object_id id){
            auto it = find_iterator(objects_,id);
            if(it == objects_.end()){
                return false;
            }
            objects_.erase(it);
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
        object_id next_id_ = 1;

        template<typename Container>
        static auto find_iterator(Container& objects,object_id id) -> decltype(objects.begin()) {
            return std::find_if(
                objects.begin(),
                objects.end(),
                [id](const scene_object& object){
                    return object.id == id;
                }
            );
        }
};