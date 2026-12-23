#include "obj_loader.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <utility>

namespace{
    namespace fs = std::filesystem;

    // 纹理路径相对于各自的 MTL 文件，允许 OBJ 与 MTL 分处不同目录
    class mtl_reader final : public tinyobj::MaterialReader{
        private:
            fs::path directory_;
        public:
            std::vector<fs::path> roots;
            explicit mtl_reader(fs::path directory) : directory_(std::move(directory)){}

            bool operator()(const std::string& file,
                            std::vector<tinyobj::material_t>* materials,
                            std::map<std::string,int>* ids,
                            std::string* warning,
                            std::string* error
            ) override{
                const auto path = directory_ / file;
                std::ifstream input(path);
                if(!input){
                    if(warning){
                        *warning += "Missing MTL: " + path.string() + "\n";
                    }
                    return false;
                }
                std::vector<bool> has_pr;
                std::string line;
                while(std::getline(input,line)){
                    std::istringstream fields(line);
                    std::string key;
                    fields >> key;
                    if(key == "newmtl"){
                        has_pr.push_back(false);
                    }
                    if(key == "Pr" && !has_pr.empty()){
                        has_pr.back() = true;
                    }
                }
                input.clear();
                input.seekg(0);
                const auto first = materials->size();
                tinyobj::LoadMtl(ids,materials,&input,warning,error);
                for(auto i = first;i < materials->size();i++){
                    roots.push_back(path.parent_path());
                    if(i - first < has_pr.size() && !has_pr[i - first]){
                        (*materials)[i].roughness = 0.6f;
                    }
                }
                return !error || error->empty();
            }
    };

    // 缓存只在本次导入期间存在，材质通过 shared_ptr 延长像素寿命
    using image_ref = std::shared_ptr<const image_data>;
    using image_cache = std::map<fs::path,image_ref>;
    bool read_map(image_cache& cache,
                const fs::path& root,
                const std::string& file,
                image_ref& out,
                std::string& error
    ){
        if(file.empty()){
            return true;
        }
        const auto path = (root / file).lexically_normal();
        auto& entry = cache[path];
        if(!entry){
            auto image = std::make_shared<image_data>();
            if(!load_rgba_image(path.string(),*image,error)){
                return false;
            }
            entry = std::move(image);
        }
        out = entry;
        return true;
    }
} // namespace

bool load_obj_source(const std::string& path,
                    obj_mesh_source& output,
                    std::string& warning,
                    std::string& error,
                    mtl_mapping mapping
){
    warning.clear();
    error.clear();
    std::ifstream input(path);
    if(!input){
        error = "Cannot open OBJ: " + path;
        return false;
    }
    obj_mesh_source next;
    std::vector<tinyobj::material_t> raw;
    mtl_reader reader(fs::path(path).parent_path());
    if(!tinyobj::LoadObj(&next.attrib,
                        &next.shapes,
                        &raw,
                        &warning,
                        &error,
                        &input,
                        &reader,
                        true) ||
        !error.empty()){
        return false;
    }
    if(next.attrib.vertices.empty() || reader.roots.size() != raw.size()){
        error = "Missing positions or inconsistent MTL sources: " + path;
        return false;
    }

    image_cache cache;
    for(std::size_t i = 0;i < raw.size();i++){
        const auto& src = raw[i];
        const auto& directory = reader.roots[i];
        obj_material mat;
        mat.name = src.name;
        std::copy_n(src.diffuse,3,mat.base_color.begin());
        mat.roughness = std::clamp(float(src.roughness),0.0f,1.0f);
        mat.metallic = std::clamp(float(src.metallic),0.0f,1.0f);
        auto rough = src.roughness_texname;
        auto metal = src.metallic_texname;
        if(mapping == mtl_mapping::legacy_ns_reflection){
            if(rough.empty()){
                rough = src.specular_highlight_texname;
            }
            if(metal.empty()){
                metal = src.reflection_texname;
            }
            const auto legacy = src.unknown_parameter.find("map_refl");
            if(metal.empty() && legacy != src.unknown_parameter.end()){
                metal = legacy->second;
            }
        }
        if(!read_map(cache,directory,src.diffuse_texname,mat.base_image,error) ||
            !read_map(cache,directory,rough,mat.roughness_image,error) ||
            !read_map(cache,directory,metal,mat.metallic_image,error)){
                return false;
        }
        next.materials.push_back(std::move(mat));
    }
    // 所有引用的图片解码成功后，才替换上一次导入结果
    output = std::move(next);
    return true;
}
