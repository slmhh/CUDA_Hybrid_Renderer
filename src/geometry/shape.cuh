#ifndef SHAPE_CUH
#define SHAPE_CUH

#include"hitrecord.cuh"
#include"aabb.cuh"
#include"triangle.cuh"

// 形状枚举
enum ShapeType{
    SPHERE = 0,
    TRIANGLE = 1
};

// 形状数据
struct sphere_data{
    point3 center;
    float radius;
};

// tagged union封装
struct shape{
    ShapeType type;
    int material_index;
    union{
        sphere_data s;
        triangle tri;
    };
    __host__ __device__ shape() : type(SPHERE), material_index(0), s{} {}
};

// 击中函数
__host__ __device__ inline bool hit_sphere(const sphere_data& s,const ray& r,interval ray_t,hit_record& rec){
    vec3 cq = s.center - r.origin;
    float a = r.direction.length_squared();
    float h = dot(r.direction,cq);
    float c = cq.length_squared() - s.radius * s.radius;
    float delta = h * h - a * c;

    if(delta < 0){
        return false;
    }
    float sqrtd = sqrtf(delta);

    // 找到可接受范围内最接近相机的根
    float root = (h - sqrtd) / a;
    if(root <= ray_t.min || root >= ray_t.max){
        root = (h + sqrtd) / a;
        if(root <= ray_t.min || root >= ray_t.max){
            return false;
        }
    }

    // 记录结果
    rec.t = root;
    rec.p = r.at(rec.t);
    vec3 outward_normal = (rec.p - s.center) / s.radius;
    rec.set_face_normal(r,outward_normal);
    return true;
}

// 构造函数
// 球形构造函数
inline shape make_sphere(const point3& center,float radius,int mat_idx){
    shape sh;
    sh.type = SPHERE;
    sh.material_index = mat_idx;
    sh.s = {center,radius};
    return sh;
}

// 三角形构造函数
inline shape make_triangle(int i0,int i1,int i2,int mat_idx){
    shape sh;
    sh.type = TRIANGLE;
    sh.material_index = mat_idx;
    sh.tri = {i0,i1,i2,mat_idx};
    return sh;
}

// 统一入口
__host__ __device__ inline bool hit(const shape& sh,const point3* vertices,const ray& r,interval ray_t,hit_record& rec){
    bool result = false;
    switch(sh.type){
        case SPHERE:
            result = hit_sphere(sh.s,r,ray_t,rec);break;
        case TRIANGLE:
            result = hit_triangle(sh.tri,vertices,r,ray_t,rec);break;
        default: break;
    }
    if(result){
        rec.material_index = sh.material_index;
    }
    return result;
}

// 按图元类型返回包围盒
__host__ __device__ inline aabb shape_bbox(const shape& sh,const point3* vertices){
    switch(sh.type){
        case SPHERE:{
            const point3 radius_vec(sh.s.radius,sh.s.radius,sh.s.radius);
            return aabb(sh.s.center - radius_vec,sh.s.center + radius_vec);
        
        }
        case TRIANGLE:{
            return triangle_bbox(sh.tri,vertices);
        }
        default:
            return aabb();
    }
}

#endif