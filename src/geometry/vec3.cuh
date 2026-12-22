#ifndef VEC3_CUH
#define VEC3_CUH

#include "../gpu/cuda/random.cuh"
#include <cmath>

struct vec3{
    float x,y,z;
    __host__ __device__ vec3() : x(0),y(0),z(0){}
    __host__ __device__ vec3(float x,float y,float z):x(x),y(y),z(z){} 
    
    __host__ __device__ float& operator[](int idx){
        return idx == 0 ? x : (idx == 1 ? y : z);
    }
    __host__ __device__ float operator[](int idx) const {
        return idx == 0 ? x : (idx == 1 ? y : z);
    }
    __host__ __device__ vec3 operator-() const {return vec3(-x,-y,-z);}
    __host__ __device__ vec3& operator +=(const vec3& v){
        x += v.x;
        y += v.y;
        z += v.z;
        return *this;
    }

    __host__ __device__ vec3& operator *=(float t){
        x *= t;
        y *= t;
        z *= t;
        return *this;
    }

    __host__ __device__ vec3 & operator /= (float t){
        return *this *= (1.0f / t);
    }

    __host__ __device__ float length_squared() const {
        return x * x + y * y + z * z;
    }

    __host__ __device__ bool near_zero() const {
        float eps = 1e-8;
        return (std::fabs(x) < eps) && (std::fabs(y) < eps) && (std::fabs(z) < eps);
    }

    __host__ __device__ float length() const {
        return sqrtf(length_squared());
    }

    static vec3 random(){
        return vec3(random_float(),random_float(),random_float());
    }

    static vec3 random(float min,float max){
        return vec3(random_float(min,max),random_float(min,max),random_float(min,max));
    }

    __device__ static vec3 random(curandState* state){
        return vec3(random_float(state),random_float(state),random_float(state));
    }

    __device__ static vec3 random(curandState* state,float min,float max){
        return vec3(random_float(state,min,max),random_float(state,min,max),random_float(state,min,max));
    }
};

using point3 = vec3;

__host__ __device__ inline vec3 operator+(const vec3& u,const vec3& v){
    return vec3(u.x + v.x,u.y + v.y,u.z + v.z);
}

__host__ __device__ inline vec3 operator-(const vec3& u,const vec3& v){
    return vec3(u.x - v.x,u.y - v.y,u.z - v.z);
}

__host__ __device__ inline vec3 operator*(const vec3& u,const vec3& v){
    return vec3(u.x * v.x,u.y * v.y,u.z * v.z);
}

__host__ __device__ inline vec3 operator*(float t,const vec3& v){
    return vec3(t * v.x,t * v.y,t * v.z);
}

__host__ __device__ inline vec3 operator*(const vec3& v,float t){
    return t * v;
}

__host__ __device__ inline vec3 operator/(const vec3& v,float t){
    return (1 / t) * v;
}

__host__ __device__ inline float dot(const vec3& u,const vec3& v){
    return u.x * v.x + u.y * v.y + u.z * v.z;
}

__host__ __device__ inline vec3 cross(const vec3& u,const vec3& v){
    return vec3(u.y * v.z - u.z * v.y,
                u.z * v.x - u.x * v.z,
                u.x * v.y - u.y * v.x);
}

__host__ __device__ inline vec3 unit_vector(const vec3& v){
    return v / v.length();
}

inline vec3 random_in_unit_sphere(){
    while(true){
        vec3 p = vec3::random(-1,1);
        if(p.length_squared() < 1){
            return p;
        }
    }
}

inline vec3 random_unit_vector(){
    return unit_vector(random_in_unit_sphere());
}

inline vec3 random_on_hemisphere(const vec3& normal){
    vec3 on_unit_sphere = random_unit_vector();

    if(dot(on_unit_sphere,normal) > 0.0){ // 与法线在同一个半球
        return on_unit_sphere;
    }
    else{
        return -on_unit_sphere;
    }
}

inline vec3 random_in_unit_disk(){
    while(true){
        vec3 p = vec3(random_float(-1,1),random_float(-1,1),0);
        if(p.length_squared() < 1){
            return p;
        }
    }
}

__device__ inline vec3 random_in_unit_sphere(curandState* __restrict__ state){
    while(true){
        vec3 p = vec3::random(state,-1,1);
        if(p.length_squared() < 1){
            return p;
        }
    }
}

__device__ inline vec3 random_unit_vector(curandState* __restrict__ state){
    return unit_vector(random_in_unit_sphere(state));
}

__device__ inline vec3 random_on_hemisphere(curandState* __restrict__ state,const vec3& normal){
    vec3 on_unit_sphere = random_unit_vector(state);

    if(dot(on_unit_sphere,normal) > 0.0){ // 与法线在同一个半球
        return on_unit_sphere;
    }
    else{
        return -on_unit_sphere;
    }
}

__device__ inline vec3 random_in_unit_disk(curandState* __restrict__ state){
    while(true){
        vec3 p = vec3(random_float(state,-1,1),random_float(state,-1,1),0);
        if(p.length_squared() < 1){
            return p;
        }
    }
} 

__host__ __device__ inline vec3 reflect(const vec3& v,const vec3& n){
    return v - 2 * dot(v,n) * n;
}

__host__ __device__ inline vec3 refract(const vec3& uv,const vec3& n,float etai_over_etat){
    auto cos_theta = fminf(dot(-uv,n),1.0);
    vec3 r_out_perp = etai_over_etat * (uv + cos_theta * n);
    vec3 r_out_parallel = -sqrtf(fabsf(1.0 - r_out_perp.length_squared())) * n;
    return r_out_perp + r_out_parallel;
}
#endif