#ifndef AABB_CUH
#define AABB_CUH

#include "interval.cuh"
#include "ray.cuh"
#include <cmath>

struct aabb{
    interval x,y,z;
    __host__ __device__ aabb(){} // 默认的AABB是空的，因为区间默认是空的。
    __host__ __device__ aabb(const interval& ix,const interval& iy,const interval& iz)
    : x(ix),y(iy),z(iz){
        pad_to_minimums();
    }

    __host__ __device__ aabb(const point3& a,const point3& b){
        // 将两个点a和b视为包围盒的极值，这样我们不需要特定的最小/最大坐标顺序。
        x = interval(fmin(a.x,b.x),fmax(a.x,b.x));
        y = interval(fmin(a.y,b.y),fmax(a.y,b.y));
        z = interval(fmin(a.z,b.z),fmax(a.z,b.z));
        pad_to_minimums();
    }

    __host__ __device__ aabb(const aabb& box0,const aabb& box1){
        x = interval(box0.x,box1.x);
        y = interval(box0.y,box1.y);
        z = interval(box0.z,box1.z);
    }

    __host__ __device__ const interval& axis(int n) const{
        if(n == 1) return y;
        if(n == 2) return z;
        return x;
    }

    __host__ __device__ bool hit(const ray& r,interval ray_t) const {
        if(ray_t.min > ray_t.max){
            return false;
        }

        for(int a = 0;a < 3;a++){
            const interval& slab = axis(a);
            const float origin = r.origin[a];
            const float direction = r.direction[a];

            if(slab.min > slab.max){
                return false;
            }

            if(direction == 0.0f){
                if(!slab.contains(origin)){
                    return false;
                }
                continue;
            }

            float t_near = (slab.min - origin) / direction;
            float t_far  = (slab.max - origin) / direction;

            if(t_near > t_far){
                const float tmp = t_near;
                t_near = t_far;
                t_far  = tmp;    
            }

            ray_t.min = fmaxf(ray_t.min,t_near);
            ray_t.max = fminf(ray_t.max,t_far);

            if(ray_t.max < ray_t.min){
                return false;
            }
        }
        return true;
    }

    __host__ __device__ int longest_axis() const{
        // 返回边界框的最长轴的索引。
        if(x.size() > y.size()){
            return x.size() > z.size() ? 0 : 2;
        }
        return y.size() > z.size() ? 1 : 2;
    }

    __host__ __device__ float surface_area() const {
        float dx = x.size();
        float dy = y.size();
        float dz = z.size();
        return 2.0f * (dx * dy + dy * dz + dz * dx);
    }

    static const aabb empty,universe;
    __host__ __device__ void pad_to_minimums(){
        // 调整AABB，使得没有一边比某个delta更窄，如果需要的话进行填充。
        float delta = 0.0001;
        if(x.size() < delta) x = x.expand(delta);
        if(y.size() < delta) y = y.expand(delta);
        if(z.size() < delta) z = z.expand(delta);
    }
};

inline const aabb aabb::empty = aabb(interval::empty,interval::empty,interval::empty);
inline const aabb aabb::universe = aabb(interval::universe,interval::universe,interval::universe);
#endif