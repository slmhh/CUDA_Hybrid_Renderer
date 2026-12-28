#pragma once

class scene;
struct scene_object;

// 选择为空时保留面板，提示从 Hierarchy 选择对象。
void draw_inspector_panel(scene& world, const scene_object* selected);
