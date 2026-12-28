#include"input.hpp"

#include<GLFW/glfw3.h>

input* input::from_window(GLFWwindow* window){
    return static_cast<input*>(glfwGetWindowUserPointer(window));
}

void input::attach(GLFWwindow* window){
    glfwSetWindowUserPointer(window,this);
    glfwSetMouseButtonCallback(window,&input::on_mouse_button);
    glfwSetCursorPosCallback(window,&input::on_cursor_position);
    glfwSetScrollCallback(window,&input::on_scroll);
    glfwSetKeyCallback(window,&input::on_key);
}

input_frame input::consume_frame(){
    input_frame frame;

    frame.mouse_down = mouse_down_;
    frame.mouse_pressed = mouse_pressed_;

    frame.cursor_x = cursor_x_;
    frame.cursor_y = cursor_y_;
    frame.cursor_dx = pending_cursor_dx_;
    frame.cursor_dy = pending_cursor_dy_;

    frame.scroll_dx = pending_scroll_dx_;
    frame.scroll_dy = pending_scroll_dy_;

    frame.keys_down = keys_down_;
    frame.keys_pressed = keys_pressed_;

    pending_cursor_dx_ = 0.0;
    pending_cursor_dy_ = 0.0;
    pending_scroll_dx_ = 0.0;
    pending_scroll_dy_ = 0.0;

    mouse_pressed_.fill(false);
    keys_pressed_.fill(false);

    return frame;
}

void input::on_mouse_button(
    GLFWwindow* window,
    int button,
    int action,
    int mods
){
    input* self = from_window(window);
    if(self != nullptr){
        self->handle_mouse_button(button,action);
    }
}

void input::on_cursor_position(GLFWwindow* window,double x,double y){
    input* self = from_window(window);
    if(self != nullptr){
        self->handle_cursor_position(x,y);
    }
}

void input::on_scroll(GLFWwindow* window,double xoffset,double yoffset){
    input* self = from_window(window);
    if(self != nullptr){
        self->pending_scroll_dx_ += xoffset;
        self->pending_scroll_dy_ += yoffset;
    }
}

void input::on_key(
    GLFWwindow* window,
    int key,
    int scancode,
    int action,
    int mods
){
    input* self = from_window(window);
    if(self != nullptr){
        self->handle_key(key,action);
    }
}

void input::handle_mouse_button(int glfw_button,int action){
    mouse_button mapped{};
    if(!map_mouse_button(glfw_button,mapped)){
        return;
    }

    const size_t index = to_index(mapped);
    const bool pressed = (action == GLFW_PRESS);

    mouse_down_[index] = pressed;
    if(pressed){
        mouse_pressed_[index] = true;
    }
}

void input::handle_cursor_position(double x,double y){
    cursor_x_ = x;
    cursor_y_ = y;

    if(!has_last_cursor_){
        last_cursor_x_ = x;
        last_cursor_y_ = y;
        has_last_cursor_ = true;
        return;
    }

    pending_cursor_dx_ += x - last_cursor_x_;
    pending_cursor_dy_ += y - last_cursor_y_;

    last_cursor_x_ = x;
    last_cursor_y_ = y;
}

void input::handle_key(int glfw_key,int action){
    key_code mapped{};
    if(!map_key(glfw_key,mapped)){
        return;
    }

    const size_t index = to_index(mapped);

    if(action == GLFW_PRESS){
        keys_down_[index] = true;
        keys_pressed_[index] = true;
    }
    else if(action == GLFW_RELEASE){
        keys_down_[index] = false;
    }
}

bool input::map_mouse_button(int glfw_button,mouse_button& out){
    switch(glfw_button){
        case GLFW_MOUSE_BUTTON_LEFT:
            out = mouse_button::LEFT;
            return true;
        case GLFW_MOUSE_BUTTON_RIGHT:
            out = mouse_button::RIGHT;
            return true;
        case GLFW_MOUSE_BUTTON_MIDDLE:
            out = mouse_button::MIDDLE;
            return true;
        default:
            return false;
    }
    return false;
}

bool input::map_key(int glfw_key,key_code& out){
    switch(glfw_key){
        case GLFW_KEY_ESCAPE:   out = key_code::ESCAPE; return true;
        case GLFW_KEY_F1:       out = key_code::F1;     return true;
        case GLFW_KEY_Q:        out = key_code::Q;      return true;
        case GLFW_KEY_W:        out = key_code::W;      return true;
        case GLFW_KEY_E:        out = key_code::E;      return true;
        case GLFW_KEY_A:        out = key_code::A;      return true;
        case GLFW_KEY_S:        out = key_code::S;      return true;
        case GLFW_KEY_D:        out = key_code::D;      return true;
        case GLFW_KEY_R:        out = key_code::R;      return true;
        case GLFW_KEY_T:        out = key_code::T;      return true;
        case GLFW_KEY_V:        out = key_code::V;      return true;
        case GLFW_KEY_M:        out = key_code::M;      return true;
        case GLFW_KEY_P:        out = key_code::P;      return true;
        case GLFW_KEY_B:        out = key_code::B;      return true;
        case GLFW_KEY_TAB:      out = key_code::TAB;    return true;
        case GLFW_KEY_Z:        out = key_code::Z;      return true;
        case GLFW_KEY_X:        out = key_code::X;      return true;
        case GLFW_KEY_C:        out = key_code::C;      return true;
        case GLFW_KEY_J:        out = key_code::J;      return true;
        case GLFW_KEY_K:        out = key_code::K;      return true;
        case GLFW_KEY_N:        out = key_code::N;      return true;
        case GLFW_KEY_L:        out = key_code::L;      return true;
        case GLFW_KEY_U:        out = key_code::U;      return true;
        case GLFW_KEY_H:        out = key_code::H;      return true;
        case GLFW_KEY_LEFT_BRACKET:  out = key_code::LEFT_BRACKET;  return true;
        case GLFW_KEY_RIGHT_BRACKET: out = key_code::RIGHT_BRACKET; return true;
        case GLFW_KEY_0:        out = key_code::NUM_0;  return true;
        case GLFW_KEY_1:        out = key_code::NUM_1;  return true;
        case GLFW_KEY_2:        out = key_code::NUM_2;  return true;
        case GLFW_KEY_3:        out = key_code::NUM_3;  return true;
        case GLFW_KEY_4:        out = key_code::NUM_4;  return true;
        case GLFW_KEY_5:        out = key_code::NUM_5;  return true;
        case GLFW_KEY_6:        out = key_code::NUM_6;  return true;
        case GLFW_KEY_UP:       out = key_code::UP;     return true;
        case GLFW_KEY_DOWN:     out = key_code::DOWN;   return true;
        case GLFW_KEY_LEFT:     out = key_code::LEFT;   return true;
        case GLFW_KEY_RIGHT:    out = key_code::RIGHT;  return true;
        default:                return false;
    }
}
