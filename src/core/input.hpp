#ifndef CORE_INPUT_HPP
#define CORE_INPUT_HPP

#include<array>
#include<cstddef>

struct GLFWwindow;

enum class key_code : size_t {
    ESCAPE,
    F1,
    R,
    W,
    A,
    S,
    D,
    Q,
    E,
    T,
    V,
    M,
    P,
    B,
    TAB,
    Z,
    X,
    H,
    C, J, K, N, L, U,
    LEFT_BRACKET,
    RIGHT_BRACKET,
    NUM_0,
    NUM_1,
    NUM_2,
    NUM_3,
    NUM_4,
    NUM_5,
    NUM_6,
    UP,
    DOWN,
    LEFT,
    RIGHT,
    count
};

enum class mouse_button : size_t {
    LEFT,
    RIGHT,
    MIDDLE,
    count
};

constexpr size_t key_count = static_cast<size_t>(key_code::count);
constexpr size_t mouse_button_count = static_cast<size_t>(mouse_button::count);

inline size_t to_index(key_code key){
    return static_cast<size_t>(key);
}

inline size_t to_index(mouse_button button){
    return static_cast<size_t>(button);
}

// 一帧输入快照
struct input_frame{
    std::array<bool,mouse_button_count> mouse_down{};
    std::array<bool,mouse_button_count> mouse_pressed{};

    double cursor_x = 0.0;
    double cursor_y = 0.0;
    double cursor_dx = 0.0; // 本帧光标位移，累计
    double cursor_dy = 0.0;
    double scroll_dx = 0.0;
    double scroll_dy = 0.0;

    std::array<bool,key_count> keys_down{};
    std::array<bool,key_count> keys_pressed{};

    bool is_mouse_down(mouse_button button) const {
        return mouse_down[to_index(button)];
    }

    bool was_mouse_pressed(mouse_button button) const {
        return mouse_pressed[to_index(button)];
    }

    bool is_key_down(key_code key) const {
        return keys_down[to_index(key)];
    }

    bool was_key_pressed(key_code key) const {
        return keys_pressed[to_index(key)];
    }
};

// 采集窗口输入并整理成每帧快照
class input{
    public:
        input() = default;

        input(const input&) = delete;
        input& operator=(const input&) = delete;

        void attach(GLFWwindow* window);

        input_frame consume_frame();
    private:
        static input* from_window(GLFWwindow* window);

        static void on_mouse_button(
            GLFWwindow* window,
            int button,
            int action,
            int mods
        );

        static void on_cursor_position(
            GLFWwindow* window,
            double x,
            double y
        );

        static void on_scroll(
            GLFWwindow* window,
            double xoffset,
            double yoffset
        );

        static void on_key(
            GLFWwindow* window,
            int key,
            int scancode,
            int action,
            int mods
        );

        void handle_mouse_button(int button,int action);
        void handle_cursor_position(double x,double y);
        void handle_key(int key,int action);

        static bool map_mouse_button(int glfw_button,mouse_button& out);
        static bool map_key(int glfw_key,key_code& out);

        std::array<bool,mouse_button_count> mouse_down_{};
        std::array<bool,mouse_button_count> mouse_pressed_{};

        double cursor_x_ = 0.0;
        double cursor_y_ = 0.0;
        double last_cursor_x_ = 0.0;
        double last_cursor_y_ = 0.0;
        bool has_last_cursor_ = false;

        double pending_cursor_dx_ = 0.0;
        double pending_cursor_dy_ = 0.0;
        double pending_scroll_dx_ = 0.0;
        double pending_scroll_dy_ = 0.0;

        std::array<bool,key_count> keys_down_{};
        std::array<bool,key_count> keys_pressed_{};
};
#endif
