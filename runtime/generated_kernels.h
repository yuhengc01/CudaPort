#pragma once
// Makes Metal kernels out of C++ types: how the Thrust algorithms run any function on any type.
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda_runtime.h"

namespace cudaport {

// Adds a kernel to a file's Metal code, and returns its full name.
std::string add_kernel(const Module& module, const std::string& name, const std::string& code);

// Values one after another, each aligned as its type needs: the layout of a struct with these members.
// Types without data are left out, because Metal does not allow them in kernel arguments.
template <typename... Values>
struct Packed {
    static constexpr size_t end(size_t at, size_t size, size_t alignment) {
        return size ? (at + alignment - 1) / alignment * alignment + size : at;
    }
    template <typename T> static constexpr size_t size_of = std::is_empty_v<T> ? 0 : sizeof(T);
    static constexpr size_t total() {
        size_t at = 0;
        ((at = end(at, size_of<Values>, alignof(Values))), ...);
        return at;
    }
    alignas(Values...) unsigned char bytes[total()] = {};

    explicit Packed(const Values&... values) {
        size_t at = 0;
        ((at = end(at, size_of<Values>, alignof(Values)),
          std::memcpy(bytes + at - size_of<Values>, &values, size_of<Values>)), ...);
    }
};
template <> struct Packed<> {};

// A __device__ lambda. Tag, written by the translator, has its Metal code.
template <typename Tag, typename... Captures>
struct Lambda : Packed<Captures...> {
    using Packed<Captures...>::Packed;
};
template <typename Tag, typename... Captures>
Lambda<Tag, Captures...> make_lambda(const Captures&... captures) {
    static_assert(((!std::is_array_v<Captures> && std::is_trivially_copyable_v<Captures>) && ...),
                  "a __device__ lambda can only capture plain values and pointers");
    return Lambda<Tag, Captures...>(captures...);
}

// How a C++ type is written in Metal, and what has to be declared first.
template <typename T>
struct Metal {
    static std::string name() {
        static_assert(!std::is_reference_v<T>);
        std::string text = __PRETTY_FUNCTION__;  // Ends in "[T = the type]".
        text = text.substr(text.rfind("[T = ") + 5);
        text.pop_back();
        for (const auto& [from, to] : {std::pair<std::string, std::string>{"(anonymous namespace)::", ""},
                                       {"cudaport::SmallPair<cudaport::HalfBits>", "__half2"},
                                       {"cudaport::SmallPair<cudaport::BfloatBits>", "__nv_bfloat162"},
                                       {"cudaport::Small<cudaport::HalfBits>", "__half"},
                                       {"cudaport::Small<cudaport::BfloatBits>", "__nv_bfloat16"},
                                       {"long long", "long"}})
            for (size_t at; (at = text.find(from)) != std::string::npos;) text.replace(at, from.size(), to);
        return text;
    }
    static std::string declaration() { return ""; }
};
template <>
struct Metal<double> {
    static std::string name() { return "double_cuda"; }  // In double.metal.
    static std::string declaration() { return ""; }
};
template <>
struct Metal<const double> {
    static std::string name() { return "const double_cuda"; }
    static std::string declaration() { return ""; }
};
template <typename T>
struct Metal<T*> {
    static std::string name() {
        return std::is_pointer_v<T> ? Metal<T>::name() + " device*" : "device " + Metal<T>::name() + "*";
    }
    static std::string declaration() { return ""; }
};
template <typename T>
struct Metal<T* const> {
    static std::string name() { return Metal<T*>::name() + " const"; }
    static std::string declaration() { return ""; }
};
template <typename Tag, typename... Captures>
struct Metal<Lambda<Tag, Captures...>> {
    static std::string name() { return Tag::name; }
    static std::string declaration() {
        std::string fields;
        size_t i = 0;
        ((fields += Metal<Captures>::name() + " " + Tag::captures[i++] + "; "), ...);
        const std::string defined = name() + "_defined";
        return "#ifndef " + defined + "\n#define " + defined + "\nstruct " + name() + " { " + fields + Tag::code +
               "};\n#endif\n";
    }
};

// A template kernel, for the types and values that the program launches it with.
template <typename T>
struct Type {
    static std::string name() { return Metal<T>::name(); }
};
template <auto value>
struct Value {
    static std::string name() {
        using T = decltype(value);
        static_assert(std::is_integral_v<T> || std::is_enum_v<T>, "only types and whole numbers can be template arguments");
        if constexpr (std::is_enum_v<T>)
            return "(" + Metal<T>::name() + ")" + std::to_string((long long)value);
        else
            return "(" + Metal<std::remove_cv_t<T>>::name() + ")" + std::to_string(value);
    }
};
template <const Module& module, typename Tag, typename... Given>
struct Instance {
    static const char* add() {
        std::string given;
        ((given += (given.empty() ? "" : ", ") + Given::name()), ...);
        const std::string kernel = std::string(Tag::path) + "<" + given + ">";
        static const std::string unique = add_kernel(
            module, Tag::name, "template [[host_name(\"CUDAPORT_NAME\")]] kernel decltype(" + kernel + ") " + kernel + ";\n");
        return unique.c_str();
    }
    static inline const char* const registered = add();  // Before main, so that all kernels are compiled together.
};

// A kernel with the code and argument names in Body, for these argument types. In the code, i is the
// thread's number and <name>_t is an argument's type, or for a pointer the type it points to.
template <const Module& module, typename Body, typename... Arguments>
struct Generated {
    static const char* name() {
        static const std::string unique = add_kernel(module, Body::name, code());
        return unique.c_str();
    }
    static std::string code() {
        std::string declarations, fields, locals;
        size_t i = 0;
        (argument<Arguments>(Body::arguments[i++], declarations, fields, locals), ...);
        return declarations + "struct CUDAPORT_ARGUMENTS { " + fields + "};\n" +
               "kernel void CUDAPORT_KERNEL(constant CUDAPORT_ARGUMENTS& args [[buffer(0)]], "
               "uint cudaport_i [[thread_position_in_grid]], constant uint* cudaport_part [[buffer(2)]]) {\n"
               "uint i = cudaport_part[0] + cudaport_i;\n" + locals + Body::code + "}\n";
    }
    template <typename T>
    static void argument(const std::string& name, std::string& declarations, std::string& fields, std::string& locals) {
        const std::string type = Metal<T>::name();
        declarations += Metal<T>::declaration();
        const bool list = std::is_pointer_v<std::remove_pointer_t<T>>;  // Metal takes no pointers to pointers.
        if (!std::is_empty_v<T>) fields += (list ? "ulong" : type) + " " + name + "; ";
        locals += type + " " + name + (std::is_empty_v<T> ? "{};" : " = (" + type + ")args." + name + ";") + " typedef " +
                  Metal<std::remove_cv_t<std::remove_pointer_t<T>>>::name() + " " + name + "_t;\n";
    }
    static inline const char* const registered = name();  // Before main, so that all kernels are compiled together.
};

// Kernels that run one after another, and the memory they need meanwhile.
template <const Module& module>
class Batch {
public:
    Batch() = default;
    Batch(const Batch&) = delete;
    ~Batch() {
        for (void* memory : scratch_) cudaFree(memory);
    }
    template <typename T>
    T* scratch(size_t count) {
        T* memory = nullptr;
        check(cudaMalloc(&memory, count * sizeof(T)));
        scratch_.push_back(memory);
        return memory;
    }
    template <typename Body, typename... Arguments>
    void add(size_t threads, const Arguments&... arguments) {
        static_assert((std::is_trivially_copyable_v<Arguments> && ...), "GPU algorithms need plain values and functions");
        (void)Generated<module, Body, Arguments...>::registered;
        const Packed<Arguments...> packed(arguments...);
        steps_.push_back({Generated<module, Body, Arguments...>::name(),
                          std::string(reinterpret_cast<const char*>(&packed), sizeof packed), (unsigned int)threads});
    }
    void run() {
        std::vector<Step> steps;
        for (const Saved& s : steps_) steps.push_back({s.kernel, s.arguments.data(), s.arguments.size(), s.threads, 0});
        check(cudaport::run(module, steps.data(), steps.size()));
    }

private:
    struct Saved {
        const char* kernel;
        std::string arguments;
        unsigned int threads;
    };
    static void check(cudaError_t error) {
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
    std::vector<void*> scratch_;
    std::vector<Saved> steps_;
};

}  // namespace cudaport
