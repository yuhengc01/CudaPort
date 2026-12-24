"""Make random CUDA programs. Each calculates everything on the GPU and on the CPU from the same functions,
and prints every difference. The same number always gives the same program.

C++ leaves some things open, and there the two may differ without anything being wrong. The programs avoid them:
overflow of signed numbers, conversions that do not fit, division by zero for whole numbers, and a * b + c, which
may be rounded once or twice.
"""
import random

FUNCTIONS, INPUTS = 4, 2048
UNSIGNED = {"int": "unsigned int", "long long": "unsigned long long"}
BITS = {"int": 31, "unsigned int": 31, "long long": 63, "unsigned long long": 63, "short": 7, "unsigned char": 7}
SMALL = ("short", "unsigned char")
FLOATS = ("float", "double")
BOTH = "__host__ __device__ "


class Maker:
    def __init__(self, seed):
        self.random = random.Random(seed)
        self.doubles = self.chance(0.4)  # They make a program much slower.
        self.types = [*BITS, "float", *(["double"] if self.doubles else [])]
        self.scopes = []      # Lists of (text, type, whether it can be assigned).
        self.arrays = []      # Of 8 numbers: (name, type).
        self.helpers = []     # (name, result, parameter types, cost)
        self.changers = []    # Functions that change their first argument: (name, type, other type, cost)
        self.names = self.cost = 0
        self.repeats = 1      # How often the code being written will run.

    def chance(self, p):
        return self.random.random() < p

    def pick(self, choices):
        return self.random.choice(list(choices))

    def name(self, kind):
        self.names += 1
        return f"{kind}{self.names}"

    def variables(self, type, assignable=False):
        return [text for scope in self.scopes for text, t, can in scope if t == type and (can or not assignable)]

    # Expressions

    def literal(self, type):
        if type in FLOATS:
            number = self.pick(["0.0", "1.0", "0.5", "0.1", "3.0", "1e-3", "2.5e3", "16777216.0", "0.3333333333", "7.25", "123.456"])
            return number + ("f" if type == "float" else "")
        top = 2 ** BITS[type]
        number = self.pick([0, 1, 2, 3, 7, 10, 100, 127, top - 1, self.random.randrange(top), self.random.randrange(1000) % top])
        if type in SMALL:
            return f"({type}){number}"
        suffix = {"int": "", "unsigned int": "u", "long long": "ll", "unsigned long long": "ull"}[type]
        return f"({-number}{suffix})" if type in UNSIGNED and self.chance(0.3) else f"{number}{suffix}"

    def leaf(self, type):
        if type == "bool":
            other = self.pick(self.types)
            return f"({self.leaf(other)} {self.pick(['<', '>=', '!='])} {self.leaf(other)})"
        known = self.variables(type)
        if known and self.chance(0.6):
            return self.pick(known)
        others = [(text, t) for t in self.types if t != type for text in self.variables(t)]
        if others and self.chance(0.7):  # Otherwise too much would be x - x.
            return self.converted(type, *self.pick(others))
        arrays = [name for name, t in self.arrays if t == type]
        return f"{self.pick(arrays)}[{self.random.randrange(8)}]" if arrays and self.chance(0.5) else self.literal(type)

    def index(self, depth, last=7):
        return f"({self.whole('int', depth)}) & {last}"

    def convert(self, type, depth):
        other = self.pick([t for t in self.types if t != type])
        return self.converted(type, self.make(other, depth), other)

    @staticmethod
    def converted(type, value, other):
        if other in FLOATS and type not in FLOATS:  # Only numbers that fit.
            return f"({type})to_{'long' if type in ('long long', 'unsigned long long') else 'int'}({value})"
        return f"({type})({value})"

    def make(self, type, depth):
        """An expression of this type."""
        self.cost += self.repeats
        if depth <= 0 or self.chance(0.12):
            return self.leaf(type)
        sub = lambda t=type: self.make(t, depth - 1)
        if self.chance(0.1):
            return f"(({self.make('bool', depth - 1)}) ? ({sub()}) : ({sub()}))"
        if type != "bool" and self.chance(0.12):
            return self.convert(type, depth - 1)
        arrays = [name for name, t in self.arrays if t == type]
        if arrays and self.chance(0.12):
            array = self.pick(arrays)
            return self.pick([f"{array}[{self.index(depth - 1)}]", f"*({array} + ({self.index(depth - 1)}))",
                              f"largest<{type}, {self.pick([2, 5, 8])}>({array})"])
        helpers = [h for h in self.helpers if h[1] == type and self.cost + self.repeats * h[3] < 3000]
        if helpers and self.chance(0.2):
            name, _, parameters, cost = self.pick(helpers)
            self.cost += self.repeats * cost
            return f"{name}({', '.join(self.make(p, depth - 2) for p in parameters)})"
        if type == "bool":
            return self.truth(depth)
        return self.real(type, sub) if type in FLOATS else self.whole(type, depth)

    def truth(self, depth):
        kind = self.random.randrange(5)
        if kind == 0:
            return f"!({self.make('bool', depth - 1)})"
        if kind < 3:
            return f"(({self.make('bool', depth - 1)}) {self.pick(['&&', '||', '!=', '=='])} ({self.make('bool', depth - 1)}))"
        type = self.pick(self.types)
        return f"(({self.make(type, depth - 1)}) {self.pick(['<', '<=', '>', '>=', '==', '!='])} ({self.make(type, depth - 1)}))"

    def whole(self, type, depth):
        if depth <= 0:
            return self.leaf(type)
        a, b, bits = f"({self.make(type, depth - 1)})", f"({self.make(type, depth - 1)})", BITS[type]
        kind = self.random.randrange(9)
        if type in SMALL:
            shift = self.pick([f"{a} >> ({b} & {bits})", f"{a} << ({b} & 3)"]) if type == "unsigned char" else f"{a} >> ({b} & {bits})"
            return f"({type})(" + self.pick([f"{a} + {b}", f"{a} - {b}", f"{a} * {b}", f"{a} ^ {b}", f"~{a}", shift]) + ")"
        if kind == 0:
            return f"({a} {self.pick('/%')} ({f'({b} & 255) + 1' if type in UNSIGNED else f'{b} | 1'}))"
        if kind == 1:
            return f"({a} >> ({b} & {bits}))"
        if kind < 4:
            return f"({a} {self.pick('&|^')} {b})"
        if kind == 4:
            return f"(~{a})"
        if kind == 5 and type in ("int", "unsigned int"):
            return f"{self.pick(['min', 'max'])}({a}, {b})"
        if kind == 6 and type in UNSIGNED:
            return f"(({a} % 1000) {self.pick('+-*')} ({b} % 1000))"
        same = UNSIGNED.get(type)  # Unsigned numbers may overflow.
        change = lambda x: f"({same}){x}" if same else x
        result = f"({change(a)} << ({b} & {bits}))" if kind == 7 else f"({change(a)} {self.pick('+-*')} {change(b)})"
        return f"({type}){result}" if same else result

    def real(self, type, sub):
        f = "f" if type == "float" else ""
        kind = self.random.randrange(12)
        if kind < 4:
            return f"({sub()} {self.pick('+-')} {sub()})"
        if kind < 6:
            return f"times({sub()}, {sub()})"
        if kind == 6:
            return f"({sub()} / {sub()})"
        if kind == 7:
            return f"sqrt{f}(fabs{f}({sub()}))"
        if kind == 8:
            return f"{self.pick(['floor', 'ceil', 'trunc', 'rint', 'fabs'])}{f}({sub()})"
        if kind == 9:  # + 0 because the smaller one of 0 and -0 can be either.
            zero = f"0.0{f}"
            return f"{self.pick(['fmin', 'fmax'])}{f}({sub()} + {zero}, {sub()} + {zero})"
        if kind == 10:
            return f"fma{f}({sub()}, {sub()}, {sub()})"
        return f"(-{sub()})" if self.chance(0.6) else f"fmod{f}({sub()}, {sub()})"

    # Statements

    def declare(self, depth=3):
        type, name = self.pick(self.types), self.name("v")
        line = f"{type} {name} = {self.make(type, depth)};"
        self.scopes[-1].append((name, type, True))
        return [line]

    def block(self, count, nested):
        self.scopes.append([])
        lines = [line for _ in range(count) for line in self.statement(nested)]
        self.scopes.pop()
        return ["{", *("    " + line for line in lines), "}"]

    def assign(self):
        type = self.pick([t for t in self.types if self.variables(t, True)])
        target = self.pick(self.variables(type, True))
        if type in UNSIGNED or type in SMALL or self.chance(0.5):
            return [f"{target} = {self.make(type, 3)};"]
        if type in FLOATS:
            return [f"{target} {self.pick('+-*/')}= {self.make(type, 2)};"]
        return [self.pick([f"{target} {self.pick('+-*&|^')}= {self.make(type, 2)};", f"{target}++;", f"--{target};"])]

    def statement(self, nested):
        kind = self.random.randrange(12)
        if kind < 2 or not any(self.variables(t, True) for t in self.types):
            return self.declare()
        if kind == 2 and self.arrays:
            array, type = self.pick(self.arrays)
            return [f"{array}[{self.index(2)}] = {self.make(type, 2)};"]
        if kind == 3 and self.arrays:
            array, type = self.pick(self.arrays)
            p, value = self.name("p"), self.make(type, 2)
            return ["{", f"    {type}* {p} = {array} + ({self.index(2, 3)});", f"    {p}[{self.random.randrange(4)}] = *{p};",
                    f"    ++{p};", f"    *{p} = {value};", f"    exchange({array}, {p});", "}"]
        if kind == 4 and self.changers:
            name, type, other, cost = self.pick(self.changers)
            targets = self.variables(type, True)
            if targets and self.cost + self.repeats * cost < 3000:
                self.cost += self.repeats * cost
                return [f"{name}({self.pick(targets)}, {self.make(other, 2)});"]
        if kind in (5, 6) and nested:
            test = self.make("bool", 3)
            lines = [f"if ({test})", *self.block(self.random.randint(1, 3), nested - 1)]
            return lines + (["else", *self.block(self.random.randint(1, 2), nested - 1)] if self.chance(0.5) else [])
        if kind in (7, 8) and nested:
            times, i = self.random.randint(2, 6), self.name("i")
            self.repeats *= times
            self.scopes.append([(i, "int", False)])
            body = self.block(self.random.randint(1, 3), nested - 1)
            if self.chance(0.4):
                body.insert(-1, f"    if ({self.make('bool', 2)}) {self.pick(['break', 'continue'])};")
                body.insert(-1, "    " + self.assign()[0])
            self.scopes.pop()
            self.repeats //= times
            if self.chance(0.7):
                return [f"for (int {i} = 0; {i} < {times}; ++{i})", *body]
            return ["{", f"    int {i} = -1;", f"    while (++{i} < {times})", *("    " + line for line in body), "}"]
        if kind == 9 and nested:
            lines = [f"switch ({self.index(2, 3)}) {{"]
            for case in self.random.sample(range(4), self.random.randint(1, 3)):
                lines += [f"case {case}:", *self.block(1, 0), *(["    break;"] if self.chance(0.8) else [])]
            return [*lines, "default:", *("    " + line for line in self.assign()), "}"]
        if kind == 10 and self.variables("int", True) and "counter.total" in self.variables("int"):
            return [f"{self.pick(self.variables('int', True))} = counter.add({self.make('int', 2)});"]
        return self.assign()

    # Functions

    def function(self, head, scope, count, end):
        """The body gets some variables and arrays; end() makes its last lines."""
        self.scopes, self.arrays, self.cost, self.repeats = [scope], [], 0, 1
        lines = [line for _ in range(2) for line in self.declare(2)]
        for _ in range(self.random.randint(0, 2)):
            type, name = self.pick(self.types), self.name("a")
            values = ", ".join(self.make(type, 1) for _ in range(8))
            lines.append(f"{type} {name}[8] = {{{values}}};")
            self.arrays.append((name, type))
        lines += [line for _ in range(count) for line in self.statement(2)]
        return "\n".join([f"{head} {{", *("    " + line for line in [*lines, *end()]), "}"]) + "\n"

    def helper(self):
        parameters = [(self.pick(self.types), self.name("x")) for _ in range(self.random.randint(1, 3))]
        name, changes = self.name("helper"), self.chance(0.35)
        result, scope = self.pick(self.types), [(p, t, True) for t, p in parameters]
        if changes:
            parameters = parameters[:1] + [(self.pick(self.types), self.name("x"))]
            scope = [(p, t, True) for t, p in parameters]
        listed = ", ".join(f"{t}{'&' if changes and i == 0 else ''} {p}" for i, (t, p) in enumerate(parameters))
        code = self.function(f"{BOTH}{'void' if changes else result} {name}({listed})", scope, self.random.randint(1, 3),
                             (lambda: []) if changes else (lambda: [f"return {self.make(result, 2)};"]))
        if changes:
            self.changers.append((name, parameters[0][0], parameters[1][0], self.cost))
        else:
            self.helpers.append((name, result, [t for t, _ in parameters], self.cost))
        return code

    def work(self, number):
        fields = [(f"in.{name}", type, False) for name, type in self.input()]
        scope = fields + [("counter.total", "int", True), ("counter.level", "float", True)]

        def end():
            lines = ["Out out;"]
            for name, type in self.output():
                total = " ^ ".join(f"({v})" for v in self.variables(type)[:8]) if type not in FLOATS else self.make(type, 3)
                lines.append(f"out.{name} = {total or self.make(type, 3)};")
            return [*lines, "return out;"]
        code = self.function(f"{BOTH}Out work{number}(const In& in, const int* table)", scope, self.random.randint(4, 9), end)
        start = code.index("\n") + 1
        first = f"    Counter counter = {{in.i, in.f}};\n    int looked_up = table[in.u & 63];\n"
        return code[:start] + first + code[start:]

    def input(self):
        more = [("d", "double")] if self.doubles else []
        return [("i", "int"), ("s", "short"), ("u", "unsigned int"), ("c", "unsigned char"), ("f", "float"),
                ("l", "long long"), *more, ("m", "unsigned long long"), ("g", "float")]

    def output(self):
        more = [("d", "double")] if self.doubles else []
        return [("u", "unsigned int"), ("f", "float"), ("l", "long long"), ("i", "int"), *more, ("m", "unsigned long long")]


def program(seed):
    maker = Maker(seed)
    fields = lambda listed: " ".join(f"{type} {name};" for name, type in listed)
    helpers = "\n".join(maker.helper() for _ in range(maker.random.randint(3, 7)))
    works = "\n".join(maker.work(i) for i in range(FUNCTIONS))
    kernels = runs = ""
    for i in range(FUNCTIONS):
        x, y, z = maker.pick([(1, 1, 1), (7, 1, 1), (32, 1, 1), (64, 1, 1), (100, 1, 1), (256, 1, 1), (8, 8, 1), (5, 3, 2), (4, 4, 4)])
        threads = x * y * z
        kernels += KERNEL.replace("NUMBER", str(i)).replace("THREADS", str(threads)) + "\n"
        runs += (f"    run{i}<<<dim3({(INPUTS + threads - 1) // threads}), dim3({x}, {y}, {z})>>>(gpu_in, gpu_table, out, sums, INPUTS);\n"
                 f"    wrong += check({i}, work{i}, {threads}, in, table, out, sums);\n")
    checks = "\n".join(f'        if (!same(want.{name}, out[i].{name})) differs = "{name}", cpu = (double)want.{name}, gpu = (double)out[i].{name};'
                       for name, _ in maker.output())
    fill = "\n".join(f"        in[i].{name} = ({type}){'number' if type in FLOATS else 'bits'}(state);" for name, type in maker.input())
    result = TEMPLATE
    for word, code in {"SEED": str(seed), "COUNT": str(INPUTS), "IN_FIELDS": fields(maker.input()), "OUT_FIELDS": fields(maker.output()),
                       "DOUBLES": DOUBLES if maker.doubles else "", "HELPERS": helpers, "WORKS": works, "KERNELS": kernels,
                       "FILL": fill, "CHECKS": checks, "RUNS": runs}.items():
        result = result.replace(f"@{word}@", code)
    return result


DOUBLES = """__host__ __device__ double times(double a, double b) { return a * b; }
__host__ __device__ int to_int(double x) { return x > -2e9 && x < 2e9 ? (int)x : 7; }
__host__ __device__ long long to_long(double x) { return x > -9e18 && x < 9e18 ? (long long)x : 7; }
"""

# Each thread works on the input of the thread after it, which it gets through shared memory.
KERNEL = """__global__ void runNUMBER(const In* in, const int* table, Out* out, unsigned int* sums, int count) {
    __shared__ In inputs[THREADS];
    const int thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int size = blockDim.x * blockDim.y * blockDim.z, first = blockIdx.x * size;
    inputs[thread] = in[(first + thread) % count];
    __syncthreads();
    const Out result = workNUMBER(inputs[(thread + 1) % size], table);
    if (first + thread < count) {
        out[first + thread] = result;
        atomicAdd(&sums[result.u & 15], result.u);
    }
}
"""

TEMPLATE = r"""// Random program @SEED@, made by benchmark/generate.py.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

struct In { @IN_FIELDS@ };
struct Out { @OUT_FIELDS@ };
struct Counter {
    int total;
    float level;
    __host__ __device__ int add(int x) { total = (int)((unsigned int)total + (unsigned int)x); level += 0.5f; return total ^ 5; }
};

__host__ __device__ float times(float a, float b) { return a * b; }
__host__ __device__ int to_int(float x) { return x > -2e9f && x < 2e9f ? (int)x : 7; }
__host__ __device__ long long to_long(float x) { return x > -9e18f && x < 9e18f ? (long long)x : 7; }
@DOUBLES@
template <typename T, int N> __host__ __device__ T largest(const T* p) {
    T best = p[0];
    for (int i = 1; i < N; ++i) if (p[i] > best) best = p[i];
    return best;
}
template <typename T> __host__ __device__ void exchange(T* a, T* b) { T old = *a; *a = *b; *b = old; }

@HELPERS@
@WORKS@
@KERNELS@
const int INPUTS = @COUNT@;

unsigned long long next(unsigned long long& state) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return state ^ (state >> 29);
}
unsigned long long bits(unsigned long long& state) {
    const unsigned long long x = next(state);
    const unsigned long long edges[] = {0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull};
    return x % 11 == 0 ? edges[x / 11 % 8] : x % 11 < 5 ? x / 11 % 100 : x;
}
double number(unsigned long long& state) {
    const unsigned long long x = next(state);
    return x % 13 == 0 ? 0 : x % 13 < 6 ? (double)((long long)(x / 13 % 200) - 100)
                           : std::ldexp((double)(x >> 11), (int)(x % 20) - 64) * (x / 13 % 2 ? 1 : -1);
}

template <typename T> bool same(T a, T b) { return a == b; }
template <typename T> bool same_real(T a, T b, T tiny) {  // GPUs may round the very smallest numbers to 0.
    return (a != a && b != b) || (std::fabs(a) < tiny && std::fabs(b) < tiny && sizeof(T) == 4) || std::memcmp(&a, &b, sizeof a) == 0;
}
bool same(float a, float b) { return same_real(a, b, 1.2e-38f); }
bool same(double a, double b) { return same_real(a, b, 0.0); }

int check(int number, Out (*work)(const In&, const int*), int threads, const In* in, const int* table, Out* gpu_out, unsigned int* gpu_sums) {
    static Out out[INPUTS];
    unsigned int sums[16];
    const cudaError_t error = cudaMemcpy(out, gpu_out, sizeof out, cudaMemcpyDeviceToHost);
    cudaMemcpy(sums, gpu_sums, sizeof sums, cudaMemcpyDeviceToHost);
    int wrong = error != cudaSuccess;
    if (error) std::printf("work%d: %s\n", number, cudaGetErrorString(error));
    unsigned int want_sums[16] = {};
    for (int i = 0; i < INPUTS; ++i) {
        const int from = (i / threads * threads + (i % threads + 1) % threads) % INPUTS;
        const Out want = work(in[from], table);
        const char* differs = nullptr;
        double cpu = 0, gpu = 0;
@CHECKS@
        if (differs && ++wrong <= 3)
            std::printf("work%d, input %d: %s is %.17g on the CPU and %.17g on the GPU\n", number, from, differs, cpu, gpu);
        want_sums[out[i].u & 15] += out[i].u;
    }
    for (int i = 0; i < 16; ++i)
        if (sums[i] != want_sums[i] && ++wrong <= 5) std::printf("work%d: atomic sum %d is %u, not %u\n", number, i, sums[i], want_sums[i]);
    cudaMemset(gpu_out, 0, sizeof out);
    cudaMemset(gpu_sums, 0, sizeof sums);
    return wrong;
}

int main() {
    static In in[INPUTS];
    int table[64], *gpu_table;
    In* gpu_in;
    Out* out;
    unsigned int* sums;
    cudaMalloc(&gpu_in, sizeof in);
    cudaMalloc(&gpu_table, sizeof table);
    cudaMalloc(&out, INPUTS * sizeof(Out));
    cudaMalloc(&sums, 64);
    cudaMemset(sums, 0, 64);
    unsigned long long state = @SEED@ * 1000003ull + 17;
    for (int i = 0; i < 64; ++i) table[i] = (int)bits(state);
    for (int i = 0; i < INPUTS; ++i) {
@FILL@
    }
    cudaMemcpy(gpu_in, in, sizeof in, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_table, table, sizeof table, cudaMemcpyHostToDevice);
    int wrong = 0;
@RUNS@
    std::printf("random: program @SEED@, %d results, %d wrong\n", INPUTS * @FUNCTIONS@, wrong);
    return wrong != 0;
}
""".replace("@FUNCTIONS@", str(FUNCTIONS))
