#include "server-les-router.h"
#include "server-update.h"
#include "moeshift-version.h"
#include "server-models.h"

#include <cpp-httplib/httplib.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;
#else
#include <io.h>
#include <windows.h>
#define isatty _isatty
#define STDERR_FILENO 2
#ifndef environ
#define environ _environ
#endif
#endif

namespace {
using namespace std::chrono_literals;

void require(bool valid, const std::string & message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

void check_keys(const json & value, const std::set<std::string> & allowed) {
    require(value.is_object(), "Expected a JSON object");
    for (const auto & item : value.items()) {
        require(allowed.count(item.key()), "Unknown configuration key: " + item.key());
    }
}

std::string scalar(const json & value) {
    require(value.is_string() || value.is_number_integer(), "Expected a string or integer");
    auto result = value.is_string() ? value.get<std::string>() : value.dump();
    require(!result.empty() && result.find('\0') == std::string::npos, "Empty value or embedded NUL");
    return result;
}

std::string resolve_path(const std::filesystem::path & base, const json & value) {
    require(value.is_string(), "File paths must be strings");
    return std::filesystem::absolute(base / scalar(value)).lexically_normal().string();
}

// Expert runtime files in a model's env object; relative paths resolve like args.model.
const std::set<std::string> env_paths{"LLAMA_MOE_PREWARM", "LLAMA_MOE_SWEEP"};

server_http_res_ptr reply(int status, const json & body) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data = body.dump();
    return res;
}

server_http_res_ptr error(int status, const std::string & message) {
    return reply(status, {{"error", {{"message", message},
            {"type", status >= 500 ? "server_error" : "invalid_request_error"}, {"code", status}}}});
}

#ifdef _WIN32
// Quotes one argument so that the worker's C runtime splits the command line back into it.
std::string quote_argument(const std::string & arg) {
    if (!arg.empty() && arg.find_first_of(" \t\"") == std::string::npos) {
        return arg;
    }
    std::string out = "\"";
    size_t slashes = 0;
    for (const char c : arg) {
        if (c == '\\') {
            ++slashes;
            continue;
        }
        out.append(c == '"' ? slashes * 2 + 1 : slashes, '\\');
        slashes = 0;
        out.push_back(c);
    }
    out.append(slashes * 2, '\\');
    out.push_back('"');
    return out;
}
#endif

struct les_worker {
#ifdef _WIN32
    HANDLE process = nullptr;
    // Closing the job when the router exits, even abnormally, kills the worker.
    HANDLE job = nullptr;
    DWORD pid = 0;
#else
    pid_t pid = -1;
#endif
    int port = 0;
    std::string model;

#ifdef _WIN32
    bool running() {
        if (!process) {
            return false;
        }
        if (WaitForSingleObject(process, 0) == WAIT_TIMEOUT) {
            return true;
        }
        CloseHandle(process);
        process = nullptr;
        pid = 0;
        model.clear();
        return false;
    }

    void stop() {
        if (!running()) {
            return;
        }
        // The worker runs in its own process group; CTRL_BREAK reaches only that group.
        GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid);
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (running() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(50ms);
        }
        if (process) {
            TerminateProcess(process, 1);
            WaitForSingleObject(process, INFINITE);
            CloseHandle(process);
            process = nullptr;
            pid = 0;
        }
        model.clear();
    }

    ~les_worker() {
        stop();
        if (job) {
            CloseHandle(job);
        }
    }
#else
    bool running() {
        if (pid < 0) {
            return false;
        }
        int status;
        const auto result = waitpid(pid, &status, WNOHANG);
        if (result == 0 || (result < 0 && errno == EINTR)) {
            return true;
        }
        pid = -1;
        model.clear();
        return false;
    }

    void stop() {
        if (!running()) {
            return;
        }
        kill(pid, SIGTERM);
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (running() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(50ms);
        }
        if (pid > 0) {
            kill(pid, SIGKILL);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            pid = -1;
        }
        model.clear();
    }

    ~les_worker() { stop(); }
#endif

    void load(const std::string & binary, const std::string & name, const json & profile,
              const std::filesystem::path & base, int timeout, const std::function<bool()> & cancelled) {
        if (running() && model == name) {
            return;
        }
        stop();
        port = server_get_free_port();
        require(port > 0, "Cannot allocate a worker port");

        std::vector<std::string> args{binary, "--worker"};
        for (const auto & item : profile.at("args").items()) {
            if (item.key() == "no-mmap") {
                if (item.value().get<bool>()) {
                    args.push_back("--no-mmap");
                }
            } else {
                args.push_back("--" + item.key());
                args.push_back(item.key() == "model" || item.key() == "moe-experts"
                        ? resolve_path(base, item.value()) : scalar(item.value()));
            }
        }
        args.insert(args.end(), {"--host", "127.0.0.1", "--port", std::to_string(port), "--timeout", std::to_string(timeout)});

        // Environment belongs to the profile; shell-level tuning must not leak into it.
        std::map<std::string, std::string> env;
        for (char ** entry = environ; entry && *entry; ++entry) {
            const std::string value(*entry);
            const auto separator = value.find('=');
            const auto key = value.substr(0, separator);
            if (key.rfind("LLAMA_", 0) && key.rfind("GGML_", 0) && key.rfind("LES_", 0) && key.rfind("MB_", 0)) {
                env[key] = value.substr(separator + 1);
            }
        }
        if (profile.contains("env")) {
            for (const auto & item : profile.at("env").items()) {
                env[item.key()] = env_paths.count(item.key()) ? resolve_path(base, item.value()) : scalar(item.value());
            }
        }
        env["LLAMA_MOE_F_NOCACHE"] = "0";
        std::vector<std::string> environment;
        for (const auto & item : env) {
            environment.push_back(item.first + "=" + item.second);
        }
#ifdef _WIN32
        std::string command_line;
        for (const auto & arg : args) {
            command_line += (command_line.empty() ? "" : " ") + quote_argument(arg);
        }
        std::sort(environment.begin(), environment.end(), [](const std::string & a, const std::string & b) {
            return _stricmp(a.c_str(), b.c_str()) < 0;
        });
        std::string block;
        for (const auto & value : environment) {
            block += value;
            block.push_back('\0');
        }
        block.push_back('\0');
        if (!job) {
            job = CreateJobObjectA(nullptr, nullptr);
            require(job != nullptr, "Cannot create the worker job object");
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            require(SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)),
                    "Cannot configure the worker job object");
        }
        // The worker writes its log to the router's stdout and stderr. Only the standard handles
        // are inherited; the router's listening socket must not leak into the worker.
        STARTUPINFOEXA startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        startup.StartupInfo.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
        startup.StartupInfo.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        std::vector<HANDLE> inherited;
        for (const HANDLE handle : {startup.StartupInfo.hStdInput, startup.StartupInfo.hStdOutput,
                                    startup.StartupInfo.hStdError}) {
            if (handle && handle != INVALID_HANDLE_VALUE &&
                    std::find(inherited.begin(), inherited.end(), handle) == inherited.end() &&
                    SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT)) {
                inherited.push_back(handle);
            }
        }
        SIZE_T attributes_size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attributes_size);
        std::vector<char> attributes(attributes_size);
        startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
        require(InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &attributes_size),
                "Cannot prepare the worker start attributes");
        const bool inherit = !inherited.empty() &&
            UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited.data(),
                                      inherited.size() * sizeof(HANDLE), nullptr, nullptr);
        PROCESS_INFORMATION info{};
        // Start suspended so the worker is in the job before it runs.
        const bool started = CreateProcessA(binary.c_str(), command_line.data(), nullptr, nullptr, inherit,
                CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | EXTENDED_STARTUPINFO_PRESENT, block.data(), nullptr,
                &startup.StartupInfo, &info);
        const auto start_error = GetLastError();
        DeleteProcThreadAttributeList(startup.lpAttributeList);
        if (!started) {
            throw std::runtime_error("Cannot start worker: Windows error " + std::to_string(start_error));
        }
        if (!AssignProcessToJobObject(job, info.hProcess)) {
            const auto code = GetLastError();
            TerminateProcess(info.hProcess, 1);
            CloseHandle(info.hThread);
            CloseHandle(info.hProcess);
            throw std::runtime_error("Cannot start worker: Windows error " + std::to_string(code));
        }
        ResumeThread(info.hThread);
        CloseHandle(info.hThread);
        process = info.hProcess;
        pid = info.dwProcessId;
#else
        std::vector<char *> argv, envp;
        for (auto & arg : args) { argv.push_back(arg.data()); }
        for (auto & value : environment) { envp.push_back(value.data()); }
        argv.push_back(nullptr);
        envp.push_back(nullptr);
        const int rc = posix_spawn(&pid, binary.c_str(), nullptr, nullptr, argv.data(), envp.data());
        if (rc) {
            pid = -1;
            throw std::runtime_error("Cannot start worker: " + std::string(std::strerror(rc)));
        }
#endif
        std::cerr << "moeshift: loading " << name << " (pid " << pid << ")\n";
        const auto deadline = std::chrono::steady_clock::now() + 600s;
        httplib::Client health("127.0.0.1", port);
        health.set_connection_timeout(1);
        health.set_read_timeout(1);
        while (!cancelled() && std::chrono::steady_clock::now() < deadline && running()) {
            auto response = health.Get("/health");
            if (response && response->status == 200) {
                model = name;
                return;
            }
            std::this_thread::sleep_for(100ms);
        }
        stop();
        throw std::runtime_error("Worker failed to load model: " + name + " (see worker log)");
    }
};

void apply_overrides(json & config, int argc, char ** argv) {
    const std::map<std::string, std::string> env_options{
        {"--moe-protected-slots", "LLAMA_MOE_PROTECTED_SLOTS"},
        {"--moe-decode-window", "LLAMA_MOE_DECODE_WINDOW"}};
    // Expert settings apply only to SSD models, after any --moe-experts override.
    const std::set<std::string> expert_only{"--moe-protected-slots", "--moe-decode-window", "--moe-prefill-bank",
                                            "--moe-decode-bank", "--prefill-max-tokens"};
    std::vector<std::pair<std::string, std::string>> overrides;
    for (int i = 0; i < argc; i += 2) {
        require(i + 1 < argc, "Expected a value for " + std::string(argv[i]));
        overrides.emplace_back(argv[i], argv[i + 1]);
    }
    std::stable_partition(overrides.begin(), overrides.end(),
                          [&](const auto & item) { return !expert_only.count(item.first); });
    for (const auto & [key, value] : overrides) {
        if (key == "--port" || key == "--timeout") {
            config[key.substr(2)] = json::parse(value);
            continue;
        }
        require(key.size() > 2 && key.substr(0, 2) == "--", "Expected an option");
        for (auto & profile : config.at("models")) {
            if (expert_only.count(key) && !profile.at("args").contains("moe-experts")) {
                continue;
            }
            const auto env = env_options.find(key);
            if (env != env_options.end()) profile["env"][env->second] = value;
            else if (key == "--no-mmap") profile["args"]["no-mmap"] = json::parse(value);
            else profile["args"][key.substr(2)] = value;
        }
    }
}

void validate_config(const json & config, const std::filesystem::path & base, std::string & binary,
                     common_params & params, std::set<std::string> & aliases) {
    check_keys(config, {"binary", "host", "port", "timeout", "models", "check-updates"});
    require(!config.contains("check-updates") || config.at("check-updates").is_boolean(), "check-updates must be a boolean");
    if (config.contains("binary")) binary = resolve_path(base, config.at("binary"));
    else {
#ifdef __APPLE__
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> path(size);
        require(_NSGetExecutablePath(path.data(), &size) == 0, "Cannot resolve executable");
        binary = std::filesystem::canonical(path.data()).string();
#elif defined(_WIN32)
        std::vector<char> path(MAX_PATH);
        DWORD size;
        while ((size = GetModuleFileNameA(nullptr, path.data(), (DWORD) path.size())) == path.size()) {
            path.resize(path.size() * 2);
        }
        require(size > 0, "Cannot resolve executable");
        binary = std::string(path.data(), size);
#else
        throw std::runtime_error("MoEShift requires macOS");
#endif
    }
#ifdef _WIN32
    require(std::filesystem::is_regular_file(binary), "Worker binary does not exist: " + binary);
#else
    require(access(binary.c_str(), X_OK) == 0, "Worker binary is not executable: " + binary);
#endif
    const auto host = config.value("host", json("127.0.0.1"));
    require(host.is_string(), "host must be a string");
    params.hostname = scalar(host);
    require(params.hostname == "127.0.0.1" || params.hostname == "::1" || params.hostname == "localhost",
            "MoEShift only accepts localhost addresses");
    const auto port = config.value("port", json(8080));
    require(port.is_number_integer(), "port must be an integer");
    require(port > 0 && port <= 65535, "port must be in 1..65535");
    params.port = port.get<int>();
    // httplib converts seconds to signed int milliseconds for poll().
    const auto timeout = config.value("timeout", json(600));
    require(timeout.is_number_integer() && timeout > 0 && timeout <= std::numeric_limits<int>::max() / 1000,
            "timeout must be an integer in 1..2147483 seconds");
    params.timeout_read = params.timeout_write = timeout.get<int>();
    const auto & models = config.at("models");
    require(models.is_object() && !models.empty(), "models must be a nonempty object");
    const std::set<std::string> allowed_env{
        "LLAMA_GPU_KEEPALIVE", "LLAMA_MOE_DECODE_WINDOW", "LLAMA_MOE_LOOKAHEAD_PREFETCH",
        "LLAMA_MOE_PREFETCH_READ", "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
        "LLAMA_MOE_PREFILL_PIPELINE", "LLAMA_MOE_PROTECTED_SLOTS", "LLAMA_MOE_QUIET",
        "LLAMA_MOE_DECODE_HANDOFF", "LLAMA_MOE_IO_THREADS", "LLAMA_MOE_RAM_CACHE_MIB",
        "LLAMA_MOE_VRAM_EXPERT_MIB", "LLAMA_MOE_PREWARM", "LLAMA_MOE_SWEEP", "LLAMA_MOE_VRAM_LAYER_SPLIT",
        "LLAMA_MOE_UPLOAD_PIPELINE"};
    for (const auto & entry : models.items()) {
        scalar(entry.key());
        check_keys(entry.value(), {"args", "env"});
        const auto & args = entry.value().at("args");
        const auto env = entry.value().value("env", json::object());
        check_keys(args, moeshift_model_options);
        check_keys(env, allowed_env);
        resolve_path(base, args.at("model"));
        if (args.contains("moe-experts")) resolve_path(base, args.at("moe-experts"));
        if (!args.contains("moe-experts")) {
            for (const auto & key : {"moe-prefill-bank", "moe-decode-bank", "prefill-max-tokens"}) {
                require(!args.contains(key), std::string(key) + " requires moe-experts");
            }
            require(env.empty(), "Expert runtime environment settings require moe-experts");
        }
        require(args.at("alias").is_string(), "alias must be a string");
        const auto alias = scalar(args.at("alias"));
        require(alias == entry.key(), "alias must match its models key: " + entry.key());
        require(alias.find(',') == std::string::npos, "Each model configuration accepts one alias");
        for (const auto & arg : args.items()) {
            if (arg.key() == "no-mmap") {
                require(arg.value().is_boolean(), "no-mmap must be a boolean");
            } else {
                scalar(arg.value());
            }
        }
        for (const auto & value : env.items()) { scalar(value.value()); }
        if (args.contains("cache-ram")) {
            // CLI overrides arrive as strings; -1 (unlimited) is not offered.
            const auto mib = scalar(args.at("cache-ram"));
            require(!mib.empty() && mib.size() <= 7 && mib.find_first_not_of("0123456789") == std::string::npos,
                    "cache-ram must be a nonnegative integer (MiB)");
        }
        if (env.contains("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")) {
            const auto depth = scalar(env.at("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"));
            require(!depth.empty() && depth.size() <= 2 && depth.find_first_not_of("0123456789") == std::string::npos &&
                    std::stoi(depth) <= 16, "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH must be an integer in 0..16");
        }
        if (env.contains("LLAMA_MOE_IO_THREADS")) {
            const auto threads = scalar(env.at("LLAMA_MOE_IO_THREADS"));
            require(!threads.empty() && threads.size() <= 2 && threads.find_first_not_of("0123456789") == std::string::npos &&
                    std::stoi(threads) >= 1 && std::stoi(threads) <= 64, "LLAMA_MOE_IO_THREADS must be an integer in 1..64");
        }
        if (env.contains("LLAMA_MOE_RAM_CACHE_MIB")) {
            const auto mib = scalar(env.at("LLAMA_MOE_RAM_CACHE_MIB"));
            require(!mib.empty() && mib.size() <= 7 && mib.find_first_not_of("0123456789") == std::string::npos &&
                    std::stoi(mib) <= 1048576, "LLAMA_MOE_RAM_CACHE_MIB must be an integer in 0..1048576 (MiB)");
        }
        if (env.contains("LLAMA_MOE_VRAM_EXPERT_MIB")) {
            const auto mib = scalar(env.at("LLAMA_MOE_VRAM_EXPERT_MIB"));
            require(!mib.empty() && mib.size() <= 7 && mib.find_first_not_of("0123456789") == std::string::npos &&
                    std::stoi(mib) <= 1048576, "LLAMA_MOE_VRAM_EXPERT_MIB must be an integer in 0..1048576 (MiB)");
        }
        if (env.contains("LLAMA_MOE_PREWARM")) {
            const auto path = resolve_path(base, env.at("LLAMA_MOE_PREWARM"));
            require(std::filesystem::is_regular_file(path), "LLAMA_MOE_PREWARM file does not exist: " + path);
        }
        if (env.contains("LLAMA_MOE_SWEEP")) {
            const auto path = std::filesystem::path(resolve_path(base, env.at("LLAMA_MOE_SWEEP")));
            require(std::filesystem::is_directory(path.parent_path()) && !std::filesystem::is_directory(path),
                    "LLAMA_MOE_SWEEP must name a file in an existing directory: " + path.string());
        }
        if (env.contains("LLAMA_MOE_DECODE_HANDOFF")) {
            const auto handoff = scalar(env.at("LLAMA_MOE_DECODE_HANDOFF"));
            require(handoff == "0" || handoff == "1" || handoff == "2", "LLAMA_MOE_DECODE_HANDOFF must be 0, 1 or 2");
        }
        for (const auto * key : {"LLAMA_MOE_VRAM_LAYER_SPLIT", "LLAMA_MOE_UPLOAD_PIPELINE"}) {
            if (env.contains(key)) {
                const auto value = scalar(env.at(key));
                require(value == "0" || value == "1", std::string(key) + " must be 0 or 1");
            }
        }
        const auto nonzero = [&](const char * key) { return env.contains(key) && scalar(env.at(key)) != "0"; };
        if (nonzero("LLAMA_MOE_VRAM_LAYER_SPLIT")) {
            require(nonzero("LLAMA_MOE_VRAM_EXPERT_MIB") && env.contains("LLAMA_MOE_PREWARM"),
                    "LLAMA_MOE_VRAM_LAYER_SPLIT requires LLAMA_MOE_VRAM_EXPERT_MIB and a LLAMA_MOE_PREWARM table "
                    "with use counts");
        }
        if (nonzero("LLAMA_MOE_PROTECTED_SLOTS") || nonzero("LLAMA_MOE_VRAM_EXPERT_MIB")) {
            require(env.contains("LLAMA_MOE_DECODE_WINDOW") && scalar(env.at("LLAMA_MOE_DECODE_WINDOW")) == "12" &&
                    env.contains("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH") && scalar(env.at("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")) == "3" &&
                    env.contains("LLAMA_MOE_LOOKAHEAD_PREFETCH") && scalar(env.at("LLAMA_MOE_LOOKAHEAD_PREFETCH")) == "1",
                    "Protected LRFU cache requires decode window 12 and enabled prefetch depth 3; set protected slots "
                    "and LLAMA_MOE_VRAM_EXPERT_MIB to 0 to disable it");
        }
        aliases.insert(alias);
    }
}
} // namespace

int run_les_router(const char * config_path, const volatile std::sig_atomic_t & stop_requested, int argc, char ** argv) {
    bool validating_file = false;
    try {
        const auto base = std::filesystem::absolute(config_path).parent_path();
        std::ifstream input(config_path);
        require(input.good(), std::string("Cannot open configuration file: ") + config_path);
        validating_file = true;
        auto config = json::parse(input);
        std::string binary;
        common_params params;
        std::set<std::string> aliases;
        if (argc) {
            // Validate the saved file separately only when the overridden profile fails.
            auto overridden = config;
            try {
                apply_overrides(overridden, argc, argv);
                validate_config(overridden, base, binary, params, aliases);
                config = std::move(overridden);
            } catch (const std::exception &) {
                validating_file = true;
                validate_config(config, base, binary, params, aliases);
                validating_file = false;
                throw;
            }
        } else {
            validate_config(config, base, binary, params, aliases);
        }
        const auto & models = config.at("models");
        validating_file = false;
        std::mutex mutex;
        std::condition_variable cv;
        bool busy = false;
        les_worker worker;
        server_http_context http;
        require(http.init(params), "HTTP initialization failed");
        http.get("/health", [](const server_http_req &) {
            return reply(200, {{"status", "ok"}});
        });
        http.get("/v1/models", [&aliases](const server_http_req &) {
            json data = json::array();
            for (const auto & alias : aliases) {
                data.push_back({{"id", alias}, {"object", "model"}, {"owned_by", "local"}, {"created", 0}});
            }
            return reply(200, {{"object", "list"}, {"data", data}});
        });
        const auto infer = [&](const server_http_req & req) -> server_http_res_ptr {
            const auto body = json::parse(req.body, nullptr, false);
            if (!body.is_object() || !body.contains("model") || !body["model"].is_string()) {
                return error(400, "A JSON object with a string model field is required");
            }
            const auto name = body["model"].get<std::string>();
            if (!models.contains(name)) {
                return error(404, "Unknown model: " + name);
            }
            const auto cancelled = [&req, &stop_requested] { return stop_requested || req.should_stop(); };
            std::unique_lock<std::mutex> lock(mutex);
            while (busy && !cancelled()) { cv.wait_for(lock, 100ms); }
            if (cancelled()) { return error(503, "Request cancelled or server stopping"); }
            busy = true;
            // The lease survives until the complete HTTP response, including SSE, is released.
            const auto lease = std::shared_ptr<void>(nullptr, [&](void *) {
                std::lock_guard<std::mutex> guard(mutex);
                busy = false;
                cv.notify_all();
            });
            lock.unlock();
            try {
                worker.load(binary, name, models.at(name), base, params.timeout_read, cancelled);
                auto proxy = std::make_unique<server_http_proxy>("POST", "http", "127.0.0.1", worker.port,
                        req.path, req.headers, req.body, req.files, cancelled, params.timeout_read, params.timeout_write);
                proxy->next = [next = std::move(proxy->next), lease](std::string & output) { return next(output); };
                return proxy;
            } catch (const std::exception & e) {
                return error(503, e.what());
            }
        };
        http.post("/v1/chat/completions", infer);
        http.post("/v1/completions", infer);
        require(http.start(), "HTTP startup failed");
        http.is_ready.store(true);
        std::cerr << "moeshift: version " << MOESHIFT_VERSION << '\n';
        if (isatty(STDERR_FILENO)) {
            const char * term = std::getenv("TERM");
            const bool color = !std::getenv("NO_COLOR") && (!term || std::strcmp(term, "dumb") != 0);
            std::cerr << "\n" << (color ? "\033[1;32m" : "") << "✓  MoEShift is ready!"
                      << (color ? "\033[0m" : "") << "\n\n"
                      << "   Local API   " << http.listening_address << "/v1\n";
            for (const auto & alias : aliases) std::cerr << "   Model       " << alias << '\n';
            std::cerr << "\n   Press Ctrl-C to stop.\n\n";
        } else {
            std::cerr << "moeshift: Ready. Listening on " << http.listening_address << "/v1 with";
            for (const auto & alias : aliases) std::cerr << " " << alias;
            std::cerr << "\n";
        }
        moeshift_update::checker updates(config.value("check-updates", true));
        while (!stop_requested) { std::this_thread::sleep_for(100ms); }
        http.stop();
        {
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return !busy; });
        }
        worker.stop();
        if (http.thread.joinable()) { http.thread.join(); }
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "moeshift: " << (validating_file ? std::string(config_path) + ": " : "") << e.what() << '\n';
        return validating_file ? invalid_router_config : 1;
    }
}
