#include <curl/curl.h>

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

constexpr char data_url[] =
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt";

std::size_t write_bytes(char* data, std::size_t size, std::size_t count,
                        void* output) {
    return std::fwrite(data, 1, size * count, static_cast<std::FILE*>(output));
}

void download(const fs::path& input_path) {
    using CurlHandle = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>;
    CurlHandle curl(curl_easy_init(), curl_easy_cleanup);
    if (!curl) {
        throw std::runtime_error("could not initialize curl");
    }

    auto partial_path = input_path;
    partial_path += ".part";
    auto* output = std::fopen(partial_path.c_str(), "wb");
    if (!output) {
        throw std::runtime_error("could not open " + partial_path.string());
    }

    curl_easy_setopt(curl.get(), CURLOPT_URL, data_url);
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, 30L);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, write_bytes);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, output);
    const auto result = curl_easy_perform(curl.get());
    const auto close_result = std::fclose(output);

    if (result != CURLE_OK || close_result != 0) {
        fs::remove(partial_path);
        if (result != CURLE_OK) {
            throw std::runtime_error(curl_easy_strerror(result));
        }
        throw std::runtime_error("could not finish writing " + partial_path.string());
    }
    fs::rename(partial_path, input_path);
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "Usage: prepare [data-directory]\n";
        return 1;
    }

    try {
        const fs::path data_dir = argc == 2 ? argv[1] : PREPARE_DATA_DIR;
        fs::create_directories(data_dir);
        const auto input_path = data_dir / "input.txt";
        if (!fs::exists(input_path)) {
            download(input_path);
        }

        // Reuse the GPT-2 tokenization and binary export from Python.
        const auto script_dir = fs::path(PREPARE_SCRIPT).parent_path();
        execl(PREPARE_PYTHON, PREPARE_PYTHON, "-c",
              "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
              "from prepare import prepare_dataset; "
              "prepare_dataset('shakespeare', Path(sys.argv[2]))",
              script_dir.c_str(), data_dir.c_str(), static_cast<char*>(nullptr));
        std::perror("could not start Python");
    } catch (const std::exception& error) {
        std::cerr << "prepare: " << error.what() << '\n';
    }
    return 1;
}
