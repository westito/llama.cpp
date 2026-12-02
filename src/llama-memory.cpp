#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// memory breakdown
//

// the buffer types of the simple devices of a meta buffer type, empty for the other buffer types
static std::vector<ggml_backend_buffer_type_t> llama_meta_simple_bufts(ggml_backend_buffer_type_t buft) {
    std::vector<ggml_backend_buffer_type_t> res;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_META) {
        return res;
    }
    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    res.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        res.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    return res;
}

void llama_memory_breakdown_add_buf(std::map<ggml_backend_buffer_type_t, size_t> & mb, ggml_backend_buffer_t buf) {
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    const std::vector<ggml_backend_buffer_type_t> simple_bufts = llama_meta_simple_bufts(buft);
    if (simple_bufts.empty()) {
        mb[buft] += ggml_backend_buffer_get_size(buf);
        return;
    }
    std::vector<size_t> sizes(simple_bufts.size(), 0);
    // a zero-sized buffer can be a dummy buffer, which is not a meta buffer
    if (ggml_backend_buffer_get_size(buf) > 0) {
        ggml_backend_meta_buffer_get_sizes(buf, sizes.data());
    }
    for (size_t i = 0; i < simple_bufts.size(); i++) {
        mb[simple_bufts[i]] += sizes[i];
    }
}

void llama_memory_breakdown_add_ctx(std::map<ggml_backend_buffer_type_t, size_t> & mb, ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    const std::vector<ggml_backend_buffer_type_t> simple_bufts = llama_meta_simple_bufts(buft);
    if (simple_bufts.empty()) {
        mb[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
        return;
    }
    std::vector<ggml_tensor *> tensors;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        tensors.push_back(t);
    }
    std::vector<size_t> sizes(simple_bufts.size());
    ggml_backend_meta_buft_get_alloc_size_n(buft, tensors.data(), (int) tensors.size(), sizes.data());
    for (size_t i = 0; i < simple_bufts.size(); i++) {
        mb[simple_bufts[i]] += sizes[i];
    }
}

void llama_memory_breakdown_add_size(std::map<ggml_backend_buffer_type_t, size_t> & mb, ggml_backend_buffer_type_t buft, size_t size) {
    const std::vector<ggml_backend_buffer_type_t> simple_bufts = llama_meta_simple_bufts(buft);
    if (simple_bufts.empty()) {
        mb[buft] += size;
        return;
    }
    for (ggml_backend_buffer_type_t simple_buft : simple_bufts) {
        mb[simple_buft] += size;
    }
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            llama_memory_breakdown_add_ctx(ret, ctx.get(), ggml_backend_buffer_get_type(buf.get()));
        } else {
            llama_memory_breakdown_add_buf(ret, buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
