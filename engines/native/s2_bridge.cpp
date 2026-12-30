#include "s2_audio.h"
#include "s2_backend.h"
#include "s2_log.h"
#include "s2_pipeline.h"
#include "s2_voice.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

extern "C" {

typedef void (*S2BridgeProgressFn)(int32_t frame, int32_t max_frames, const char* stage, void* user_data);
typedef int32_t (*S2BridgeCancelFn)(void* user_data);

struct S2BridgeMetrics {
    int32_t sample_rate;
    int32_t generated_frames;
    int32_t prompt_frames;
    double duration_s;
    double ar_s;
    double dac_s;
    double total_e2e_s;
    int32_t natural_eos;
};

static void copy_err(char* err_buf, int32_t err_sz, const std::string& msg) {
    if (!err_buf || err_sz <= 0) return;
    const size_t n = std::min(static_cast<size_t>(err_sz - 1), msg.size());
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

static bool write_pcm16_wav(const std::string& path, const std::vector<float>& pcm_f32, int32_t sample_rate) {
    const std::vector<int16_t> pcm16 = s2::audio_to_pcm16(pcm_f32.data(), pcm_f32.size());
    const uint32_t data_bytes = static_cast<uint32_t>(pcm16.size() * sizeof(int16_t));
    const uint32_t riff_size = 36u + data_bytes;
    const uint16_t audio_fmt = 1u;
    const uint16_t channels = 1u;
    const uint32_t sr = static_cast<uint32_t>(sample_rate);
    const uint32_t byte_rate = sr * channels * 2u;
    const uint16_t block_align = channels * 2u;
    const uint16_t bits_per_sample = 16u;
    const uint32_t fmt_size = 16u;

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&riff_size), 4);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    out.write(reinterpret_cast<const char*>(&fmt_size), 4);
    out.write(reinterpret_cast<const char*>(&audio_fmt), 2);
    out.write(reinterpret_cast<const char*>(&channels), 2);
    out.write(reinterpret_cast<const char*>(&sr), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_bytes), 4);
    if (data_bytes > 0) {
        out.write(reinterpret_cast<const char*>(pcm16.data()), data_bytes);
    }
    return out.good();
}

struct BridgeState {
    std::unique_ptr<s2::Pipeline> pipeline;
    s2::PipelineParams base_params;
};

void* s2_bridge_create(
    const char* gguf_path,
    const char* tokenizer_path,
    int32_t gpu_device,
    int32_t n_gpu_layers,
    int32_t n_threads,
    char* err_buf,
    int32_t err_sz
) {
    try {
        if (!gguf_path || !tokenizer_path || gguf_path[0] == '\0' || tokenizer_path[0] == '\0') {
            copy_err(err_buf, err_sz, "gguf_path and tokenizer_path are required");
            return nullptr;
        }
        s2::set_log_level(s2::LogLevel::Info);

        auto state = std::make_unique<BridgeState>();
        state->pipeline = std::make_unique<s2::Pipeline>();
        state->base_params.model_path = gguf_path;
        state->base_params.tokenizer_path = tokenizer_path;
        state->base_params.gpu_device = gpu_device;
        state->base_params.backend_type = (gpu_device >= 0) ? s2::BackendType::CUDA : s2::BackendType::CPU;
        state->base_params.n_gpu_layers = n_gpu_layers;
        state->base_params.codec_auto_backend = false;
        state->base_params.codec_follow_backend = false; // CPU F16 codec for 4GB VRAM isolation
        state->base_params.gen.n_threads = n_threads > 0 ? n_threads : 4;
        state->base_params.stream_decode_stride_frames = 4096;

        if (!state->pipeline->init(state->base_params)) {
            copy_err(err_buf, err_sz, "s2::Pipeline::init failed");
            return nullptr;
        }
        return state.release();
    } catch (const std::exception& e) {
        copy_err(err_buf, err_sz, e.what());
        return nullptr;
    } catch (...) {
        copy_err(err_buf, err_sz, "Unknown C++ exception during s2_bridge_create");
        return nullptr;
    }
}

void s2_bridge_free(void* handle) {
    if (!handle) return;
    BridgeState* state = static_cast<BridgeState*>(handle);
    delete state;
}

int32_t s2_bridge_sample_rate(void* handle) {
    if (!handle) return 44100;
    BridgeState* state = static_cast<BridgeState*>(handle);
    return state->pipeline ? state->pipeline->output_sample_rate() : 44100;
}

int32_t s2_bridge_encode_s2voice(
    void* handle,
    const char* audio_path,
    const char* transcript,
    const char* out_s2voice_path,
    int32_t n_threads,
    double* out_duration_s,
    int32_t* out_sample_rate,
    int32_t* out_frames,
    char* err_buf,
    int32_t err_sz
) {
    try {
        BridgeState* state = static_cast<BridgeState*>(handle);
        if (!state || !state->pipeline || !state->pipeline->is_initialized()) {
            copy_err(err_buf, err_sz, "S2 pipeline is not initialized");
            return -1;
        }
        if (!audio_path || !out_s2voice_path || audio_path[0] == '\0' || out_s2voice_path[0] == '\0') {
            copy_err(err_buf, err_sz, "audio_path and out_s2voice_path are required");
            return -2;
        }
        const std::string ref_text = (transcript && transcript[0] != '\0') ? transcript : " ";
        const int32_t sr = state->pipeline->output_sample_rate();

        s2::AudioData audio;
        if (!s2::load_audio(audio_path, audio, sr) || audio.samples.empty()) {
            copy_err(err_buf, err_sz, std::string("Failed loading reference audio: ") + audio_path);
            return -3;
        }

        std::vector<int32_t> codes;
        int32_t t_prompt = 0;
        const int32_t threads = n_threads > 0 ? n_threads : state->base_params.gen.n_threads;
        if (!state->pipeline->encode_prompt_audio_data(audio, threads, codes, t_prompt) || codes.empty() || t_prompt <= 0) {
            copy_err(err_buf, err_sz, "Codec failed encoding reference audio");
            return -4;
        }

        s2::VoiceProfile prof;
        prof.transcript = ref_text;
        prof.codes = std::move(codes);
        prof.num_codebooks = 10;
        prof.T_prompt = t_prompt;
        prof.sample_rate = sr;
        prof.codebook_size = 4096;

        if (!prof.save(out_s2voice_path)) {
            copy_err(err_buf, err_sz, std::string("Failed saving .s2voice profile: ") + out_s2voice_path);
            return -5;
        }

        if (out_duration_s) *out_duration_s = static_cast<double>(audio.samples.size()) / static_cast<double>(sr);
        if (out_sample_rate) *out_sample_rate = sr;
        if (out_frames) *out_frames = t_prompt;
        return 0;
    } catch (const std::exception& e) {
        copy_err(err_buf, err_sz, e.what());
        return -99;
    }
}

namespace {

class BridgeStreamingSink : public s2::StreamingSink {
public:
    BridgeStreamingSink(
        int32_t max_frames,
        S2BridgeProgressFn progress_cb,
        S2BridgeCancelFn cancel_cb,
        void* user_data
    ) : max_frames_(max_frames), progress_cb_(progress_cb), cancel_cb_(cancel_cb), user_data_(user_data) {
        t_start_ = std::chrono::steady_clock::now();
    }

    bool on_header(const uint8_t* /*header*/, size_t /*size*/) override {
        t_after_header_ = std::chrono::steady_clock::now();
        if (progress_cb_) {
            progress_cb_(0, max_frames_, "generating", user_data_);
        }
        return true;
    }

    bool on_pcm_data(const float* data, size_t n_samples) override {
        if (first_pcm_) {
            t_first_pcm_ = std::chrono::steady_clock::now();
            first_pcm_ = false;
        }
        pcm.insert(pcm.end(), data, data + n_samples);
        return true;
    }

    void on_done() override {
        t_done_ = std::chrono::steady_clock::now();
        done_ = true;
    }

    void on_error(const std::string& message) override {
        last_error = message;
    }

    bool is_cancelled() const override {
        if (cancel_cb_ && cancel_cb_(user_data_) != 0) {
            cancelled = true;
            return true;
        }
        t_last_poll_ = std::chrono::steady_clock::now();
        frame_polls_++;
        if (progress_cb_ && (frame_polls_ == 1 || frame_polls_ % 5 == 0)) {
            progress_cb_(frame_polls_, max_frames_, "generating", user_data_);
        }
        return false;
    }

    std::vector<float> pcm;
    std::string last_error;
    mutable bool cancelled = false;
    bool done_ = false;
    mutable int32_t frame_polls_ = 0;
    std::chrono::steady_clock::time_point t_start_;
    std::chrono::steady_clock::time_point t_after_header_;
    mutable std::chrono::steady_clock::time_point t_last_poll_;
    std::chrono::steady_clock::time_point t_first_pcm_;
    std::chrono::steady_clock::time_point t_done_;
    bool first_pcm_ = true;

private:
    int32_t max_frames_;
    S2BridgeProgressFn progress_cb_;
    S2BridgeCancelFn cancel_cb_;
    void* user_data_;
};

} // namespace

int32_t s2_bridge_synthesize(
    void* handle,
    const char* text,
    const char* s2voice_path,
    const char* ref_audio_path,
    const char* ref_text,
    int32_t max_new_frames,
    float temperature,
    float top_p,
    int32_t top_k,
    int32_t n_threads,
    int32_t stream_decode_stride_frames,
    const char* out_wav_path,
    S2BridgeProgressFn progress_cb,
    S2BridgeCancelFn cancel_cb,
    void* user_data,
    S2BridgeMetrics* out_metrics,
    char* err_buf,
    int32_t err_sz
) {
    try {
        BridgeState* state = static_cast<BridgeState*>(handle);
        if (!state || !state->pipeline || !state->pipeline->is_initialized()) {
            copy_err(err_buf, err_sz, "S2 pipeline is not initialized");
            return -1;
        }
        if (!text || text[0] == '\0' || !out_wav_path || out_wav_path[0] == '\0') {
            copy_err(err_buf, err_sz, "text and out_wav_path are required");
            return -2;
        }

        s2::PipelineParams params = state->base_params;
        params.text = text;
        params.gen.max_new_tokens = max_new_frames > 0 ? max_new_frames : 400;
        if (temperature >= 0.0f) params.gen.temperature = temperature;
        if (top_p > 0.0f) params.gen.top_p = top_p;
        if (top_k >= 0) params.gen.top_k = top_k;
        if (n_threads > 0) params.gen.n_threads = n_threads;
        params.stream_decode_stride_frames = stream_decode_stride_frames > 0 ? stream_decode_stride_frames : 4096;

        std::vector<int32_t> ref_codes;
        int32_t t_prompt = 0;

        if (s2voice_path && s2voice_path[0] != '\0') {
            s2::VoiceProfile prof = s2::VoiceProfile::load(s2voice_path);
            if (!prof.is_compatible(10, 4096, state->pipeline->output_sample_rate())) {
                copy_err(err_buf, err_sz, "Incompatible .s2voice profile parameters for fish-s2-pro");
                return -3;
            }
            ref_codes = std::move(prof.codes);
            t_prompt = prof.T_prompt;
            params.prompt_text = std::move(prof.transcript);
        } else if (ref_audio_path && ref_audio_path[0] != '\0') {
            if (!ref_text || ref_text[0] == '\0') {
                copy_err(err_buf, err_sz, "Reference transcript is required when using reference audio");
                return -4;
            }
            params.prompt_text = ref_text;
            if (!state->pipeline->encode_prompt_audio(ref_audio_path, params.gen.n_threads, ref_codes, t_prompt)) {
                copy_err(err_buf, err_sz, "Failed encoding inline reference audio");
                return -5;
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        BridgeStreamingSink sink(params.gen.max_new_tokens, progress_cb, cancel_cb, user_data);

        const bool ok = state->pipeline->synthesize_streaming_with_prompt_codes(
            params,
            ref_codes.empty() ? nullptr : ref_codes.data(),
            t_prompt,
            sink
        );
        const auto t_end = std::chrono::steady_clock::now();

        if (!ok) {
            if (sink.cancelled) {
                copy_err(err_buf, err_sz, "Job cancelled cleanly at frame boundary");
                return 1; // cooperative cancel sentinel
            }
            copy_err(err_buf, err_sz, sink.last_error.empty() ? "S2 synthesis failed" : sink.last_error);
            return -6;
        }

        if (progress_cb) {
            progress_cb(sink.frame_polls_, params.gen.max_new_tokens, "saving_wav", user_data);
        }

        const int32_t sr = state->pipeline->output_sample_rate();
        if (!write_pcm16_wav(out_wav_path, sink.pcm, sr)) {
            copy_err(err_buf, err_sz, std::string("Failed writing WAV output: ") + out_wav_path);
            return -7;
        }

        const int32_t gen_frames = static_cast<int32_t>(sink.pcm.size() / 2048);
        const double total_s = std::chrono::duration<double>(t_end - t0).count();
        const double dac_s = (!sink.first_pcm_ && sink.frame_polls_ > 0)
            ? std::max(0.0, std::chrono::duration<double>(sink.t_done_ - sink.t_last_poll_).count())
            : 0.0;
        const double ar_s = std::max(0.0, total_s - dac_s);

        if (out_metrics) {
            out_metrics->sample_rate = sr;
            out_metrics->generated_frames = gen_frames;
            out_metrics->prompt_frames = t_prompt;
            out_metrics->duration_s = static_cast<double>(sink.pcm.size()) / static_cast<double>(sr);
            out_metrics->ar_s = ar_s;
            out_metrics->dac_s = dac_s;
            out_metrics->total_e2e_s = total_s;
            out_metrics->natural_eos = (gen_frames < params.gen.max_new_tokens) ? 1 : 0;
        }
        return 0;
    } catch (const std::exception& e) {
        copy_err(err_buf, err_sz, e.what());
        return -99;
    }
}

} // extern "C"
