// satella.cpp is a program that runs a Satella-0.8B Q8 GGUF Model

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std;

// Read the GGUF file to read in weights and settings
struct MetaValue { double number = 0; string text; vector<double> numbers; vector<string> texts; };
struct Tensor { uint32_t type = 0; uint64_t cols = 0, rows = 1; const uint8_t* data = nullptr; };

struct GGUF {
    vector<uint8_t> bytes;
    map<string, MetaValue> meta;
    map<string, Tensor> tensors;
    size_t cursor = 0;

    template <class T> T read() {
        if (cursor + sizeof(T) > bytes.size()) throw runtime_error("file ends too early");
        T value; memcpy(&value, &bytes[cursor], sizeof(T)); cursor += sizeof(T); return value;
    }
    string readString() {
        uint64_t length = read<uint64_t>();
        if (cursor + length > bytes.size()) throw runtime_error("file ends too early");
        string text((const char*)&bytes[cursor], length); cursor += length; return text;
    }
    double readNumber(uint32_t type) {
        switch (type) {
        case 0: return read<uint8_t>();  case 1: return read<int8_t>();
        case 2: return read<uint16_t>(); case 3: return read<int16_t>();
        case 4: return read<uint32_t>(); case 5: return read<int32_t>();
        case 6: return read<float>();    case 7: return read<uint8_t>();
        case 10: return (double)read<uint64_t>(); case 11: return (double)read<int64_t>();
        case 12: return read<double>();
        }
        throw runtime_error("unknown metadata type");
    }
    MetaValue readValue(uint32_t type) {
        MetaValue value;
        if (type == 8) value.text = readString();
        else if (type == 9) {
            uint32_t itemType = read<uint32_t>(); uint64_t count = read<uint64_t>();
            for (uint64_t i = 0; i < count; i++) { if (itemType == 8) value.texts.push_back(readString()); else value.numbers.push_back(readNumber(itemType)); }
        }
        else value.number = readNumber(type);
        return value;
    }
    void load(const string& path) {
        ifstream file(path, ios::binary);
        if (!file) throw runtime_error("cannot open " + path);
        bytes.assign(istreambuf_iterator<char>(file), {});
        if (read<uint32_t>() != 0x46554747) throw runtime_error("not a GGUF file");
        read<uint32_t>();
        uint64_t tensorCount = read<uint64_t>(), metaCount = read<uint64_t>();
        for (uint64_t i = 0; i < metaCount; i++) { string key = readString(); meta[key] = readValue(read<uint32_t>()); }
        vector<pair<string, uint64_t>> offsets;
        for (uint64_t i = 0; i < tensorCount; i++) {
            string name = readString(); Tensor tensor;
            uint32_t dimCount = read<uint32_t>();
            for (uint32_t dim = 0; dim < dimCount; dim++) { uint64_t size = read<uint64_t>(); if (dim == 0) tensor.cols = size; else tensor.rows *= size; }
            tensor.type = read<uint32_t>();
            offsets.push_back({ name, read<uint64_t>() });
            tensors[name] = tensor;
        }
        uint64_t align = (uint64_t)getNumber("general.alignment", 32), dataStart = (cursor + align - 1) / align * align;
        for (auto& [name, offset] : offsets) {
            if (dataStart + offset >= bytes.size()) throw runtime_error("tensor outside file: " + name);
            tensors[name].data = &bytes[dataStart + offset];
        }
    }
    double getNumber(const string& key, double fallback) const {
        auto it = meta.find(key); if (it == meta.end()) return fallback;
        return it->second.numbers.empty() ? it->second.number : *max_element(it->second.numbers.begin(), it->second.numbers.end());
    }
    const Tensor* findTensor(const string& name) const {
        auto it = tensors.find(name); if (it == tensors.end()) return nullptr;
        if (it->second.type != 0 && it->second.type != 8)
            throw runtime_error(name + " uses an unsupported format; download the Q8_0 GGUF");
        return &it->second;
    }
    const Tensor* needTensor(const string& name) const {
        const Tensor* tensor = findTensor(name); if (!tensor) throw runtime_error("missing tensor " + name); return tensor;
    }
};


// Q8 has 32 values per 34 bytes
static float halfToFloat(uint16_t bits) {
    uint32_t exponent = (bits >> 10) & 31, mantissa = bits & 1023;
    float value = exponent == 0 ? ldexpf((float)mantissa, -24) : exponent == 31 ? INFINITY : ldexpf((float)(mantissa | 1024), (int)exponent - 25);
    return (bits >> 15) ? -value : value;
}

static float dotRow(const Tensor& weights, size_t row, const float* input) {
    float sum = 0;
    if (weights.type == 0) {
        const float* values = (const float*)weights.data + row * weights.cols;
        for (size_t i = 0; i < weights.cols; i++) sum += values[i] * input[i];
        return sum;
    }
    const uint8_t* block = weights.data + row * (weights.cols / 32 * 34);
    for (size_t b = 0; b < weights.cols / 32; b++, block += 34) {
        const int8_t* quants = (const int8_t*)(block + 2); float blockSum = 0;
        for (int i = 0; i < 32; i++) blockSum += quants[i] * input[b * 32 + i];
        uint16_t scaleBits; memcpy(&scaleBits, block, 2); sum += halfToFloat(scaleBits) * blockSum;
    }
    return sum;
}

static vector<float> readRow(const Tensor& weights, size_t row) {
    vector<float> output(weights.cols);
    if (weights.type == 0) { memcpy(output.data(), (const float*)weights.data + row * weights.cols, weights.cols * 4); return output; }
    const uint8_t* block = weights.data + row * (weights.cols / 32 * 34);
    for (size_t b = 0; b < weights.cols / 32; b++, block += 34) {
        uint16_t scaleBits; memcpy(&scaleBits, block, 2); float scale = halfToFloat(scaleBits);
        for (int i = 0; i < 32; i++) output[b * 32 + i] = scale * ((const int8_t*)(block + 2))[i];
    }
    return output;
}

static vector<float> readAll(const Tensor& weights) {
    vector<float> output;
    for (size_t r = 0; r < weights.rows; r++) { auto row = readRow(weights, r); output.insert(output.end(), row.begin(), row.end()); }
    return output;
}

static int maxThreads = max(1u, thread::hardware_concurrency());

static void matVec(const Tensor& weights, const float* input, float* output) {
    size_t rows = weights.rows, threadCount = min<size_t>(maxThreads, max<size_t>(1, rows / 64)), chunk = (rows + threadCount - 1) / threadCount;
    vector<thread> workers;
    auto runRows = [&](size_t first, size_t last) { for (size_t row = first; row < last; row++) output[row] = dotRow(weights, row, input); };
    for (size_t t = 1; t < threadCount; t++) workers.emplace_back(runRows, t * chunk, min(rows, (t + 1) * chunk));
    runRows(0, min(rows, chunk));
    for (auto& worker : workers) worker.join();
}

static float sigmoid(float x) { return 1 / (1 + exp(-x)); } // 0, 1: Used in attention
static float silu(float x) { return x * sigmoid(x); } // -x -> 0, +X -> X, used for FF and attention

// Normalization between layers
static void rmsNorm(float* input, const float* weights, float* output, int size, float eps) {
    double sum = 0; for (int i = 0; i < size; i++) sum += (double)input[i] * input[i];
    float scale = 1 / sqrt((float)(sum / size) + eps);
    for (int i = 0; i < size; i++) output[i] = input[i] * scale * weights[i];
}

// Used in Linear Attention
static void l2Norm(float* values, int size, float eps) {
    double sum = 0; for (int i = 0; i < size; i++) sum += (double)values[i] * values[i];
    float scale = 1 / sqrt((float)sum + eps);
    for (int i = 0; i < size; i++) values[i] *= scale;
}

// Implementation of RoPE to provide directional relation of tokens
static void rope(float* values, int ropeDim, int pos, float base) {
    for (int i = 0; i < ropeDim / 2; i++) {
        double angle = pos * pow((double)base, -2.0 * i / ropeDim);
        float cosine = cos(angle), sine = sin(angle), first = values[i], second = values[i + ropeDim / 2];
        values[i] = first * cosine - second * sine; values[i + ropeDim / 2] = first * sine + second * cosine;
    }
}

// 3 of every 4 layers are linear attention, every 4th is full attention
struct Layer {
    bool isLinear = false;
    vector<float> attnNorm, ffNorm, queryNorm, keyNorm, convWeights, alphaBias, decayRate, linearNorm;
    const Tensor* ffGate, * ffUp, * ffDown, * query = nullptr, * key = nullptr, * value = nullptr, * attnOut = nullptr;
    const Tensor* qkv = nullptr, * gate = nullptr, * beta = nullptr, * alpha = nullptr, * linearOut = nullptr;
    bool fusedGate = false, fusedAlpha = false;
};

struct Model {
    GGUF file;
    int embdSize, layerCount, ffSize, vocabSize, headCount, kvHeadCount, headDim, ropeDim, stateSize, linKeyHeads, linValueHeads, convKernel;
    float normEps, ropeBase;
    vector<Layer> layers;
    const Tensor* embedding, * output;
    vector<float> outputNorm;

    void load(const string& path) {
        file.load(path);
        if (file.meta["general.architecture"].text != "qwen35") throw runtime_error("not a qwen35 model");
        auto setting = [&](const string& key, double fallback) { return file.getNumber("qwen35." + key, fallback); };
        embdSize = setting("embedding_length", 0); layerCount = setting("block_count", 0) - setting("nextn_predict_layers", 0);
        ffSize = setting("feed_forward_length", 0); headCount = setting("attention.head_count", 0); kvHeadCount = setting("attention.head_count_kv", 0);
        headDim = setting("attention.key_length", 0); ropeDim = setting("rope.dimension_count", headDim); ropeBase = setting("rope.freq_base", 1e7);
        normEps = setting("attention.layer_norm_rms_epsilon", 1e-6); convKernel = setting("ssm.conv_kernel", 4);
        stateSize = setting("ssm.state_size", 128); linKeyHeads = setting("ssm.group_count", 16); linValueHeads = setting("ssm.time_step_rank", 16);
        vocabSize = file.meta["tokenizer.ggml.tokens"].texts.size();
        int fullAttnEvery = setting("full_attention_interval", 4);

        embedding = file.needTensor("token_embd.weight");
        output = file.findTensor("output.weight"); if (!output) output = embedding;
        outputNorm = readAll(*file.needTensor("output_norm.weight"));
        for (int i = 0; i < layerCount; i++) {
            Layer layer; string prefix = "blk." + to_string(i) + ".";
            layer.isLinear = (i + 1) % fullAttnEvery != 0;
            layer.attnNorm = readAll(*file.needTensor(prefix + "attn_norm.weight"));
            layer.ffNorm = readAll(*file.needTensor(prefix + "post_attention_norm.weight"));
            layer.ffGate = file.needTensor(prefix + "ffn_gate.weight"); layer.ffUp = file.needTensor(prefix + "ffn_up.weight"); layer.ffDown = file.needTensor(prefix + "ffn_down.weight");
            if (!layer.isLinear) {
                layer.query = file.needTensor(prefix + "attn_q.weight"); layer.key = file.needTensor(prefix + "attn_k.weight");
                layer.value = file.needTensor(prefix + "attn_v.weight"); layer.attnOut = file.needTensor(prefix + "attn_output.weight");
                layer.queryNorm = readAll(*file.needTensor(prefix + "attn_q_norm.weight")); layer.keyNorm = readAll(*file.needTensor(prefix + "attn_k_norm.weight"));
            }
            else {
                if ((layer.qkv = file.findTensor(prefix + "attn_qkv_gate.weight"))) layer.fusedGate = true;
                else { layer.qkv = file.needTensor(prefix + "attn_qkv.weight"); layer.gate = file.needTensor(prefix + "attn_gate.weight"); }
                if ((layer.beta = file.findTensor(prefix + "ssm_beta_alpha.weight"))) layer.fusedAlpha = true;
                else { layer.beta = file.needTensor(prefix + "ssm_beta.weight"); layer.alpha = file.needTensor(prefix + "ssm_alpha.weight"); }
                layer.convWeights = readAll(*file.needTensor(prefix + "ssm_conv1d.weight")); layer.alphaBias = readAll(*file.needTensor(prefix + "ssm_dt.bias"));
                layer.decayRate = readAll(*file.needTensor(prefix + "ssm_a")); layer.linearNorm = readAll(*file.needTensor(prefix + "ssm_norm.weight"));
                layer.linearOut = file.needTensor(prefix + "ssm_out.weight");
            }
            layers.push_back(layer);
        }
    }
};

// Token -> Scored output of each token in dictionary for output
struct Runner {
    const Model& model;
    int pos = 0, maxContext;
    vector<vector<float>> keyCache, valueCache, convHistory, memory;
    vector<float> hidden, normed, layerOut, ffGated, ffValues, logits;

    Runner(const Model& loadedModel, int contextSize) : model(loadedModel), maxContext(contextSize) {
        keyCache.resize(model.layerCount); valueCache.resize(model.layerCount); convHistory.resize(model.layerCount); memory.resize(model.layerCount);
        hidden.resize(model.embdSize); normed.resize(model.embdSize); layerOut.resize(model.embdSize); ffGated.resize(model.ffSize); ffValues.resize(model.ffSize); logits.resize(model.vocabSize);
    }

    // Attention
    void fullAttention(const Layer& layer, int layerIdx) {
        int headDim = model.headDim, kvSize = model.kvHeadCount * headDim;
        vector<float> queryGate(model.headCount * headDim * 2), keys(kvSize), values(kvSize), attended(model.headCount * headDim), scores(pos + 1);
        matVec(*layer.query, normed.data(), queryGate.data()); matVec(*layer.key, normed.data(), keys.data()); matVec(*layer.value, normed.data(), values.data());
        for (int kvHead = 0; kvHead < model.kvHeadCount; kvHead++) { rmsNorm(&keys[kvHead * headDim], layer.keyNorm.data(), &keys[kvHead * headDim], headDim, model.normEps); rope(&keys[kvHead * headDim], model.ropeDim, pos, model.ropeBase); }
        if (keyCache[layerIdx].empty()) { keyCache[layerIdx].resize((size_t)kvSize * maxContext); valueCache[layerIdx].resize((size_t)kvSize * maxContext); }
        copy(keys.begin(), keys.end(), &keyCache[layerIdx][(size_t)pos * kvSize]); copy(values.begin(), values.end(), &valueCache[layerIdx][(size_t)pos * kvSize]);

        for (int head = 0; head < model.headCount; head++) {
            float query[512]; memcpy(query, &queryGate[head * 2 * headDim], headDim * 4);
            rmsNorm(query, layer.queryNorm.data(), query, headDim, model.normEps); rope(query, model.ropeDim, pos, model.ropeBase);
            int kvHead = head / (model.headCount / model.kvHeadCount); float maxScore = -1e30f, sum = 0;
            for (int t = 0; t <= pos; t++) {
                const float* pastKey = &keyCache[layerIdx][(size_t)t * kvSize + kvHead * headDim]; float dot = 0;
                for (int i = 0; i < headDim; i++) dot += query[i] * pastKey[i];
                scores[t] = dot / sqrt((float)headDim); maxScore = max(maxScore, scores[t]);
            }
            for (int t = 0; t <= pos; t++) { scores[t] = exp(scores[t] - maxScore); sum += scores[t]; }
            float* result = &attended[head * headDim];
            for (int t = 0; t <= pos; t++) {
                const float* pastValue = &valueCache[layerIdx][(size_t)t * kvSize + kvHead * headDim];
                for (int i = 0; i < headDim; i++) result[i] += scores[t] / sum * pastValue[i];
            }
            for (int i = 0; i < headDim; i++) result[i] *= sigmoid(queryGate[head * 2 * headDim + headDim + i]);
        }
        matVec(*layer.attnOut, attended.data(), layerOut.data());
    }

    void linearAttention(const Layer& layer, int layerIdx) {
        int stateSize = model.stateSize, keyDim = stateSize * model.linKeyHeads, valueDim = stateSize * model.linValueHeads, convDim = 2 * keyDim + valueDim, kernel = model.convKernel;
        vector<float> qkvGate(convDim + valueDim), betaAlpha(2 * model.linValueHeads);
        if (layer.fusedGate) matVec(*layer.qkv, normed.data(), qkvGate.data());
        else { matVec(*layer.qkv, normed.data(), qkvGate.data()); matVec(*layer.gate, normed.data(), qkvGate.data() + convDim); }
        if (layer.fusedAlpha) matVec(*layer.beta, normed.data(), betaAlpha.data());
        else { matVec(*layer.beta, normed.data(), betaAlpha.data()); matVec(*layer.alpha, normed.data(), betaAlpha.data() + model.linValueHeads); }
        if (convHistory[layerIdx].empty()) { convHistory[layerIdx].resize((size_t)convDim * (kernel - 1)); memory[layerIdx].resize((size_t)model.linValueHeads * stateSize * stateSize); }

        vector<float> convOut(convDim);
        for (int channel = 0; channel < convDim; channel++) {
            float* history = &convHistory[layerIdx][(size_t)channel * (kernel - 1)]; const float* weights = &layer.convWeights[(size_t)channel * kernel];
            float sum = qkvGate[channel] * weights[kernel - 1];
            for (int j = 0; j < kernel - 1; j++) sum += history[j] * weights[j];
            convOut[channel] = silu(sum);
            for (int j = 0; j < kernel - 2; j++) history[j] = history[j + 1];
            history[kernel - 2] = qkvGate[channel];
        }
        for (int head = 0; head < model.linKeyHeads; head++) { l2Norm(&convOut[head * stateSize], stateSize, model.normEps); l2Norm(&convOut[keyDim + head * stateSize], stateSize, model.normEps); }

        vector<float> attended(valueDim), delta(stateSize);
        for (int head = 0; head < model.linValueHeads; head++) {
            const float* query = &convOut[(head % model.linKeyHeads) * stateSize], * key = &convOut[keyDim + (head % model.linKeyHeads) * stateSize], * value = &convOut[2 * keyDim + head * stateSize];
            float alpha = betaAlpha[model.linValueHeads + head] + layer.alphaBias[head], decay = exp((alpha > 20 ? alpha : log1p(exp(alpha))) * layer.decayRate[head]), writeRate = sigmoid(betaAlpha[head]);
            float* state = &memory[layerIdx][(size_t)head * stateSize * stateSize];
            for (int i = 0; i < stateSize * stateSize; i++) state[i] *= decay;
            for (int row = 0; row < stateSize; row++) { float recalled = 0; for (int col = 0; col < stateSize; col++) recalled += state[row * stateSize + col] * key[col]; delta[row] = (value[row] - recalled) * writeRate; }
            for (int row = 0; row < stateSize; row++) for (int col = 0; col < stateSize; col++) state[row * stateSize + col] += delta[row] * key[col];
            float* result = &attended[head * stateSize];
            for (int row = 0; row < stateSize; row++) { float sum = 0; for (int col = 0; col < stateSize; col++) sum += state[row * stateSize + col] * query[col]; result[row] = sum / sqrt((float)stateSize); }
            rmsNorm(result, layer.linearNorm.data(), result, stateSize, model.normEps);
            for (int i = 0; i < stateSize; i++) result[i] *= silu(qkvGate[convDim + head * stateSize + i]);
        }
        matVec(*layer.linearOut, attended.data(), layerOut.data());
    }

    // Normalize, apply attention, add in the original token, feed forward, add in the original token, normalize, then get output scores
    // Literally 1 step through the layers
    const float* step(int token) {
        if (pos >= maxContext) throw runtime_error("context is full");
        hidden = readRow(*model.embedding, token);
        for (int layerIdx = 0; layerIdx < model.layerCount; layerIdx++) {
            const Layer& layer = model.layers[layerIdx];
            rmsNorm(hidden.data(), layer.attnNorm.data(), normed.data(), model.embdSize, model.normEps);
            if (layer.isLinear) linearAttention(layer, layerIdx); else fullAttention(layer, layerIdx);
            for (int i = 0; i < model.embdSize; i++) hidden[i] += layerOut[i];
            rmsNorm(hidden.data(), layer.ffNorm.data(), normed.data(), model.embdSize, model.normEps);
            matVec(*layer.ffGate, normed.data(), ffGated.data()); matVec(*layer.ffUp, normed.data(), ffValues.data());
            for (int i = 0; i < model.ffSize; i++) ffGated[i] = silu(ffGated[i]) * ffValues[i];
            matVec(*layer.ffDown, ffGated.data(), layerOut.data());
            for (int i = 0; i < model.embdSize; i++) hidden[i] += layerOut[i];
        }
        rmsNorm(hidden.data(), model.outputNorm.data(), normed.data(), model.embdSize, model.normEps);
        matVec(*model.output, normed.data(), logits.data());
        pos++;
        return logits.data();
    }
};

// Split text, map to symbols, merge by rank
struct Tokenizer {
    vector<string> tokens; vector<int> tokenTypes;
    unordered_map<string, int> tokenIds, mergeRanks;
    string byteToSymbol[256]; unordered_map<string, int> symbolToByte;
    vector<int> specialIds, endIds;

    static string toUtf8(uint32_t code) {
        string text;
        if (code < 0x80) text += (char)code;
        else if (code < 0x800) { text += (char)(0xC0 | code >> 6); text += (char)(0x80 | (code & 63)); }
        else if (code < 0x10000) { text += (char)(0xE0 | code >> 12); text += (char)(0x80 | (code >> 6 & 63)); text += (char)(0x80 | (code & 63)); }
        else { text += (char)(0xF0 | code >> 18); text += (char)(0x80 | (code >> 12 & 63)); text += (char)(0x80 | (code >> 6 & 63)); text += (char)(0x80 | (code & 63)); }
        return text;
    }

    void load(GGUF& file) {
        tokens = file.meta["tokenizer.ggml.tokens"].texts;
        for (double type : file.meta["tokenizer.ggml.token_type"].numbers) tokenTypes.push_back((int)type);
        tokenTypes.resize(tokens.size(), 1);
        for (size_t i = 0; i < tokens.size(); i++) tokenIds[tokens[i]] = i;
        auto& merges = file.meta["tokenizer.ggml.merges"].texts;
        for (size_t i = 0; i < merges.size(); i++) mergeRanks[merges[i]] = i;
        for (int byte = 0, extra = 0; byte < 256; byte++) {
            bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            byteToSymbol[byte] = toUtf8(printable ? byte : 256 + extra++); symbolToByte[byteToSymbol[byte]] = byte;
        }
        for (size_t i = 0; i < tokens.size(); i++) if (tokenTypes[i] == 3 || tokenTypes[i] == 4) specialIds.push_back(i);
        sort(specialIds.begin(), specialIds.end(), [&](int left, int right) { return tokens[left].size() > tokens[right].size(); });
        for (const char* endText : { "<|im_end|>", "<|endoftext|>" }) if (tokenIds.count(endText)) endIds.push_back(tokenIds[endText]);
    }

    // Symbol mapping
    static bool isSpace(uint32_t code) { return code == ' ' || (code >= 9 && code <= 13) || code == 0xA0 || code == 0x3000 || (code >= 0x2000 && code <= 0x200A); }
    static bool isNewline(uint32_t code) { return code == '\r' || code == '\n'; }
    static bool isDigit(uint32_t code) { return code >= '0' && code <= '9'; }
    static bool isLetter(uint32_t code) {
        if (code < 128) return (code | 32) >= 'a' && (code | 32) <= 'z';
        if (isSpace(code) || (code >= 0xA1 && code <= 0xBF) || code == 0xD7 || code == 0xF7) return false;
        return !((code >= 0x2000 && code <= 0x2BFF) || (code >= 0x3000 && code <= 0x303F) || (code >= 0x1F000 && code <= 0x1FAFF));
    }

    static size_t pieceLength(const vector<uint32_t>& codes, size_t start) {
        size_t count = codes.size(), pos = start;
        if (codes[start] == '\'' && start + 1 < count) {
            uint32_t first = codes[start + 1] | 32, second = start + 2 < count ? codes[start + 2] | 32 : 0;
            if (first == 's' || first == 't' || first == 'm' || first == 'd') return 2;
            if ((first == 'r' && second == 'e') || (first == 'v' && second == 'e') || (first == 'l' && second == 'l')) return 3;
        }
        if (!isNewline(codes[pos]) && !isLetter(codes[pos]) && !isDigit(codes[pos])) pos++;
        if (pos < count && isLetter(codes[pos])) { while (pos < count && isLetter(codes[pos])) pos++; return pos - start; }
        if (isDigit(codes[start])) return 1;
        pos = start + (codes[start] == ' ');
        size_t symbolEnd = pos;
        while (symbolEnd < count && !isSpace(codes[symbolEnd]) && !isLetter(codes[symbolEnd]) && !isDigit(codes[symbolEnd])) symbolEnd++;
        if (symbolEnd > pos) { while (symbolEnd < count && isNewline(codes[symbolEnd])) symbolEnd++; return symbolEnd - start; }
        size_t spaceEnd = start;
        while (spaceEnd < count&& isSpace(codes[spaceEnd])) spaceEnd++;
        for (size_t end = spaceEnd; end > start; end--) if (isNewline(codes[end - 1])) return end - start;
        return (spaceEnd == count || spaceEnd - start < 2) ? spaceEnd - start : spaceEnd - start - 1;
    }

    void encodePlain(const string& text, vector<int>& output) {
        vector<uint32_t> codes; vector<size_t> offsets;
        for (size_t i = 0; i < text.size();) {
            uint8_t lead = text[i]; int length = lead < 0x80 ? 1 : lead >> 5 == 6 ? 2 : lead >> 4 == 14 ? 3 : 4;
            uint32_t code = length == 1 ? lead : lead & (0xFF >> (length + 1));
            for (int k = 1; k < length && i + k < text.size(); k++) code = code << 6 | (text[i + k] & 63);
            codes.push_back(code); offsets.push_back(i); i += length;
        }
        offsets.push_back(text.size());
        for (size_t i = 0; i < codes.size();) {
            size_t length = max<size_t>(1, pieceLength(codes, i));
            string piece = text.substr(offsets[i], offsets[min(i + length, codes.size())] - offsets[i]);
            i += length;
            vector<string> symbols;
            for (unsigned char byte : piece) symbols.push_back(byteToSymbol[byte]);
            while (symbols.size() > 1) {
                int bestRank = INT_MAX; size_t bestIdx = 0;
                for (size_t k = 0; k + 1 < symbols.size(); k++) {
                    auto it = mergeRanks.find(symbols[k] + " " + symbols[k + 1]);
                    if (it != mergeRanks.end() && it->second < bestRank) { bestRank = it->second; bestIdx = k; }
                }
                if (bestRank == INT_MAX) break;
                symbols[bestIdx] += symbols[bestIdx + 1]; symbols.erase(symbols.begin() + bestIdx + 1);
            }
            for (auto& symbol : symbols) if (tokenIds.count(symbol)) output.push_back(tokenIds[symbol]);
        }
    }

    vector<int> encode(const string& text) {
        vector<int> output; size_t plainStart = 0;
        for (size_t i = 0; i < text.size();) {
            int match = -1;
            for (int special : specialIds) if (text.compare(i, tokens[special].size(), tokens[special]) == 0) { match = special; break; }
            if (match < 0) { i++; continue; }
            encodePlain(text.substr(plainStart, i - plainStart), output); output.push_back(match);
            i += tokens[match].size(); plainStart = i;
        }
        encodePlain(text.substr(plainStart), output);
        return output;
    }

    string decode(int token) {
        if (tokenTypes[token] == 3) return "";
        string output, text = tokens[token];
        for (size_t i = 0; i < text.size();) {
            int length = (uint8_t)text[i] < 0x80 ? 1 : (uint8_t)text[i] >> 5 == 6 ? 2 : (uint8_t)text[i] >> 4 == 14 ? 3 : 4;
            auto it = symbolToByte.find(text.substr(i, length));
            output += it != symbolToByte.end() ? string(1, (char)it->second) : text.substr(i, length);
            i += length;
        }
        return output;
    }
};

// Temperature + top-20 + top-p 0.95
static int sampleToken(const float* logits, int vocabSize, float temperature, mt19937& rng) {
    if (temperature <= 0) return max_element(logits, logits + vocabSize) - logits;
    vector<pair<float, int>> ranked(vocabSize);
    for (int i = 0; i < vocabSize; i++) ranked[i] = { logits[i], i };
    partial_sort(ranked.begin(), ranked.begin() + 20, ranked.end(), greater<>());
    vector<double> probs; double total = 0, running = 0;
    for (int i = 0; i < 20; i++) { probs.push_back(exp((ranked[i].first - ranked[0].first) / temperature)); total += probs.back(); }
    for (size_t i = 0; i < probs.size(); i++) if ((running += probs[i] / total) >= 0.95) { probs.resize(i + 1); break; }
    return ranked[discrete_distribution<int>(probs.begin(), probs.end())(rng)].second;
}

int main(int argc, char** argv) {
    if (argc < 2) { puts("usage: satella model.gguf [--ctx 8192] [--temp 0.6] [--think on|off] [--threads N]"); return 1; }
    map<string, string> options;
    for (int i = 2; i + 1 < argc; i += 2) options[argv[i]] = argv[i + 1];
    auto getOption = [&](const string& key, const string& fallback) { return options.count(key) ? options[key] : fallback; };
    if (options.count("--threads")) maxThreads = max(1, stoi(options["--threads"]));

    try {
        Model model; model.load(argv[1]);
        Tokenizer tokenizer; tokenizer.load(model.file);
        Runner runner(model, stoi(getOption("--ctx", "8192")));
        float temperature = stof(getOption("--temp", "0.6"));
        string thinkPrefix = getOption("--think", "on") == "on" ? "<think>\n" : "<think>\n\n</think>\n\n";
        mt19937 rng(random_device{}());

        if (options.count("--logits")) {
            ofstream logitsFile(options["--logits"], ios::binary);
            for (int token : tokenizer.encode(getOption("--text", "Hello"))) logitsFile.write((const char*)runner.step(token), model.vocabSize * 4);
            return 0;
        }

        string line, systemPrompt = getOption("--system", "");
        string prompt = systemPrompt.empty() ? "" : "<|im_start|>system\n" + systemPrompt + "<|im_end|>\n";
        while (cout << "\nyou> " << flush, getline(cin, line) && line != "/quit") {
            if (line.empty()) continue;
            prompt += "<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n" + thinkPrefix;
            cout << "\nmodel> " << thinkPrefix << flush;
            const float* logits = nullptr;
            for (int token : tokenizer.encode(prompt)) logits = runner.step(token);
            while (true) {
                int token = sampleToken(logits, model.vocabSize, temperature, rng);
                if (find(tokenizer.endIds.begin(), tokenizer.endIds.end(), token) != tokenizer.endIds.end() || runner.pos >= runner.maxContext) break;
                cout << tokenizer.decode(token) << flush;
                logits = runner.step(token);
            }
            prompt = "<|im_end|>\n";
            cout << "\n";
        }
    }
    catch (exception& error) {
        cerr << "error: " << error.what() << "\n";
        return 1;
    }
}