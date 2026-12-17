    // Read the authoritative slot keys without importing the device CLOCK into the host LRU.
    void snapshot_slots(int64_t next_tokens) const {
        if (!seed_check || no_alloc) {
            return;
        }
        FILE * out = fopen("slots.bin", "ab");
        GGML_ASSERT(out);
        GGML_ASSERT(fwrite(&next_tokens, sizeof(next_tokens), 1, out) == 1);
        for (const group & g : groups) {
            GGML_ASSERT(g.n_slots > 0 && g.dev_lookup && !g.dev.dev_newer);
            std::vector<int32_t> keys = g.lru.key_of;
            if (g.dev_newer) {
                ggml_backend_synchronize(devices[g.id].backend);
                ggml_backend_tensor_get(g.state, keys.data(), n_hdr*sizeof(int32_t), keys.size()*sizeof(int32_t));
            }
            GGML_ASSERT(fwrite(keys.data(), sizeof(int32_t), keys.size(), out) == keys.size());
        }
        GGML_ASSERT(fclose(out) == 0);
    }

