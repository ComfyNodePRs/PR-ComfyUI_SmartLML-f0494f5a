# TODO: Remove model_family Selection — Migration Plan

## Goal
Replace the static `model_family` dropdown with auto-detection from `config.json`, making the loader future-proof for new model architectures without code changes.

## Current State
- `model_family` is a dropdown with: Auto Detect, Mistral, Qwen, Florence, LLaVA, LLM (Text-Only)
- Auto Detect is default and resolves from `config.json` after download (Phase 1 done)
- Family controls 3 things: model loading class, generation prompt format, UI widget visibility

---

## Phase 1: Auto Detect Default ✅ DONE
- [x] Added `AUTO_DETECT` to `ModelFamily` enum in `core/smartlm_types.py`
- [x] Changed default widget value from "Mistral" to "Auto Detect" in `py/RvLoader_SmartLML.py`
- [x] Resolution after model download in `execute()` (HuggingFace no-template path)
- [x] Resolution after model_path in `execute()` (Local + HuggingFace with-template paths)
- [x] Safety fallback in `load_model_with_backend()` — resolves before METHOD_SUPPORT check
- [x] Graceful fallback: if detected family unsupported by chosen method, falls back to Transformers keeping detected family (preserves vision)
- [x] Florence task resolution deferred when Auto Detect, runs after family resolved

---

## Phase 2: Unify Transformers Loading (VLM Loader) ✅ DONE
**Goal:** Merge Qwen/Mistral Transformers loading paths into one `_load_vlm_transformers()`
**Effort:** 2-3 days | **Risk:** Medium | **Impact:** Reduced ~460 lines of duplicate code to single ~260-line function

### Why
Qwen and Mistral loading are nearly identical:
1. Both try `AutoModelForVision2Seq` (transformers < 5.0)
2. Both fall back to `config.architectures[0]` (transformers >= 5.0)
3. Both have identical quantization handling (4bit/8bit/FP8/auto)
4. LLaVA already auto-detects between LLaVA vs Mllama via `detect_llava_or_mllama()`

### Tasks
- [x] Create `_load_vlm_transformers(model_path, quantization, attn_impl, **kwargs)` in `smartlm_base.py`
  - Reads `config.json` → gets `architectures[0]` and `model_type`
  - Tries `AutoModelForVision2Seq` → fallback to `getattr(transformers, architectures[0])` → `AutoModel`
  - Handles quantization (4bit/8bit/FP8/auto) with VRAM management and offloading
  - Handles `device_map` selection (quantized vs non-quantized)
  - Handles pre-quantized model detection
  - Returns `(model, processor, ModelType)`
- [x] Create `_detect_vlm_model_type(config_data)` helper for config.json → ModelType detection
- [x] Migrate Qwen loading to use `_load_vlm_transformers()` (replaced ~140 lines → single call)
- [x] Migrate Mistral loading to use `_load_vlm_transformers()` (replaced ~320 lines → single call)
- [x] Handle Mistral-specific quirks in the unified loader:
  - Config patching for transformers < 5.0 (model_type, tie_word_embeddings) — detected from config.json
  - Tokenizer class fix (TokenizersBackend → PreTrainedTokenizerFast) — applied generically
  - lm_head tying after config patching — only when `config_patched=True`
  - `trust_remote_code=True` — applied to all VLMs (harmless for Qwen)
- [x] Handle Qwen-specific quirks (now shared with all VLMs):
  - `low_cpu_mem_usage=True` — applied to all VLMs (harmless for Mistral)
  - VRAM management with offloading for 4bit/8bit — now shared (was Mistral-only)
- [x] Unified FP8 handling: error if transformers < 5.0, use FineGrainedFP8Config if 5.0+
- [x] Chat template fallback from tokenizer — now shared for all VLMs
- [x] Keep Florence loading SEPARATE — its wrapper (`florence2_wrapper`) is fundamentally different
- [x] Keep LLM (Text-Only) loading SEPARATE — uses `AutoModelForCausalLM` (text-only, no vision)
- [x] `ModelType` return values derived from config.json via `_detect_vlm_model_type()`
- [ ] LLaVA/Mllama loading stays separate for now (too many unique quirks: vision_tower skip, lm_head resize, SigLIP patch, custom llava package)
- [ ] Test with: Qwen2.5-VL, Mistral-Small-3.1, LLaVA-1.5, Llama-3.2-Vision, a text-only LLM, Florence-2

### Improvements from unification
- **VRAM management** now applies to Qwen 4bit/8bit too (was Mistral-only, used `device_map={"":0}` for Qwen)
- **Chat template fallback** from tokenizer now applies to all VLMs (was Mistral-only)
- **Config-driven detection** — model_type/arch from config.json, not family enum
- **Future VLM support** — new models just work if they follow AutoModelForVision2Seq pattern

### Files modified
- `core/smartlm_base.py` — Added `_detect_vlm_model_type()`, `_load_vlm_transformers()`, replaced Qwen+Mistral blocks

---

## Phase 3: Unify Generation with `apply_chat_template()`
**Goal:** Merge `_generate_mistral3`, `_generate_qwenvl`, `_generate_llava`, `_generate_mllama` into one function
**Effort:** 4-5 days | **Risk:** High | **Impact:** Reduces ~600 lines, future-proofs for new VLMs

### Why
Modern transformers `processor.apply_chat_template(messages, images=...)` handles per-model formatting automatically:
- Image placeholder insertion (model-specific)
- System prompt support
- Chat template formatting (from tokenizer_config.json)

### Tasks
- [ ] Create `_generate_vlm(smart_lm_instance, image, prompt, max_tokens, ...)` 
  - Build standard `messages` format: `[{"role":"system","content":...}, {"role":"user","content":[image, text]}]`
  - Use `processor.apply_chat_template(messages, images=[image_pil], ...)` for input preparation
  - Call `model.generate(**inputs, ...)`
  - Decode with `processor.decode(output)`
- [ ] Migrate `_generate_mistral3` to unified generator
- [ ] Migrate `_generate_qwenvl` to unified generator
  - **Blocker:** Qwen has unique video frame handling (`{"type":"video","video":frames}`)
  - May need special case for video input
- [ ] Migrate `_generate_llava` to unified generator
  - LLaVA uses `<image>` token — handled by processor.apply_chat_template
- [ ] Migrate `_generate_mllama` to unified generator  
  - Similar to Mistral3 message format
- [ ] Keep `_generate_florence2` SEPARATE — task-based paradigm, not chat
- [ ] Keep `_generate_llm` SEPARATE — text-only, uses `apply_chat_template` without images
- [ ] Test with all model families including edge cases:
  - Text-only prompts on vision models (llm_mode)
  - Video input on Qwen
  - Detection tasks on Florence (should remain unchanged)
  - Models with custom chat templates

### Known Blockers
- **Qwen video support**: Unique video frame preprocessing, can't use generic image path
- **Florence**: Completely different paradigm (task IDs, not chat). Always separate.
- **Older LLaVA models**: May not support `apply_chat_template` properly
- **KV cache clearing**: Each family has slightly different cache cleanup needs

### Files to modify
- `core/smartlm_transformers.py` — All `_generate_*` functions
- `py/RvLoader_SmartLML.py` — Generation routing in `execute()` (lines ~900-2000)

---

## Phase 4: Replace Dropdown with Auto-Detected Label
**Goal:** Remove `model_family` from user-facing dropdown, show detected profile as info label
**Effort:** 1 day | **Risk:** Low | **Impact:** Cleaner UX

### Tasks
- [ ] Remove `model_family` from `INPUT_TYPES` required widgets
- [ ] Add internal `_detected_family` that's resolved from config.json / template
- [ ] In JS frontend, show detected family as read-only info text on the node
- [ ] Keep family as internal concept for routing (still used in code, just not user-selectable)
- [ ] Templates still store `model_family` — used as initial hint, overridden by detection
- [ ] Add override mechanism for edge cases (GGUF without config.json)
  - Option A: "Override Family" in Advanced Options node
  - Option B: Editable template field

### Files to modify
- `py/RvLoader_SmartLML.py` — Remove from INPUT_TYPES, add internal resolution
- `js/smart-loader-lm-v2.js` — Show detected label instead of dropdown
- `core/smartlm_types.py` — Keep `ModelFamily` enum for internal use

---

## What Cannot Be Auto-Detected (Always Needs Family/Config)

| Concern | Why |
|---------|-----|
| Florence tasks | Different prompt paradigm (task IDs, not chat). Detection from model_type works. |
| GGUF mmproj pairing | GGUF files have no config.json. Need filename inference or user specification. |
| Docker model naming | Ollama uses registry names, not HF repos. Template/family helps route. |
| Backend-specific quirks | Mllama: exclude vision_tower from BnB. Mistral: no BnB in vLLM. |

---

## Current `model_family` Usage Map

### `py/RvLoader_SmartLML.py`
- **Line ~250**: Widget definition (dropdown)
- **Line ~397**: Florence task resolution (skip for Auto Detect)
- **Line ~529**: Temp template creation (model_family field)
- **Line ~548**: Early Auto Detect resolution (HuggingFace no-template path)
- **Line ~581**: `has_vision = model_family in ("Qwen", "Mistral", "LLaVA", "Florence")`
- **Line ~596**: Florence-specific auto_task handling
- **Line ~662**: `create_auto_template(widget_model_family=model_family)`
- **Line ~685**: General Auto Detect resolution (Local + HF with-template)
- **Line ~713**: `needs_mmproj = model_family in ("Qwen", "LLaVA", "Mistral")`
- **Line ~752**: `template_has_vision = model_family in (...)`
- **Line ~893**: Image routing based on family
- **Line ~904+**: Generation routing: Qwen→1178, Florence→1345, Mistral→1644, LLM→1788, LLaVA→1996

### `core/smartlm_base.py`
- **Line ~1000**: `ModelFamily(model_family)` enum parse
- **Line ~1004**: Auto Detect resolution
- **Line ~1013**: METHOD_SUPPORT_V2 validation
- **Line ~1037+**: Per-backend routing (vLLM: Mistral/Qwen/LLM, GGUF: Qwen/LLaVA/LLM, etc.)
- **Line ~1938+**: Transformers loading: Qwen, Florence, Mistral, LLM, LLaVA/Mllama

### `core/smartlm_transformers.py`
- **Line ~462**: `generate_transformers()` — routes to `_generate_*` by family
- **Line ~512-555**: Family-specific generation function dispatch

### `core/smartlm_types.py`
- **Line ~48-54**: `ModelFamily` enum
- **Line ~96-108**: `METHOD_SUPPORT_V2` matrix
- **Line ~162-278**: `get_model_family_from_name()` — config.json detection

### `js/smart-loader-lm-v2.js`
- **Line ~115**: `filterModelsByMethodAndFamily()` — filters local model dropdown
- **Line ~629**: `updateWidgetVisibility()` — hides/shows widgets based on family
- **Line ~1165**: `FAMILY_TO_MODEL_TYPE` mapping for Advanced Options sync
- **Line ~1385**: Template loading → sets model_family widget
