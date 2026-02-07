import { app } from "../../scripts/app.js";
import {
    debounce,
    isNodeVisible,
    canvasDirtyBatcher
} from './widget-performance-utils.js';

// Default parameter values for each model type
// Based on official model documentation and best practices:
// - Mistral: Uses low temperature (0.15) per official vLLM examples for accurate responses
// - Florence2: Uses num_beams=3 with do_sample=False for deterministic structured output
// - Qwen: Balanced settings for creative vision-language tasks
// - LLM: Higher repetition_penalty to avoid loops in text generation
const DEFAULT_PARAMS = {
    "All": {
        "device": "cuda",
        "use_torch_compile": false,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50,
        "num_beams": 1,
        "do_sample": true,
        "repetition_penalty": 1.0,
        "frame_count": 8,
        "convert_to_bboxes": false
    },
    "QwenVL": {
        // Qwen2.5-VL: Good for creative descriptions, video analysis
        // Default HF settings work well - balanced temperature for varied outputs
        "device": "cuda",
        "use_torch_compile": false,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "num_beams": 1,          // Beam search not typically used with sampling
        "do_sample": true,
        "repetition_penalty": 1.05,  // Slight penalty to avoid repetition
        "frame_count": 8         // Default frames for video analysis
    },
    "LLaVA": {
        // LLaVA/Mllama (Llama 3.2 Vision): Lower temperature for factual vision responses
        // Official examples use greedy decoding or low temp; higher rep penalty to prevent loops
        "device": "cuda",
        "use_torch_compile": false,
        "temperature": 0.6,      // Lower than QwenVL for more factual outputs
        "top_p": 0.9,
        "top_k": 0,              // Disabled - official examples don't use top_k
        "num_beams": 1,          // No beam search needed with instruction tuning
        "do_sample": true,
        "repetition_penalty": 1.15  // Higher penalty to prevent repetition loops
    },
    "Mistral": {
        // Mistral/Pixtral: Official docs recommend temperature=0.15 for accuracy
        // Higher temperatures (0.5-0.7) for creative tasks
        "device": "cuda",
        "use_torch_compile": false,
        "temperature": 0.15,     // Low temp per official Mistral docs for accurate output
        "top_p": 0.9,
        "top_k": 50,
        "num_beams": 1,
        "do_sample": true,
        "repetition_penalty": 1.0
    },
    "Florence2": {
        // Florence-2: Deterministic output for structured tasks (detection, OCR)
        // Official code uses num_beams=3, do_sample=False
        "device": "cuda",
        "use_torch_compile": false,
        "num_beams": 3,          // Per official Florence-2 generation config
        "do_sample": false,      // Deterministic for structured outputs
        "convert_to_bboxes": false
    },
    "LLM": {
        // Text-only LLMs: Higher repetition penalty to prevent loops
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 50,
        "repetition_penalty": 1.15  // Higher penalty for text generation
    }
};

// Load defaults from config file
async function loadAdvancedDefaults() {
    try {
        const response = await fetch("/eclipse/smartlml_advanced_defaults");
        if (response.ok) {
            return await response.json();
        }
    } catch (e) {
        console.warn("[SmartLML] Could not load advanced defaults, using built-in defaults:", e);
    }
    return DEFAULT_PARAMS;
}

// Language Model Advanced Options - Widget visibility based on model type
app.registerExtension({
    name: "SmartLML.SmartLoaderLMAdvancedOptions",
    
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "Pipe Out LM Advanced Options [SmartLML]" ||
            nodeData.name === "Pipe Out LM Advanced Options [Eclipse]") {
            
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = async function() {
                const result = onNodeCreated?.apply(this, arguments);
                
                // Load default parameters from config
                const configDefaults = await loadAdvancedDefaults();
                
                // Parameter support matrix
                const parameterSupport = {
                    "All": {
                        "device": true,
                        "use_torch_compile": true,
                        "temperature": true,
                        "top_p": true,
                        "top_k": true,
                        "num_beams": true,
                        "do_sample": true,
                        "repetition_penalty": true,
                        "frame_count": true,
                        "convert_to_bboxes": true
                    },
                    "QwenVL": {
                        "device": true,
                        "use_torch_compile": true,
                        "temperature": true,  // GGUF only, but show for simplicity
                        "top_p": true,
                        "top_k": true,  // GGUF only
                        "num_beams": true,
                        "do_sample": true,
                        "repetition_penalty": true,
                        "frame_count": true,
                        "convert_to_bboxes": false
                    },
                    "LLaVA": {
                        "device": true,
                        "use_torch_compile": true,
                        "temperature": true,
                        "top_p": true,
                        "top_k": true,
                        "num_beams": true,
                        "do_sample": true,
                        "repetition_penalty": true,
                        "frame_count": false,  // No video support
                        "convert_to_bboxes": false
                    },
                    "Mistral": {
                        "device": true,
                        "use_torch_compile": true,
                        "temperature": true,
                        "top_p": true,
                        "top_k": true,
                        "num_beams": true,
                        "do_sample": true,
                        "repetition_penalty": true,
                        "frame_count": false,  // No video support
                        "convert_to_bboxes": false
                    },
                    "Florence2": {
                        "device": true,
                        "use_torch_compile": true,
                        "temperature": false,
                        "top_p": false,
                        "top_k": false,
                        "num_beams": true,
                        "do_sample": true,
                        "repetition_penalty": false,  // Not used by Florence2
                        "frame_count": false,
                        "convert_to_bboxes": true
                    },
                    "LLM": {
                        "device": false,  // LLM is GGUF-only, no device selection
                        "use_torch_compile": false,
                        "temperature": true,
                        "top_p": true,
                        "top_k": true,
                        "num_beams": false,
                        "do_sample": false,
                        "repetition_penalty": true,
                        "frame_count": false,
                        "convert_to_bboxes": false
                    }
                };
                
                // Helper to get widget by name
                const getWidget = (name) => {
                    return this.widgets?.find(w => w.name === name);
                };
                
                // Helper to set widget visibility
                const setWidgetVisible = (name, visible) => {
                    const widget = getWidget(name);
                    if (!widget) return;
                    
                    if (visible) {
                        // Show widget - restore original type
                        if (widget.origType) {
                            widget.type = widget.origType;
                            // Don't delete origType - keep it in case we hide again later
                        } else if (widget.type === "converted-widget") {
                            // Widget is hidden but origType wasn't saved - this shouldn't happen
                            // Default to restoring based on widget name patterns
                            widget.type = widget.name.includes("temperature") || widget.name.includes("top_p") || widget.name.includes("repetition_penalty") ? "number" : widget.type;
                            widget.origType = widget.type;
                        }
                        delete widget.computeSize;
                        widget.hidden = false; // Make sure widget is visible
                    } else {
                        // Hide widget - save original type first
                        if (widget.type !== "converted-widget" && !widget.origType) {
                            widget.origType = widget.type;
                        }
                        widget.type = "converted-widget";
                        widget.computeSize = () => [0, -4];
                        widget.hidden = true; // Hide widget from rendering
                    }
                };
                
                // Apply default parameters from config
                const applyDefaults = (modelType) => {
                    const defaults = configDefaults[modelType] || DEFAULT_PARAMS[modelType];
                    if (!defaults) return;
                    
                    // Apply each default value if widget exists
                    for (const [param, defaultValue] of Object.entries(defaults)) {
                        const widget = getWidget(param);
                        if (widget && widget.value !== undefined) {
                            // Only update if widget hasn't been modified from its previous default
                            // This is a simple approach - just update the value
                            widget.value = defaultValue;
                        }
                    }
                };
                
                // Update visibility based on model type
                const updateVisibility = (skipPerformanceChecks = false) => {
                    // Performance: Skip if node is not visible
                    if (!skipPerformanceChecks && !isNodeVisible(this)) {
                        return;
                    }
                    
                    const modelTypeWidget = getWidget("model_type");
                    if (!modelTypeWidget) return;
                    
                    const selectedType = modelTypeWidget.value || "All";
                    const supportMatrix = parameterSupport[selectedType] || parameterSupport["All"];
                    
                    // Apply default parameters for this model type
                    applyDefaults(selectedType);
                    
                    // Update visibility for all parameters except model_type
                    for (const [param, isSupported] of Object.entries(supportMatrix)) {
                        setWidgetVisible(param, isSupported);
                    }
                    
                    // Always show model_type itself
                    setWidgetVisible("model_type", true);
                    
                    // Smart resize using requestAnimationFrame for better performance
                    requestAnimationFrame(() => {
                        const computedSize = this.computeSize();
                        const currentSize = this.size;
                        
                        // Set minimum size
                        const minWidth = 259;
                        const minHeight = 100;
                        
                        // Preserve current width (only enforce minimum), adjust height to computed size
                        let newWidth = Math.max(currentSize[0], minWidth);
                        // Always add padding as computeSize doesn't account for all spacing
                        let padding = 5;
                        let newHeight = Math.max(computedSize[1] + padding, minHeight);
                        
                        // Always resize to match computed size to ensure proper widget display
                        this.setSize([newWidth, newHeight]);
                        
                        canvasDirtyBatcher.markDirty(this, true, false);
                    });
                };
                
                // Create debounced version to prevent rapid-fire updates
                const debouncedUpdateVisibility = debounce(updateVisibility, 100);
                
                // Override onResize to enforce minimum size based on computed size
                const originalOnResize = this.onResize;
                this.onResize = function(size) {
                    // Compute minimum size needed for all widgets
                    const computedSize = this.computeSize();
                    const minWidth = 259;
                    // Always add padding as computeSize doesn't account for all spacing
                    const padding = 5;
                    const minHeight = Math.max(computedSize[1] + padding, 100);
                    
                    // Enforce minimum dimensions
                    size[0] = Math.max(size[0], minWidth);
                    size[1] = Math.max(size[1], minHeight);
                    
                    if (originalOnResize) {
                        return originalOnResize.apply(this, [size]);
                    }
                };
                
                // Auto-save function - saves changed parameter values to config
                const autoSaveDefaults = async () => {
                    const modelTypeWidget = getWidget("model_type");
                    if (!modelTypeWidget) return;
                    
                    const modelType = modelTypeWidget.value || "All";
                    const supportMatrix = parameterSupport[modelType] || parameterSupport["All"];
                    
                    // Collect values for supported parameters
                    const updates = { model_type: modelType };
                    
                    for (const [param, isSupported] of Object.entries(supportMatrix)) {
                        if (!isSupported) continue;
                        
                        const widget = getWidget(param);
                        if (widget && widget.value !== undefined) {
                            updates[param] = widget.value;
                        }
                    }
                    
                    // Send updates to server
                    try {
                        const response = await fetch('/eclipse/smartlml_advanced_defaults', {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify(updates)
                        });
                        
                        if (!response.ok) {
                            console.error(`[SmartLM Advanced] Auto-save failed: ${response.status}`);
                        }
                    } catch (e) {
                        console.error(`[SmartLM Advanced] Auto-save error:`, e);
                    }
                };
                
                // Hook into all parameter widgets to trigger auto-save
                const paramWidgets = [
                    "device", "use_torch_compile", "temperature", "top_p", "top_k",
                    "num_beams", "do_sample", "repetition_penalty", "frame_count", "convert_to_bboxes"
                ];
                
                paramWidgets.forEach(widgetName => {
                    const widget = getWidget(widgetName);
                    if (widget) {
                        const originalCallback = widget.callback;
                        widget.callback = function() {
                            if (originalCallback) {
                                originalCallback.apply(this, arguments);
                            }
                            // Auto-save when parameter changes
                            autoSaveDefaults();
                        };
                    }
                });
                
                // Initial visibility update - run synchronously to prevent race condition with widget callbacks
                if (!this._SmartLML_initialized) {
                    this._SmartLML_initialized = true;
                    // Critical: Run this synchronously before any widget callbacks can fire
                    updateVisibility(true);
                }
                
                // NOTE: setupLazyInit removed - state is already set, no need to recalculate on redraw
                // Widget visibility persists in memory and onConfigure handles workflow loads
                
                // Hook into model_type widget callback
                const modelTypeWidget = getWidget("model_type");
                if (modelTypeWidget) {
                    const originalCallback = modelTypeWidget.callback;
                    modelTypeWidget.callback = function() {
                        if (originalCallback) {
                            originalCallback.apply(this, arguments);
                        }
                        updateVisibility();
                        // Don't auto-save when model type changes - defaults are just applied
                        // Auto-save only triggers when user manually changes a parameter value
                    };
                }
                
                return result;
            };
        }
    }
});
