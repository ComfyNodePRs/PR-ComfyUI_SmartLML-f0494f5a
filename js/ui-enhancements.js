/** Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*
* SmartLML Configuration Settings
* Provides ComfyUI settings UI for smartlml_config.json
*/

import { app } from './comfy/index.js';

// ============================================================================
// SMARTLML CONFIGURATION SETTINGS
// ============================================================================

// Log Level Setting
app.registerExtension({
  name: "SmartLML.LogLevel",
  async init(app) {
    // Fetch current log level from config
    let currentLogLevel = "warning";
    try {
      const response = await fetch("/smartlml/config/log_level");
      if (response.ok) {
        const data = await response.json();
        currentLogLevel = data.log_level || "warning";
      }
    } catch (error) {
      console.error("[SmartLML] Failed to fetch log level:", error);
    }

    app.ui.settings.addSetting({
      id: "SmartLML.LogLevel",
      name: "📝 SmartLML Log Level",
      type: "combo",
      tooltip: "Set the logging verbosity level. Changes are saved to smartlml_config.json and applied immediately.\n\nerror: Only critical errors\nwarning: Errors + warnings\ninfo: Errors + warnings + general messages\ndebug: All messages including detailed debug info",
      defaultValue: currentLogLevel,
      options: ["error", "warning", "info", "debug"],
      async onChange(value) {
        try {
          const response = await fetch("/smartlml/config/log_level", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ log_level: value }),
          });
          
          if (response.ok) {
            const data = await response.json();
            if (data.success) {
              console.log(`[SmartLML] Log level changed to: ${value}`);
            } else {
              console.error("[SmartLML] Failed to update log level:", data.error);
            }
          } else {
            console.error("[SmartLML] Server error updating log level:", response.status);
          }
        } catch (error) {
          console.error("[SmartLML] Failed to update log level:", error);
        }
      },
    });
  },
});

// Dev Mode Setting
app.registerExtension({
  name: "SmartLML.DevMode",
  async init(app) {
    // Fetch current dev mode from config
    let currentDevMode = false;
    try {
      const response = await fetch("/smartlml/config/dev_mode");
      if (response.ok) {
        const data = await response.json();
        currentDevMode = data.dev_mode || false;
      }
    } catch (error) {
      console.error("[SmartLML] Failed to fetch dev mode:", error);
    }

    app.ui.settings.addSetting({
      id: "SmartLML.DevMode",
      name: "🛠️ SmartLML Dev Mode",
      type: "boolean",
      tooltip: "Enable development mode (loads templates from repo instead of SmartLML folder). Changes are saved to smartlml_config.json.",
      defaultValue: currentDevMode,
      async onChange(value) {
        try {
          const response = await fetch("/smartlml/config/dev_mode", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ dev_mode: value }),
          });
          
          if (response.ok) {
            const data = await response.json();
            if (data.success) {
              console.log(`[SmartLML] Dev mode ${value ? 'enabled' : 'disabled'}`);
            } else {
              console.error("[SmartLML] Failed to update dev mode:", data.error);
            }
          } else {
            console.error("[SmartLML] Server error updating dev mode:", response.status);
          }
        } catch (error) {
          console.error("[SmartLML] Failed to update dev mode:", error);
        }
      },
    });
  },
});

// LLM Model Paths and Settings
app.registerExtension({
  name: "SmartLML.LLMSettings",
  async init(app) {
    // Fetch all config values
    let config = {
      llm_models_path: "LLM",
      retry_download_attempts: 2,
      hf_token: ""
    };
    
    try {
      const response = await fetch("/smartlml/config/all");
      if (response.ok) {
        const data = await response.json();
        config.llm_models_path = data.llm_models_path || "LLM";
        config.retry_download_attempts = data.retry_download_attempts ?? 2;
        config.hf_token = data.hf_token || "";
      }
    } catch (error) {
      console.error("[SmartLML] Failed to fetch config:", error);
    }

    // LLM Models Path
    app.ui.settings.addSetting({
      id: "SmartLML.ModelsPath",
      name: "📁 SmartLML LLM Models Path",
      type: "text",
      tooltip: "Path to LLM models folder. Can be:\n- Relative to ComfyUI models folder (e.g., 'LLM' → models/LLM)\n- Absolute path (e.g., 'D:/AI/models/LLM')\n\nAbsolute path is auto-derived from this setting.",
      defaultValue: config.llm_models_path,
      async onChange(value) {
        try {
          const response = await fetch("/smartlml/config/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ llm_models_path: value }),
          });
          
          if (response.ok) {
            const data = await response.json();
            if (data.success) {
              console.log(`[SmartLML] LLM models path updated to: ${value}`);
            } else {
              console.error("[SmartLML] Failed to update LLM models path:", data.error);
            }
          }
        } catch (error) {
          console.error("[SmartLML] Failed to update LLM models path:", error);
        }
      },
    });

    // Retry Download Attempts
    app.ui.settings.addSetting({
      id: "SmartLML.RetryDownloadAttempts",
      name: "🔄 SmartLML Retry Download Attempts",
      type: "number",
      tooltip: "Number of times to retry download if hash verification fails (0 to disable auto-retry).",
      defaultValue: config.retry_download_attempts,
      async onChange(value) {
        const numValue = parseInt(value);
        if (isNaN(numValue) || numValue < 0) {
          console.error("[SmartLML] Invalid retry attempts value:", value);
          return;
        }
        
        try {
          const response = await fetch("/smartlml/config/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ retry_download_attempts: numValue }),
          });
          
          if (response.ok) {
            const data = await response.json();
            if (data.success) {
              console.log(`[SmartLML] Retry download attempts updated to: ${numValue}`);
            } else {
              console.error("[SmartLML] Failed to update retry download attempts:", data.error);
            }
          }
        } catch (error) {
          console.error("[SmartLML] Failed to update retry download attempts:", error);
        }
      },
    });

    // HuggingFace Token
    app.ui.settings.addSetting({
      id: "SmartLML.HFToken",
      name: "🔑 SmartLML HuggingFace Token",
      type: "text",
      tooltip: "Optional HuggingFace token for faster downloads. Get one at huggingface.co/settings/tokens. Leave empty to skip.",
      defaultValue: config.hf_token,
      async onChange(value) {
        try {
          const response = await fetch("/smartlml/config/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ hf_token: value }),
          });
          
          if (response.ok) {
            const data = await response.json();
            if (data.success) {
              console.log(`[SmartLML] HuggingFace token ${value ? 'updated' : 'cleared'}`);
            } else {
              console.error("[SmartLML] Failed to update HuggingFace token:", data.error);
            }
          }
        } catch (error) {
          console.error("[SmartLML] Failed to update HuggingFace token:", error);
        }
      },
    });
  },
});

// ============================================================================
// NODE APPEARANCE (COLOR/SHAPE)
// ============================================================================

app.registerExtension({
  name: "SmartLML.appearance",

  nodeCreated(node) {
    // Only apply appearance to SmartLML nodes (nodes created by this extension)
    // Match both [SmartLML] and [Eclipse] (backward compat) tags
    try {
      const title = node.title || node.constructor?.title || "";
      const comfy = node.comfyClass || "";
      const ctorType = node.constructor?.type || "";
      const nodeType = node.type || "";

      // Flexible detection: match if any identifier contains the SmartLML or Eclipse marker
      const matchesTag = (s) => 
        typeof s === 'string' && (s.includes('[SmartLML]') || s.includes('[Eclipse]'));

      const isSmartLMLNode =
        matchesTag(title) ||
        matchesTag(comfy) ||
        matchesTag(node.constructor?.title) ||
        matchesTag(ctorType) ||
        matchesTag(nodeType);

      function applyAppearanceNow() {
        node.color = "#4e4e4e";
        node.bgcolor = "#3a3a3a";
        node.shape = "box";
        node.setDirtyCanvas?.(true, true);
        node._SmartLML_appearance_applied = true;
      }

      if (isSmartLMLNode) {
        // Don't overwrite if we've already applied appearance
        if (node._SmartLML_appearance_applied) {
          // already applied, nothing to do
        } else {
          // Record initial colors so we can detect if something/user changed them
          if (node._SmartLML_initial_bgcolor === undefined)
            node._SmartLML_initial_bgcolor = node.bgcolor;
          if (node._SmartLML_initial_color === undefined)
            node._SmartLML_initial_color = node.color;

          // Only apply if the node's current colors still equal the initial values (i.e., not user-customized)
          const stillDefault =
            node.bgcolor === node._SmartLML_initial_bgcolor &&
            node.color === node._SmartLML_initial_color;
          if (stillDefault) {
            applyAppearanceNow();
          }

          // One short re-check to handle cases where node construction finishes after this hook
          setTimeout(() => {
            if (node._SmartLML_appearance_applied) return;
            const stillDefaultLater =
              node.bgcolor === node._SmartLML_initial_bgcolor &&
              node.color === node._SmartLML_initial_color;
            if (stillDefaultLater) {
              applyAppearanceNow();
            } else {
              // Someone changed the color already, don't overwrite
            }
          }, 50);
        }
      }
    } catch (e) {
      // if node doesn't expose expected properties or other unexpected error, don't modify it
      // swallow errors silently
    }
  },
});
