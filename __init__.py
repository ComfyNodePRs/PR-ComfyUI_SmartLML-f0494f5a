# ComfyUI_SmartLML Extension Loader
#
# Smart Language Model Loader - Unified vision-language AI with QwenVL, Mistral,
# Florence-2 via Transformers, Docker (vLLM/SGLang/Ollama/llama.cpp), and GGUF backends.
#
# Author: r-vage
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
WEB_DIRECTORY = "./js"

import importlib.util
import os
import json
import __main__
from .core import version
from .core.logger import log, cstr

from typing import Any, Dict, Type

NODE_CLASS_MAPPINGS: Dict[str, Type[Any]] = {}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {}

log.msg("SmartLML", f"Version: {version}")

# Initialize LLM paths early (before any SmartLM operations)
# This ensures config exists and detects the correct LLM folder for the user's ComfyUI installation
try:
    from .core.smartlm_templates import ensure_config_exists, initialize_llm_paths
    ensure_config_exists()  # Create config with defaults if missing
    initialize_llm_paths()  # Auto-detect and update LLM paths
except Exception as e:
    log.warning("SmartLML", f"Could not initialize LLM paths: {e}")

# Florence-2 wrapper check
try:
    from .core import florence2_wrapper
    if not florence2_wrapper.FLORENCE2_CUSTOM_AVAILABLE and florence2_wrapper.transformers_version < (5, 0):
        log.msg("Florence-2", "Tip: Install comfyui-florence2 extension for better compatibility")
except Exception as e:
    log.warning("Florence-2 Wrapper", f"Failed to load: {e}")

# Quick Docker check (without loading full vllm_docker module)
try:
    import subprocess
    result = subprocess.run(
        ["docker", "--version"],
        capture_output=True,
        timeout=2,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0
    )
    if result.returncode == 0:
        version = result.stdout.strip()
        log.msg("Docker", f"✓ {version}")
except FileNotFoundError:
    pass  # Docker not installed - silent
except Exception:
    pass  # Any other error - silent

def get_ext_dir(subpath=None, mkdir=False):
    dir = os.path.dirname(__file__)
    if subpath is not None:
        dir = os.path.join(dir, subpath)
    dir = os.path.abspath(dir)
    if mkdir and not os.path.exists(dir):
        os.makedirs(dir)
    return dir

# Initialize SmartLML folder structure with templates (one-time copy on first run)
from .core.common import copy_prompt_files_once
import sys

comfyui_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
eclipse_dir = os.path.join(comfyui_root, 'models', 'Eclipse')  # backward compat user data path

# Copy templates to models/Eclipse/ structure
repo_templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
repo_smartlm_dir = os.path.join(repo_templates_dir, 'smartlm_templates')
repo_config_dir = os.path.join(repo_templates_dir, 'config')

user_smartlm_dir = os.path.join(eclipse_dir, 'smartlm_templates')
user_config_dir = os.path.join(eclipse_dir, 'config')

# Check if force_update or dev_mode is enabled in config
force_update = False
dev_mode = False
config_file = os.path.join(os.path.dirname(__file__), 'smartlml_config.json')
if os.path.exists(config_file):
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
            force_update = config_data.get('_force_update', False)
            dev_mode = config_data.get('dev_mode', False)
    except Exception:
        pass

# Dev mode: skip all template copying (work directly with repo templates)
if dev_mode:
    log.msg("SmartLML", "Dev mode enabled - using repo templates directly")
else:
    # smartlm_templates: copy on first run (folder doesn't exist OR is empty) OR force update
    def is_folder_empty_or_missing(folder_path):
        if not os.path.exists(folder_path):
            return True
        try:
            json_files = [f for f in os.listdir(folder_path) if f.endswith('.json') and os.path.isfile(os.path.join(folder_path, f))]
            return len(json_files) == 0
        except Exception:
            return True
    
    smartlm_folder_empty = is_folder_empty_or_missing(user_smartlm_dir)
    
    if smartlm_folder_empty:
        if os.path.exists(repo_smartlm_dir):
            copy_prompt_files_once(repo_smartlm_dir, user_smartlm_dir, force=True)
    elif force_update:
        import shutil
        try:
            repo_templates = set()
            if os.path.exists(repo_smartlm_dir):
                repo_templates = {item for item in os.listdir(repo_smartlm_dir) 
                                if os.path.isfile(os.path.join(repo_smartlm_dir, item)) and item.endswith('.json')}
            
            deleted_count = 0
            for item in os.listdir(user_smartlm_dir):
                if item in repo_templates:
                    item_path = os.path.join(user_smartlm_dir, item)
                    if os.path.isfile(item_path):
                        os.remove(item_path)
                        deleted_count += 1
            
            copied_count = 0
            for item in repo_templates:
                src = os.path.join(repo_smartlm_dir, item)
                dst = os.path.join(user_smartlm_dir, item)
                shutil.copy2(src, dst)
                copied_count += 1
            
            log.msg("SmartLML", f"Force updated {copied_count} repo template(s), preserved user templates")
        except Exception as e:
            log.warning("SmartLML", f"Could not fully update templates: {e}")

    # Config files: copy on first run OR force update
    if force_update or not os.path.exists(user_config_dir):
        os.makedirs(user_config_dir, exist_ok=True)
        if force_update and os.path.exists(repo_config_dir):
            import shutil
            skip_files = {'smartlm_prompt_defaults.json', 'llm_few_shot_training.json'}
            for item in os.listdir(repo_config_dir):
                if item not in skip_files:
                    src = os.path.join(repo_config_dir, item)
                    dst = os.path.join(user_config_dir, item)
                    if os.path.isfile(src):
                        shutil.copy2(src, dst)
            log.msg("SmartLML", "Force updated config files")

    # Reset force_update flag after updates are complete
    if force_update:
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            config_data['_force_update'] = False
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=2)
        except Exception as e:
            log.warning("SmartLML", f"Could not reset _force_update flag: {e}")

# Load node modules from py/ folder
py = get_ext_dir("py")
files = os.listdir(py)
for file in files:
    if not file.endswith(".py"):
        continue
    name = os.path.splitext(file)[0]
    imported_module = importlib.import_module(f".py.{name}", __name__)
    try:
        NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **imported_module.NODE_CLASS_MAPPINGS}
        NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **imported_module.NODE_DISPLAY_NAME_MAPPINGS}
    except Exception:
        pass

# Initialize server endpoints
try:
    from .core.server_endpoints import initialize_endpoints
    initialize_endpoints()
except Exception as e:
    log.warning("SmartLML", f"Failed to initialize server endpoints: {e}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]