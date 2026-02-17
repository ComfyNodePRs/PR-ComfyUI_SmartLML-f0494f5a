# SmartLML Server Endpoints
#
# Centralized REST API endpoints for SmartLML functionality:
# - Config management (log level, dev mode, LLM paths)
# - SmartLM template management
# - SmartLM model discovery and search
# - Docker backend configuration
# - Advanced defaults

import json
import os
import shutil
from typing import Optional

import folder_paths #type: ignore
from server import PromptServer #type: ignore
from aiohttp import web #type: ignore

from .logger import log
from .smartlm_templates import get_llm_models_path, get_config_value


def is_safe_filename(filename: str) -> bool:
    # Validate filename to prevent path traversal attacks.
    # Returns True if filename is safe (no path separators or traversal).
    if not filename:
        log.warning("Security", "Blocked empty filename")
        return False
    if '..' in filename or '/' in filename or '\\' in filename:
        log.warning("Security", f"Blocked path traversal attempt in filename: {filename}")
        return False
    if '\x00' in filename:
        log.warning("Security", f"Blocked null byte in filename: {repr(filename)}")
        return False
    return True


class SmartLMLConfigEndpoints:
    # Config management endpoints for SmartLML.

    def __init__(self):
        self.extension_root = os.path.dirname(os.path.dirname(__file__))
        self._register_endpoints()

    def _register_endpoints(self):

        # ==================== CONFIG ====================

        @PromptServer.instance.routes.get("/smartlml/config/log_level")
        async def get_log_level(request):
            from .smartlm_templates import get_config_value
            log_level = get_config_value("log_level", "warning")
            return web.json_response({"log_level": log_level})

        @PromptServer.instance.routes.post("/smartlml/config/log_level")
        async def set_log_level(request):
            try:
                data = await request.json()
                log_level = data.get("log_level", "").lower()

                valid_levels = ["error", "warning", "info", "debug"]
                if log_level not in valid_levels:
                    return web.json_response(
                        {"success": False, "error": f"Invalid log level. Must be one of: {', '.join(valid_levels)}"},
                        status=400
                    )

                from .smartlm_templates import update_config_value
                success = update_config_value("log_level", log_level)

                if success:
                    from .logger import log
                    log._reload_config()
                    return web.json_response({"success": True, "log_level": log_level})
                else:
                    return web.json_response({"success": False, "error": "Failed to update config"}, status=500)
            except Exception as e:
                return web.json_response({"success": False, "error": str(e)}, status=500)

        @PromptServer.instance.routes.get("/smartlml/config/dev_mode")
        async def get_dev_mode(request):
            from .smartlm_templates import get_config_value
            dev_mode = get_config_value("dev_mode", False)
            return web.json_response({"dev_mode": dev_mode})

        @PromptServer.instance.routes.post("/smartlml/config/dev_mode")
        async def set_dev_mode(request):
            try:
                data = await request.json()
                dev_mode = data.get("dev_mode")

                if not isinstance(dev_mode, bool):
                    return web.json_response(
                        {"success": False, "error": "Invalid dev_mode. Must be true or false"},
                        status=400
                    )

                from .smartlm_templates import update_config_value
                success = update_config_value("dev_mode", dev_mode)

                if success:
                    return web.json_response({"success": True, "dev_mode": dev_mode})
                else:
                    return web.json_response({"success": False, "error": "Failed to update config"}, status=500)
            except Exception as e:
                return web.json_response({"success": False, "error": str(e)}, status=500)

        @PromptServer.instance.routes.get("/smartlml/config/all")
        async def get_all_config(request):
            from .smartlm_templates import get_config_value
            return web.json_response({
                "log_level": get_config_value("log_level", "warning"),
                "dev_mode": get_config_value("dev_mode", False),
                "llm_models_path": get_config_value("llm_models_path", "LLM"),
                "retry_download_attempts": get_config_value("retry_download_attempts", 2),
                "hf_token": get_config_value("hf_token", "")
            })

        @PromptServer.instance.routes.post("/smartlml/config/update")
        async def update_config(request):
            try:
                data = await request.json()
                from .smartlm_templates import update_config_value

                valid_keys = ["llm_models_path", "retry_download_attempts", "hf_token"]
                updated = {}

                for key, value in data.items():
                    if key not in valid_keys:
                        continue

                    if key == "retry_download_attempts":
                        if not isinstance(value, int) or value < 0:
                            return web.json_response(
                                {"success": False, "error": "retry_download_attempts must be a non-negative integer"},
                                status=400
                            )
                    elif key in ["llm_models_path", "hf_token"]:
                        if not isinstance(value, str):
                            return web.json_response(
                                {"success": False, "error": f"{key} must be a string"},
                                status=400
                            )

                    if update_config_value(key, value):
                        updated[key] = value
                    else:
                        return web.json_response(
                            {"success": False, "error": f"Failed to update {key}"},
                            status=500
                        )

                return web.json_response({"success": True, "updated": updated})
            except Exception as e:
                return web.json_response({"success": False, "error": str(e)}, status=500)

        log.msg("", "Registered config endpoints")


class SmartLMLTemplateEndpoints:
    # SmartLM template, model discovery, and Docker config endpoints.

    def __init__(self):
        self.extension_root = os.path.dirname(os.path.dirname(__file__))
        self.user_data_dir = os.path.join(folder_paths.models_dir, "Eclipse")
        self.user_smartlm_dir = os.path.join(self.user_data_dir, "smartlm_templates")
        self.repo_smartlm_dir = os.path.join(self.extension_root, "templates", "smartlm_templates")
        self.config_path = os.path.join(self.extension_root, "smartlml_config.json")

        self._register_endpoints()

    def _get_dev_mode(self) -> bool:
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    return config.get('dev_mode', False)
        except Exception:
            pass
        return False

    def _register_endpoints(self):

        # ==================== DOCKER CONFIG ====================

        @PromptServer.instance.routes.get("/smartlml/docker_config")
        async def get_docker_config(request):
            config_path = os.path.join(self.extension_root, "docker_config.json")
            try:
                if os.path.exists(config_path):
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config = json.load(f)

                    return web.json_response({
                        "vllm": {
                            "startup_timeout": config.get("vllm", {}).get("startup_timeout", 600),
                            "request_timeout": config.get("vllm", {}).get("request_timeout", 300),
                        },
                        "sglang": {
                            "startup_timeout": config.get("sglang", {}).get("startup_timeout", 300),
                            "request_timeout": config.get("sglang", {}).get("request_timeout", 600),
                        },
                        "ollama": {
                            "startup_timeout": config.get("ollama", {}).get("startup_timeout", 300),
                            "request_timeout": config.get("ollama", {}).get("request_timeout", 300),
                        },
                        "llamacpp": {
                            "startup_timeout": config.get("llamacpp", {}).get("startup_timeout", 300),
                            "request_timeout": config.get("llamacpp", {}).get("request_timeout", 180),
                        }
                    })
                else:
                    return web.json_response({"error": "docker_config.json not found"}, status=404)
            except Exception as e:
                return web.json_response({"error": str(e)}, status=500)

        @PromptServer.instance.routes.post("/smartlml/docker_config")
        async def update_docker_config(request):
            config_path = os.path.join(self.extension_root, "docker_config.json")
            try:
                data = await request.json()

                if not os.path.exists(config_path):
                    return web.json_response({"success": False, "error": "docker_config.json not found"}, status=404)

                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)

                for backend in ["vllm", "sglang", "ollama", "llamacpp"]:
                    if backend in data and isinstance(data[backend], dict):
                        if backend not in config:
                            config[backend] = {}

                        backend_data = data[backend]
                        for timeout_key in ["startup_timeout", "request_timeout"]:
                            if timeout_key in backend_data:
                                if isinstance(backend_data[timeout_key], (int, float)) and backend_data[timeout_key] > 0:
                                    config[backend][timeout_key] = int(backend_data[timeout_key])

                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2)

                return web.json_response({"success": True})
            except Exception as e:
                return web.json_response({"success": False, "error": str(e)}, status=500)

        # ==================== SMARTLM TEMPLATES ====================

        @PromptServer.instance.routes.get("/smartlml/smartlm_templates/{filename}")
        async def serve_smartlm_template(request):
            filename = request.match_info.get('filename', '')

            if not is_safe_filename(filename):
                return web.Response(status=400, text="Invalid filename")
            if not filename.endswith('.json'):
                return web.Response(status=400, text="Invalid file type")

            dev_mode = self._get_dev_mode()

            user_path = os.path.join(self.user_smartlm_dir, filename)
            repo_path = os.path.join(self.repo_smartlm_dir, filename)

            if not (os.path.abspath(user_path).startswith(os.path.abspath(self.user_smartlm_dir)) or
                    os.path.abspath(repo_path).startswith(os.path.abspath(self.repo_smartlm_dir))):
                return web.Response(status=403, text="Access denied")

            if dev_mode:
                if os.path.exists(repo_path) and os.path.isfile(repo_path):
                    return web.FileResponse(repo_path)
                return web.Response(status=404, text="Template not found in repo")

            if os.path.exists(user_path) and os.path.isfile(user_path):
                return web.FileResponse(user_path)
            elif os.path.exists(repo_path) and os.path.isfile(repo_path):
                return web.FileResponse(repo_path)
            else:
                return web.Response(status=404, text="Template not found")

        @PromptServer.instance.routes.get("/smartlml/smartlm_templates_list")
        async def get_smartlm_templates_list(request):
            from .smartlm_templates import get_template_list
            templates = get_template_list()
            return web.json_response(templates)

        @PromptServer.instance.routes.get("/smartlml/smartlm_v2/mmproj_list")
        async def get_mmproj_list_v2(request):
            from .smartlm_files import get_mmproj_list
            mmproj_files = get_mmproj_list()
            return web.json_response(mmproj_files)

        @PromptServer.instance.routes.get("/smartlml/smartlm_v2/discover_models")
        async def discover_models_v2(request):
            from .smartlm_files import discover_models_in_folder
            models = discover_models_in_folder()
            return web.json_response(models)

        @PromptServer.instance.routes.get("/smartlml/smartlm_v2/method_support")
        async def get_method_support_v2(request):
            from .smartlm_types import METHOD_SUPPORT_V2, LoadingMethod, ModelFamily

            result = {}
            for method, families in METHOD_SUPPORT_V2.items():
                method_name = method.value
                result[method_name] = {}
                for family in ModelFamily:
                    result[method_name][family.value] = family in families

            return web.json_response(result)

        @PromptServer.instance.routes.post("/smartlml/smartlm_templates/{filename}")
        async def update_smartlm_template(request):
            filename = request.match_info.get('filename', '')

            if not is_safe_filename(filename):
                return web.Response(status=400, text="Invalid filename")
            if not filename.endswith('.json'):
                return web.Response(status=400, text="Invalid file type")

            dev_mode = self._get_dev_mode()

            user_path = os.path.join(self.user_smartlm_dir, filename)
            repo_path = os.path.join(self.repo_smartlm_dir, filename)

            if not (os.path.abspath(user_path).startswith(os.path.abspath(self.user_smartlm_dir)) or
                    os.path.abspath(repo_path).startswith(os.path.abspath(self.repo_smartlm_dir))):
                return web.Response(status=403, text="Access denied")

            if dev_mode:
                if os.path.exists(repo_path):
                    template_path = repo_path
                else:
                    return web.Response(status=404, text="Template not found in repo")
            else:
                if os.path.exists(user_path):
                    template_path = user_path
                elif os.path.exists(repo_path):
                    os.makedirs(self.user_smartlm_dir, exist_ok=True)
                    shutil.copy2(repo_path, user_path)
                    template_path = user_path
                    log.msg("", f"Copied template to user folder for editing: {filename}")
                else:
                    return web.Response(status=404, text="Template not found")

            try:
                updates = await request.json()

                with open(template_path, 'r') as f:
                    template_data = json.load(f)

                changes = []
                for key, value in updates.items():
                    if template_data.get(key) != value:
                        template_data[key] = value
                        changes.append(f"{key}={value}")

                if changes:
                    with open(template_path, 'w') as f:
                        json.dump(template_data, f, indent=2)
                    template_name = filename.replace('.json', '')
                    log.msg("", f"✓ Auto-saved template '{template_name}': {', '.join(changes)}")
                    return web.json_response({"success": True, "changes": changes})
                else:
                    return web.json_response({"success": True, "changes": []})

            except Exception as e:
                log.error("", f"Error updating template {filename}: {e}")
                return web.Response(status=500, text=str(e))

        # ==================== MODEL EXISTENCE CHECK ====================

        @PromptServer.instance.routes.post("/smartlml/smartlm_v2/check_model_exists")
        async def check_model_exists_v2(request):
            # Check if a model exists locally (no download).
            # Used by JS to prompt user before auto-downloading.
            #
            # Body: { template_name, model_source, repo_id, model_name }
            # Returns: { exists: bool, needs_download: bool, model_info: str }
            try:
                data = await request.json()
                template_name = data.get("template_name", "")
                model_source = data.get("model_source", "Local")
                repo_id = data.get("repo_id", "").strip()
                model_name = data.get("model_name", "")

                # Local source - model is already on disk (selected from dropdown)
                if model_source == "Local":
                    return web.json_response({
                        "exists": bool(model_name and model_name != "None"),
                        "needs_download": False,
                        "model_info": model_name or ""
                    })

                # HuggingFace source - check if model exists locally
                from .smartlm_files import get_llm_models_path, search_model_file
                from .smartlm_templates import load_template
                from pathlib import Path

                models_base = get_llm_models_path()

                # If a template is selected, check its local_path
                if template_name and template_name != "None":
                    template_info = load_template(template_name)
                    if template_info:
                        local_path = template_info.get("local_path", "")
                        template_repo_id = template_info.get("repo_id", "")
                        # Use template repo_id if widget repo_id is empty
                        if not repo_id and template_repo_id:
                            repo_id = template_repo_id

                        # Check if local_path exists
                        if local_path and local_path.strip():
                            target = models_base / local_path
                            # Also check models_dir for florence2/ etc.
                            if not target.exists():
                                models_dir = Path(folder_paths.models_dir)
                                alt_target = models_dir / local_path
                                if alt_target.exists():
                                    target = alt_target
                            if target.exists():
                                return web.json_response({
                                    "exists": True,
                                    "needs_download": False,
                                    "model_info": repo_id or local_path
                                })

                # No local_path or not found - check if repo_id resolves to existing folder
                if repo_id:
                    # Extract model name from repo_id
                    if repo_id.startswith("http://") or repo_id.startswith("https://"):
                        name = repo_id.split("/")[-1]
                    else:
                        name = repo_id.split("/")[-1] if "/" in repo_id else repo_id

                    target = models_base / name
                    if target.exists():
                        return web.json_response({
                            "exists": True,
                            "needs_download": False,
                            "model_info": repo_id
                        })

                    # For GGUF files, search more broadly
                    if name.lower().endswith(".gguf"):
                        found = search_model_file(name, models_base)
                        if found:
                            return web.json_response({
                                "exists": True,
                                "needs_download": False,
                                "model_info": repo_id
                            })

                    # Model not found locally - needs download
                    return web.json_response({
                        "exists": False,
                        "needs_download": True,
                        "model_info": repo_id
                    })

                # No repo_id and no local_path - nothing to download
                return web.json_response({
                    "exists": False,
                    "needs_download": False,
                    "model_info": ""
                })

            except Exception as e:
                log.error("", f"Error checking model existence: {e}")
                return web.json_response({
                    "exists": False,
                    "needs_download": False,
                    "model_info": "",
                    "error": str(e)
                })

        # ==================== ADVANCED DEFAULTS ====================

        @PromptServer.instance.routes.get("/smartlml/smartlml_advanced_defaults")
        async def get_smartlml_advanced_defaults(request):
            dev_mode = self._get_dev_mode()
            user_config = os.path.join(self.user_data_dir, 'config', 'smartlm_advanced_defaults.json')
            repo_config = os.path.join(self.extension_root, 'templates', 'config', 'smartlm_advanced_defaults.json')

            config_path = repo_config if dev_mode else (user_config if os.path.exists(user_config) else repo_config)

            try:
                if os.path.exists(config_path):
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config_data = json.load(f)
                    return web.json_response(config_data)
                else:
                    return web.json_response({})
            except Exception as e:
                log.error("", f"Error loading advanced defaults: {e}")
                return web.Response(status=500, text=str(e))

        @PromptServer.instance.routes.get("/smartlml/smartlm_prompt_defaults")
        async def get_smartlm_prompt_defaults(request):
            try:
                from ..core import smartlm_templates as st
                task_dict = st.MODEL_CONFIGS.get("_task_dict", None)
                id_to_display = st.MODEL_CONFIGS.get("_id_to_display", {})
                preset_prompts = st.MODEL_CONFIGS.get("_preset_prompts", {})

                if task_dict is None:
                    raise RuntimeError("Task dict not available; prompt defaults may be invalid")

                return web.json_response({"_task_dict": task_dict, "_id_to_display": id_to_display, "_preset_prompts": preset_prompts})
            except Exception as e:
                log.error("", f"Error loading processed prompt defaults: {e}")
                return web.Response(status=500, text=str(e))

        @PromptServer.instance.routes.get("/smartlml/smartlm_reload_configs")
        async def reload_smartlm_configs(request):
            try:
                from ..core import smartlm_templates as st
                result = st.reload_prompt_configs()
                return web.json_response(result)
            except Exception as e:
                log.error("", f"Error reloading configs: {e}")
                return web.json_response({"success": False, "error": str(e)})

        @PromptServer.instance.routes.get("/smartlml/reload_all")
        async def reload_all_configs(request):
            results = {"success": True, "reloaded": []}

            # Reload SmartLM configs
            try:
                from ..core import smartlm_templates as st
                config_result = st.reload_prompt_configs()
                if config_result.get("success"):
                    results["reloaded"].append(f"SmartLM configs ({config_result.get('tasks', 0)} tasks)")
                    results["smartlm"] = config_result
                else:
                    results["smartlm_error"] = config_result.get("error")
            except Exception as e:
                results["smartlm_error"] = str(e)

            return web.json_response(results)

        @PromptServer.instance.routes.post("/smartlml/smartlml_advanced_defaults")
        async def post_smartlml_advanced_defaults(request):
            try:
                updates = await request.json()

                if not updates or 'model_type' not in updates:
                    return web.Response(status=400, text="Missing model_type in request")

                model_type = updates.pop('model_type')
                params = updates

                user_config = os.path.join(self.user_data_dir, 'config', 'smartlm_advanced_defaults.json')
                os.makedirs(os.path.dirname(user_config), exist_ok=True)

                repo_config = os.path.join(self.extension_root, 'templates', 'config', 'smartlm_advanced_defaults.json')
                config_read_path = user_config if os.path.exists(user_config) else repo_config

                current_config = {}
                if os.path.exists(config_read_path):
                    with open(config_read_path, 'r', encoding='utf-8') as f:
                        current_config = json.load(f)

                if model_type not in current_config:
                    current_config[model_type] = {}

                current_config[model_type].update(params)

                with open(user_config, 'w', encoding='utf-8') as f:
                    json.dump(current_config, f, indent=2)

                changes = [f"{key}={value}" for key, value in params.items()]
                log.msg("", f"✓ Auto-saved advanced defaults for {model_type}: {', '.join(changes)}")

                return web.json_response({"success": True, "changes": changes})

            except Exception as e:
                log.error("", f"Error saving advanced defaults: {e}")
                return web.Response(status=500, text=str(e))

        log.msg("", "Registered template and config endpoints")


def initialize_endpoints():
    # Initialize all SmartLML server endpoints.
    try:
        SmartLMLConfigEndpoints()
        SmartLMLTemplateEndpoints()

        log.msg("", "All server endpoints initialized successfully")
    except Exception as e:
        log.error("", f"Failed to initialize endpoints: {e}")
