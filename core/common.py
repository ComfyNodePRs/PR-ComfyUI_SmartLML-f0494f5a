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

import re
import ipaddress
import socket
from types import ModuleType
from typing import Optional
from urllib.parse import urlparse

# Import log from logger (centralized location)
from .logger import log


# ============================================================================
# Pre-compiled regex patterns for strip_thinking_tags()
# These patterns are used during LLM inference - compiling once saves ~10ms per call
# ============================================================================

# Wrapper tags that should have their entire content removed
_THINKING_WRAPPER_TAGS = ['think', 'thinking', 'reasoning', 'summary']

# Pre-compiled patterns for each wrapper tag (XML and bracket styles)
_RE_THINKING_XML_BLOCK = {
    tag: re.compile(rf'<{tag}>.*?</{tag}>\s*', re.DOTALL | re.IGNORECASE)
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_BRACKET_BLOCK = {
    tag: re.compile(rf'\[{tag.upper()}\].*?\[/{tag.upper()}\]\s*', re.DOTALL)
    for tag in _THINKING_WRAPPER_TAGS
}

# Orphan tag patterns (opening without closing, or closing without opening)
_RE_THINKING_XML_OPEN = {
    tag: re.compile(rf'<{tag}>', re.IGNORECASE)
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_XML_CLOSE = {
    tag: re.compile(rf'</{tag}>', re.IGNORECASE)
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_XML_ORPHAN_CLOSE = {
    tag: re.compile(rf'^.*?</{tag}>\s*', re.DOTALL | re.IGNORECASE)
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_XML_ORPHAN_OPEN = {
    tag: re.compile(rf'<{tag}>.*$', re.DOTALL | re.IGNORECASE)
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_BRACKET_OPEN = {
    tag: re.compile(rf'\[{tag.upper()}\]')
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_BRACKET_CLOSE = {
    tag: re.compile(rf'\[/{tag.upper()}\]')
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_BRACKET_ORPHAN_CLOSE = {
    tag: re.compile(rf'^.*?\[/{tag.upper()}\]\s*', re.DOTALL)
    for tag in _THINKING_WRAPPER_TAGS
}
_RE_THINKING_BRACKET_ORPHAN_OPEN = {
    tag: re.compile(rf'\[{tag.upper()}\].*$', re.DOTALL)
    for tag in _THINKING_WRAPPER_TAGS
}

# Generic tag cleanup patterns
_RE_XML_ANY_TAG = re.compile(r'</?[a-zA-Z_][a-zA-Z0-9_]*\s*/?>')
_RE_BRACKET_ANY_TAG = re.compile(r'\[/?[A-Z_][A-Z0-9_]*\]')
_RE_CODE_FENCE_OPEN = re.compile(r'^```[a-zA-Z]*\n?')
_RE_CODE_FENCE_CLOSE = re.compile(r'\n?```\s*$')


def is_safe_url(url: str) -> bool:
    # Validate URL to prevent SSRF attacks.
    # Blocks private IP ranges and localhost to prevent internal network access.
    #
    # Returns:
    #     True if URL is safe to fetch, False otherwise.
    if not url:
        log.warning("Security", "Blocked empty URL")
        return False
    
    try:
        parsed = urlparse(url)
        
        # Only allow http/https
        if parsed.scheme not in ('http', 'https'):
            log.warning("Security", f"Blocked non-http(s) URL scheme: {parsed.scheme}")
            return False
        
        hostname = parsed.hostname
        if not hostname:
            log.warning("Security", f"Blocked URL with no hostname: {url}")
            return False
        
        # Block localhost variants
        if hostname.lower() in ('localhost', '127.0.0.1', '::1', '0.0.0.0'):
            log.warning("Security", f"Blocked localhost URL: {url}")
            return False
        
        # Try to resolve hostname and check if it's a private IP
        try:
            ip = socket.gethostbyname(hostname)
            ip_obj = ipaddress.ip_address(ip)
            
            # Block private, loopback, link-local, and reserved ranges
            if (ip_obj.is_private or ip_obj.is_loopback or 
                ip_obj.is_link_local or ip_obj.is_reserved):
                log.warning("Security", f"Blocked private/reserved IP URL: {url} (resolved to {ip})")
                return False
        except (socket.gaierror, ValueError):
            # Could not resolve - allow (might be valid external domain)
            pass
        
        return True
    except Exception as e:
        log.warning("Security", f"Blocked URL due to parse error: {url} ({e})")
        return False


def cleanup_memory_before_load(aggressive: bool = True) -> None:
    # Clean up memory before loading a new model.
    #
    # Parameters:
    #     aggressive: If True (default), performs full multi-device CUDA cleanup with
    #                 ipc_collect and verbose logging. Used by Smart Loaders.
    #                 If False, performs gentle cleanup that only clears unused cache
    #                 without disrupting loaded models. Used by SmartLM nodes.
    #
    # Note: Neither mode unloads models - use purge_vram() for that.
    import gc
    torch_mod: Optional[ModuleType]
    try:
        import torch as torch_mod #type: ignore
    except ImportError:
        torch_mod = None
    
    if aggressive:
        log.msg("Memory Cleanup", "Starting pre-load memory cleanup...")
    
    gc.collect()
    
    if torch_mod is not None and torch_mod.cuda.is_available():
        if aggressive:
            # Full multi-device cleanup with ipc_collect
            device_count = torch_mod.cuda.device_count()
            log.msg("Memory Cleanup", f"Clearing CUDA cache on {device_count} device(s)")
            for i in range(device_count):
                with torch_mod.cuda.device(i):
                    torch_mod.cuda.empty_cache()
                    if hasattr(torch_mod.cuda, 'ipc_collect'):
                        torch_mod.cuda.ipc_collect()
        else:
            # Gentle cleanup - just clear cache on current device
            torch_mod.cuda.empty_cache()
    
    if aggressive and torch_mod is not None and hasattr(torch_mod, 'mps') and hasattr(torch_mod.mps, 'empty_cache'):
        try:
            torch_mod.mps.empty_cache()
            log.msg("Memory Cleanup", "Cleared MPS cache")
        except Exception:
            pass
    
    try:
        import comfy.model_management as mm #type: ignore
        if hasattr(mm, 'soft_empty_cache'):
            mm.soft_empty_cache()
    except Exception:
        pass
    
    if aggressive:
        log.msg("Memory Cleanup", "✓ Memory cleanup complete")


def copy_prompt_files_once(source_dir: str, target_dir: str, force: bool = False) -> bool:
    # Copy template files from source to target directory if target doesn't exist.
    #
    # Args:
    #     source_dir: Source directory path
    #     target_dir: Target directory path
    #     force: If True, copy files even if target directory exists (for empty folders)
    #
    # Returns:
    #     True if copy was successful or target already exists, False on error
    import os
    import shutil
    
    # If target already exists and not forcing, skip copy
    if os.path.exists(target_dir) and not force:
        return True
    
    # If source doesn't exist, nothing to copy
    if not os.path.exists(source_dir):
        log.warning("Setup", f"Smart Prompt source directory not found: {source_dir}")
        return False
    
    try:
        # Create target directory and copy all contents
        os.makedirs(target_dir, exist_ok=True)
        
        # Copy directory tree
        for item in os.listdir(source_dir):
            source_item = os.path.join(source_dir, item)
            target_item = os.path.join(target_dir, item)
            
            if os.path.isdir(source_item):
                shutil.copytree(source_item, target_item, dirs_exist_ok=True)
            else:
                shutil.copy2(source_item, target_item)
        
        log.msg("Setup", "Template files copied to target folder")
        return True
        
    except Exception as e:
        log.warning("Setup", f"Failed to copy template files: {e}")
        return False


def copy_config_file(source_file: str, target_file: str, force: bool = False) -> bool:
    # Copy a single config file from source to target if target doesn't exist.
    # Use this for individual config files like llm_few_shot_training.json.
    #
    # Args:
    #     source_file: Source file path (full path to the template file)
    #     target_file: Target file path (full path to the destination)
    #     force: If True, overwrite existing file
    #
    # Returns:
    #     True if copy was successful or target already exists, False on error
    import os
    import shutil
    
    # If target already exists and not forcing, skip copy
    if os.path.isfile(target_file) and not force:
        return True
    
    # If source doesn't exist, nothing to copy
    if not os.path.isfile(source_file):
        log.warning("Setup", f"Config source file not found: {source_file}")
        return False
    
    try:
        # Create target directory if needed
        target_dir = os.path.dirname(target_file)
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)
        
        # Copy the file
        shutil.copy2(source_file, target_file)
        
        filename = os.path.basename(target_file)
        if force:
            log.msg("Setup", f"Config file updated: {filename}")
        else:
            log.msg("Setup", f"Config file copied: {filename}")
        return True
        
    except Exception as e:
        log.warning("Setup", f"Failed to copy config file {os.path.basename(source_file)}: {e}")
        return False


def strip_thinking_tags(text: str) -> tuple[str, str]:
    # Strip XML-style and bracket-style tags from model output.
    #
    # Models like Qwen3-VL-Thinking, DeepSeek-R1, MiroThinker output
    # various tags like <think>, <summary>, <output>, [THINK], [/THINK], etc.
    # These wrap reasoning/planning that should be removed from final output.
    #
    # If stripping would result in empty output, return original text unchanged.
    #
    # Uses pre-compiled regex patterns defined at module level for performance.
    #
    # Args:
    #     text: Raw model output text
    #
    # Returns:
    #     Tuple of (cleaned_text, raw_text) where cleaned_text has all tags removed
    raw_text = text.strip() if text else ""
    if not raw_text:
        return "", ""
    
    cleaned_text = raw_text
    
    # Remove all wrapper tag blocks and handle orphan tags
    for tag in _THINKING_WRAPPER_TAGS:
        # Remove complete <tag>...</tag> blocks (XML-style)
        cleaned_text = _RE_THINKING_XML_BLOCK[tag].sub('', cleaned_text).strip()
        
        # Remove complete [TAG]...[/TAG] blocks (bracket-style)
        cleaned_text = _RE_THINKING_BRACKET_BLOCK[tag].sub('', cleaned_text).strip()
        
        # Handle orphan XML tags (closing without opening)
        if _RE_THINKING_XML_CLOSE[tag].search(cleaned_text) and not _RE_THINKING_XML_OPEN[tag].search(cleaned_text):
            cleaned_text = _RE_THINKING_XML_ORPHAN_CLOSE[tag].sub('', cleaned_text).strip()
        # Handle orphan XML tags (opening without closing)
        if _RE_THINKING_XML_OPEN[tag].search(cleaned_text) and not _RE_THINKING_XML_CLOSE[tag].search(cleaned_text):
            cleaned_text = _RE_THINKING_XML_ORPHAN_OPEN[tag].sub('', cleaned_text).strip()
        
        # Handle orphan bracket tags (closing without opening)
        if _RE_THINKING_BRACKET_CLOSE[tag].search(cleaned_text) and not _RE_THINKING_BRACKET_OPEN[tag].search(cleaned_text):
            cleaned_text = _RE_THINKING_BRACKET_ORPHAN_CLOSE[tag].sub('', cleaned_text).strip()
        # Handle orphan bracket tags (opening without closing)
        if _RE_THINKING_BRACKET_OPEN[tag].search(cleaned_text) and not _RE_THINKING_BRACKET_CLOSE[tag].search(cleaned_text):
            cleaned_text = _RE_THINKING_BRACKET_ORPHAN_OPEN[tag].sub('', cleaned_text).strip()
    
    # Safety check: if stripping left us with nothing, return original
    if not cleaned_text:
        return raw_text, raw_text
    
    # Remove any remaining XML-style tags (but keep their content)
    cleaned_text = _RE_XML_ANY_TAG.sub('', cleaned_text).strip()
    
    # Remove any remaining bracket-style tags (but keep their content)
    cleaned_text = _RE_BRACKET_ANY_TAG.sub('', cleaned_text).strip()
    
    # Remove markdown code fences that some models add
    cleaned_text = _RE_CODE_FENCE_OPEN.sub('', cleaned_text).strip()
    cleaned_text = _RE_CODE_FENCE_CLOSE.sub('', cleaned_text).strip()
    
    return cleaned_text, raw_text


def to_posix_path(path: str) -> str:
    # Convert a path-like object or string to a POSIX-style path string.
    # Useful when passing host paths to Docker (always expects forward slashes).
    # Works with Windows (converts "C:\\path" -> "C:/path") and POSIX paths unchanged.
    from pathlib import Path
    if path is None:
        return path
    s = str(path)
    # Replace literal backslashes with forward slashes first (covers POSIX hosts receiving Windows-like strings)
    s = s.replace('\\', '/')
    return Path(s).as_posix()

