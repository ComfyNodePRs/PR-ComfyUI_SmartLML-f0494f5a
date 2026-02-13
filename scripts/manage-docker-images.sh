#!/usr/bin/env bash
# manage-docker-images.sh
# Interactive Docker image manager for SmartLML backends
# Pull, update, list, inspect, and remove Docker images used by SmartLML
#
# Usage:
#   ./manage-docker-images.sh              # interactive menu
#   ./manage-docker-images.sh pull-all     # pull/update all SmartLML images
#   ./manage-docker-images.sh pull IMAGE   # pull a specific image (name or number)
#   ./manage-docker-images.sh list         # list all SmartLML images
#   ./manage-docker-images.sh status       # show image status (installed/missing)
#   ./manage-docker-images.sh remove IMAGE # remove a specific image
#   ./manage-docker-images.sh clean        # remove unused/dangling images

set -euo pipefail

# ─── Color helpers ───────────────────────────────────────────────────────

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
DIM='\033[2m'
NC='\033[0m' # No Color

info()    { echo -e "${BLUE}ℹ${NC} $*"; }
success() { echo -e "${GREEN}✓${NC} $*"; }
warn()    { echo -e "${YELLOW}⚠${NC} $*"; }
error()   { echo -e "${RED}✗${NC} $*"; }
header()  { echo -e "\n${BOLD}${CYAN}═══ $* ═══${NC}\n"; }

# ─── SmartLML Backend Image Definitions ──────────────────────────────────
# Format: NAME|IMAGE|DESCRIPTION|PORT|GPU_NOTE

IMAGES=(
  "vLLM|vllm/vllm-openai:latest|High-performance OpenAI-compatible inference server|8000|--gpus all --ipc=host"
  "SGLang|lmsysorg/sglang:latest|Fast inference with RadixAttention (alternative to vLLM)|30000|--gpus all --shm-size 16g --ipc host"
  "Ollama|ollama/ollama|Easy model management, supports GGUF and Mistral3|11434|--gpus all"
  "llama.cpp|ghcr.io/ggml-org/llama.cpp:server-cuda|Lightweight GGUF inference with CUDA support|8080|--gpus all"
)

# Additional useful images that users may want
EXTRA_IMAGES=(
  "Ollama (CPU only)|ollama/ollama|Ollama without GPU support (CPU inference)|11434|none"
  "llama.cpp (CPU)|ghcr.io/ggml-org/llama.cpp:server|llama.cpp without CUDA (CPU only)|8080|none"
  "vLLM (specific)|vllm/vllm-openai:v0.8.5|vLLM pinned to v0.8.5|8000|--gpus all --ipc=host"
)

# ─── Helper Functions ────────────────────────────────────────────────────

# Parse pipe-delimited image definition
get_field() {
  local entry="$1" field="$2"
  echo "$entry" | cut -d'|' -f"$field"
}

# Check if docker is available and running
check_docker() {
  if ! command -v docker &>/dev/null; then
    error "Docker is not installed or not in PATH"
    echo "  Run install-docker-engine.sh first, or visit https://docs.docker.com/engine/install/"
    exit 1
  fi
  
  if ! docker info &>/dev/null 2>&1; then
    # Check if user is in docker group but current shell doesn't have it active
    if id -nG "$USER" 2>/dev/null | grep -qw docker; then
      # User is in docker group but needs to activate it
      info "Docker group membership detected - activating group for this session..."
      
      # Re-exec this script with docker group active using sg (similar to newgrp but for single command)
      if command -v sg &>/dev/null; then
        exec sg docker -c "$0 $*"
      else
        warn "Could not auto-activate docker group (sg command not found)"
        echo "  Run: newgrp docker"
        echo "  Then try again, or just log out/in"
        exit 1
      fi
    else
      # User not in docker group or docker daemon not running
      error "Docker daemon is not running or you lack permissions"
      
      # Check if docker daemon is actually running
      if ! systemctl is-active --quiet docker 2>/dev/null; then
        echo "  Docker daemon is not running. Start it with:"
        echo "    sudo systemctl start docker"
      else
        echo "  You are not in the 'docker' group. Add yourself with:"
        echo "    sudo usermod -aG docker \$USER"
        echo "  Then log out/in or run: newgrp docker"
      fi
      exit 1
    fi
  fi
}

# Check if an image exists locally
image_exists() {
  local img="$1"
  docker image inspect "$img" &>/dev/null 2>&1
}

# Get image size (human-readable)
image_size() {
  local img="$1"
  docker image inspect "$img" --format='{{.Size}}' 2>/dev/null | awk '{
    if ($1 > 1073741824) printf "%.1f GB", $1/1073741824
    else if ($1 > 1048576) printf "%.1f MB", $1/1048576
    else printf "%.1f KB", $1/1024
  }'
}

# Get image creation date
image_date() {
  local img="$1"
  docker image inspect "$img" --format='{{.Created}}' 2>/dev/null | cut -d'T' -f1
}

# Get image ID (short)
image_id() {
  local img="$1"
  docker image inspect "$img" --format='{{.ID}}' 2>/dev/null | cut -d: -f2 | head -c 12
}

# ─── Core Actions ────────────────────────────────────────────────────────

# Pull a single image
pull_image() {
  local img="$1"
  local name="${2:-$img}"

  echo -e "${BOLD}Pulling ${CYAN}${name}${NC} ${DIM}(${img})${NC}"

  if image_exists "$img"; then
    local old_id
    old_id=$(image_id "$img")
    info "Image exists locally (${old_id}), checking for updates..."
  fi

  if docker pull "$img"; then
    success "Successfully pulled ${name}"
    echo -e "  Size: $(image_size "$img")  |  Date: $(image_date "$img")  |  ID: $(image_id "$img")"
  else
    error "Failed to pull ${img}"
    return 1
  fi
}

# Pull all SmartLML backend images
pull_all() {
  header "Pulling All SmartLML Backend Images"
  local failed=0
  for entry in "${IMAGES[@]}"; do
    local name img
    name=$(get_field "$entry" 1)
    img=$(get_field "$entry" 2)
    echo
    pull_image "$img" "$name" || ((failed++))
  done
  echo
  if [ "$failed" -eq 0 ]; then
    success "All images pulled successfully!"
  else
    warn "${failed} image(s) failed to pull"
  fi
}

# Show status of all images
show_status() {
  header "SmartLML Docker Image Status"

  printf "${BOLD}%-12s %-45s %-10s %-12s %-8s${NC}\n" "Backend" "Image" "Status" "Size" "Port"
  printf "%-12s %-45s %-10s %-12s %-8s\n" "───────" "─────────────────────────────────────────" "──────" "────────" "────"

  for entry in "${IMAGES[@]}"; do
    local name img desc port
    name=$(get_field "$entry" 1)
    img=$(get_field "$entry" 2)
    desc=$(get_field "$entry" 3)
    port=$(get_field "$entry" 4)

    if image_exists "$img"; then
      local size date
      size=$(image_size "$img")
      date=$(image_date "$img")
      printf "%-12s %-45s ${GREEN}%-10s${NC} %-12s %-8s\n" "$name" "$img" "installed" "$size" "$port"
    else
      printf "%-12s %-45s ${RED}%-10s${NC} %-12s %-8s\n" "$name" "$img" "missing" "—" "$port"
    fi
  done
  echo
}

# List all Docker images (not just SmartLML ones)
list_images() {
  header "SmartLML Backend Images"
  show_status

  echo -e "${DIM}───── All Docker images on this system ─────${NC}"
  docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}" 2>/dev/null || \
    docker images
  echo
}

# Remove a specific image
remove_image() {
  local img="$1"
  local name="${2:-$img}"

  if ! image_exists "$img"; then
    warn "${name} (${img}) is not installed"
    return 0
  fi

  # Check if any containers are using this image
  local containers
  containers=$(docker ps -a --filter "ancestor=$img" --format '{{.Names}}' 2>/dev/null)
  if [ -n "$containers" ]; then
    warn "Active/stopped containers using this image:"
    echo "$containers" | sed 's/^/  /'
    echo
    read -r -p "Stop and remove these containers first? [y/N] " ans </dev/tty || true
    if [[ "${ans,,}" == "y" ]]; then
      docker ps -a --filter "ancestor=$img" --format '{{.ID}}' | xargs -r docker rm -f
      success "Containers removed"
    else
      error "Cannot remove image while containers exist. Aborting."
      return 1
    fi
  fi

  echo -e "Removing ${CYAN}${name}${NC} ($(image_size "$img"))..."
  if docker rmi "$img"; then
    success "Removed ${name}"
  else
    error "Failed to remove ${img}"
    return 1
  fi
}

# Clean up dangling/unused images
clean_images() {
  header "Docker Image Cleanup"

  # Show dangling images
  local dangling
  dangling=$(docker images -f "dangling=true" -q 2>/dev/null | wc -l)
  info "Dangling images: ${dangling}"

  if [ "$dangling" -gt 0 ]; then
    echo -e "${DIM}Dangling images (old layers from updates):${NC}"
    docker images -f "dangling=true" --format "  {{.ID}}  {{.Size}}  {{.CreatedSince}}" 2>/dev/null
    echo
    read -r -p "Remove all dangling images? [y/N] " ans </dev/tty || true
    if [[ "${ans,,}" == "y" ]]; then
      docker image prune -f
      success "Dangling images removed"
    fi
  fi

  echo
  # Show total disk usage
  info "Docker disk usage:"
  docker system df 2>/dev/null || true
  echo
  read -r -p "Run full Docker system prune (removes all unused data)? [y/N] " ans </dev/tty || true
  if [[ "${ans,,}" == "y" ]]; then
    docker system prune -f
    success "System prune complete"
  fi
}

# Pull a custom image by name
pull_custom() {
  local img="${1:-}"
  if [ -z "$img" ]; then
    echo -e "Enter the full image name (e.g., ${CYAN}vllm/vllm-openai:v0.8.5${NC}):"
    read -r img </dev/tty || true
  fi
  if [ -z "$img" ]; then
    error "No image name provided"
    return 1
  fi
  pull_image "$img" "$img"
}

# ─── Interactive Menu ────────────────────────────────────────────────────

show_menu() {
  while true; do
    header "SmartLML Docker Image Manager"

    echo -e "  ${BOLD}1)${NC} Show image status       ${DIM}— see which backends are installed${NC}"
    echo -e "  ${BOLD}2)${NC} Pull/update ALL images   ${DIM}— download all 4 SmartLML backends${NC}"
    echo -e "  ${BOLD}3)${NC} Pull a specific image    ${DIM}— choose one backend to install${NC}"
    echo -e "  ${BOLD}4)${NC} Pull a custom image      ${DIM}— enter any Docker image name${NC}"
    echo -e "  ${BOLD}5)${NC} Remove an image          ${DIM}— delete a backend image${NC}"
    echo -e "  ${BOLD}6)${NC} Clean up                 ${DIM}— remove dangling/unused images${NC}"
    echo -e "  ${BOLD}7)${NC} List all Docker images   ${DIM}— show everything on this system${NC}"
    echo -e "  ${BOLD}q)${NC} Quit"
    echo

    read -r -p "Choose an option: " choice </dev/tty || true
    case "${choice,,}" in
      1) show_status ;;
      2) pull_all ;;
      3) choose_and_pull ;;
      4) pull_custom ;;
      5) choose_and_remove ;;
      6) clean_images ;;
      7) list_images ;;
      q|quit|exit) echo "Bye!"; exit 0 ;;
      *) warn "Invalid choice: $choice" ;;
    esac

    echo
    read -r -p "Press Enter to continue..." _ </dev/tty || true
  done
}

# Interactive: choose image to pull
choose_and_pull() {
  header "Choose Image to Pull"

  echo -e "${BOLD}SmartLML Backends:${NC}"
  local i=1
  for entry in "${IMAGES[@]}"; do
    local name img desc status_icon
    name=$(get_field "$entry" 1)
    img=$(get_field "$entry" 2)
    desc=$(get_field "$entry" 3)
    if image_exists "$img"; then
      status_icon="${GREEN}●${NC}"
    else
      status_icon="${RED}○${NC}"
    fi
    echo -e "  ${BOLD}${i})${NC} ${status_icon} ${name} ${DIM}— ${desc}${NC}"
    echo -e "     ${DIM}${img}${NC}"
    ((i++))
  done

  echo
  echo -e "${BOLD}Additional Images:${NC}"
  for entry in "${EXTRA_IMAGES[@]}"; do
    local name img desc
    name=$(get_field "$entry" 1)
    img=$(get_field "$entry" 2)
    desc=$(get_field "$entry" 3)
    if image_exists "$img"; then
      status_icon="${GREEN}●${NC}"
    else
      status_icon="${RED}○${NC}"
    fi
    echo -e "  ${BOLD}${i})${NC} ${status_icon} ${name} ${DIM}— ${desc}${NC}"
    echo -e "     ${DIM}${img}${NC}"
    ((i++))
  done

  echo
  read -r -p "Enter number (or image name), or 'b' to go back: " choice </dev/tty || true
  [[ "${choice,,}" == "b" || -z "$choice" ]] && return

  # Combine both arrays for lookup
  local all_entries=("${IMAGES[@]}" "${EXTRA_IMAGES[@]}")

  if [[ "$choice" =~ ^[0-9]+$ ]] && [ "$choice" -ge 1 ] && [ "$choice" -le "${#all_entries[@]}" ]; then
    local entry="${all_entries[$((choice-1))]}"
    local name img
    name=$(get_field "$entry" 1)
    img=$(get_field "$entry" 2)
    echo
    pull_image "$img" "$name"
  elif [[ "$choice" == */* ]]; then
    # Looks like a Docker image name
    pull_image "$choice" "$choice"
  else
    error "Invalid selection: $choice"
  fi
}

# Interactive: choose image to remove
choose_and_remove() {
  header "Choose Image to Remove"

  local installed=()
  local i=1
  for entry in "${IMAGES[@]}"; do
    local name img
    name=$(get_field "$entry" 1)
    img=$(get_field "$entry" 2)
    if image_exists "$img"; then
      local size
      size=$(image_size "$img")
      echo -e "  ${BOLD}${i})${NC} ${name} ${DIM}(${img}, ${size})${NC}"
      installed+=("$entry")
      ((i++))
    fi
  done

  if [ "${#installed[@]}" -eq 0 ]; then
    info "No SmartLML backend images installed"
    return
  fi

  echo
  read -r -p "Enter number to remove, or 'b' to go back: " choice </dev/tty || true
  [[ "${choice,,}" == "b" || -z "$choice" ]] && return

  if [[ "$choice" =~ ^[0-9]+$ ]] && [ "$choice" -ge 1 ] && [ "$choice" -le "${#installed[@]}" ]; then
    local entry="${installed[$((choice-1))]}"
    local name img
    name=$(get_field "$entry" 1)
    img=$(get_field "$entry" 2)
    echo
    read -r -p "Remove ${name} (${img})? [y/N] " confirm </dev/tty || true
    if [[ "${confirm,,}" == "y" ]]; then
      remove_image "$img" "$name"
    else
      info "Cancelled"
    fi
  else
    error "Invalid selection: $choice"
  fi
}

# ─── CLI Argument Handling ───────────────────────────────────────────────

main() {
  check_docker

  local cmd="${1:-}"
  case "$cmd" in
    pull-all|pull_all|pullall)
      pull_all
      ;;
    pull)
      local target="${2:-}"
      if [ -z "$target" ]; then
        choose_and_pull
      elif [[ "$target" =~ ^[0-9]+$ ]] && [ "$target" -ge 1 ] && [ "$target" -le "${#IMAGES[@]}" ]; then
        local entry="${IMAGES[$((target-1))]}"
        pull_image "$(get_field "$entry" 2)" "$(get_field "$entry" 1)"
      else
        pull_image "$target" "$target"
      fi
      ;;
    list|ls)
      list_images
      ;;
    status|info)
      show_status
      ;;
    remove|rm)
      local target="${2:-}"
      if [ -z "$target" ]; then
        choose_and_remove
      else
        # Try to match by name first
        local found=0
        for entry in "${IMAGES[@]}"; do
          local name img
          name=$(get_field "$entry" 1)
          img=$(get_field "$entry" 2)
          if [[ "${name,,}" == "${target,,}" ]]; then
            remove_image "$img" "$name"
            found=1
            break
          fi
        done
        if [ "$found" -eq 0 ]; then
          remove_image "$target" "$target"
        fi
      fi
      ;;
    clean|prune)
      clean_images
      ;;
    help|--help|-h)
      echo "SmartLML Docker Image Manager"
      echo
      echo "Usage: $0 [command] [args]"
      echo
      echo "Commands:"
      echo "  (none)        Interactive menu"
      echo "  pull-all      Pull/update all SmartLML backend images"
      echo "  pull [IMAGE]  Pull a specific image (number 1-4 or full name)"
      echo "  list          List all Docker images on this system"
      echo "  status        Show SmartLML image install status"
      echo "  remove IMAGE  Remove an image (backend name or full image name)"
      echo "  clean         Remove dangling/unused Docker images"
      echo "  help          Show this help"
      echo
      echo "SmartLML Backend Images:"
      local i=1
      for entry in "${IMAGES[@]}"; do
        echo "  ${i}) $(get_field "$entry" 1): $(get_field "$entry" 2)"
        ((i++))
      done
      echo
      echo "Examples:"
      echo "  $0 pull-all                          # Pull all backend images"
      echo "  $0 pull 1                             # Pull vLLM image"
      echo "  $0 pull vllm/vllm-openai:v0.8.5      # Pull specific version"
      echo "  $0 remove ollama                      # Remove Ollama image"
      echo "  $0 status                             # Check what's installed"
      ;;
    "")
      show_menu
      ;;
    *)
      error "Unknown command: $cmd"
      echo "Run '$0 help' for usage information"
      exit 1
      ;;
  esac
}

main "$@"
